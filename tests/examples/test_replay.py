"""replay.py: a recorded LeRobot v3 episode fed to the ROS client's Sync as the robot's topics would carry it."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "clients" / "ros"))

import client as rc
import numpy as np
import pytest
import yaml

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
cv2 = pytest.importorskip("cv2")
import replay  # noqa: E402

LENGTHS, FPS = (6, 5), 30
VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
INFO = {"handshake": {"layout": {"state_fields": [["arm", 3], ["grip", 1]]}}, "embodiment": {"grippers": ["grip"]}}


def _dataset(root):
    """Two episodes in one file each; frame k (over the file) is a flat grey of 20 * k, state row k is [k, k, k, k/20]."""
    total = sum(LENGTHS)
    state = np.array([[k, k, k, k / 20] for k in range(total)], np.float32)
    (root / "data/chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table({"observation.state": list(state), "index": np.arange(total)}),
        root / "data/chunk-000/file-000.parquet",
    )
    video = root / VIDEO.format(video_key="observation.images.head", chunk_index=0, file_index=0)
    video.parent.mkdir(parents=True)
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (32, 24))
    for k in range(total):
        out.write(np.full((24, 32, 3), 20 * k, np.uint8))
    out.release()
    starts = np.concatenate([[0], np.cumsum(LENGTHS)])
    eps = {
        "episode_index": [0, 1],
        "tasks": [["lift"], ["place"]],
        "dataset_from_index": starts[:-1].tolist(),
        "dataset_to_index": starts[1:].tolist(),
        "videos/observation.images.head/chunk_index": [0, 0],
        "videos/observation.images.head/file_index": [0, 0],
        "videos/observation.images.head/from_timestamp": (starts[:-1] / FPS).tolist(),
    }
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(eps), root / "meta/episodes/chunk-000/file-000.parquet")
    features = {"observation.state": {"shape": [4]}, "observation.images.head": {"shape": [3, 24, 32]}}
    (root / "meta/info.json").write_text(json.dumps({"fps": FPS, "video_path": VIDEO, "features": features}))
    return root


CFG = {
    "backend": "control",
    "server": "127.0.0.1:1",
    "policy_info": "127.0.0.1:2",
    "rate_hz": 15,
    "cameras": {"head": {"topic": "/head"}},
    "state": {"arm": {"topic": "/arm", "type": "float_array"}, "grip": {"topic": "/grip", "type": "float"}},
    "action": {"arm": {"topic": "/arm_cmd", "type": "float_array"}},
}


def _cfg(tmp_path, **over):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({**CFG, **over}))
    return rc.load_config(str(path)), path


def test_an_episode_goes_into_sync_as_the_topics_would_carry_it(tmp_path):
    root = _dataset(tmp_path / "data")
    ep = replay.read_episode(root, 1)
    assert (
        ep["instruction"] == "place" and ep["state"].shape == (5, 4) and ep["state"][0, 0] == 6
    )  # its own rows, in order
    cfg, _ = _cfg(tmp_path)
    sync = rc.ObservationSynchronizer(cfg)
    grippers = replay.gripper_units(cfg, {"grip": (0.0, -0.9)}, INFO)
    body = replay.RecordedBody(cfg, sync, ep, INFO["handshake"]["layout"]["state_fields"], grippers,
                               {"head": "observation.images.head"})  # fmt: skip
    seen = []
    for _ in range(len(ep["state"]) + 1):  # one past the end: the episode loops
        body.put_next()
        obs, why = sync.latest(time.time())
        assert why == ""
        seen.append(obs.values)
    assert seen[0]["arm"].tolist() == [6, 6, 6] and seen[0]["grip"][0] == pytest.approx(-0.9 * 6 / 20)  # robot units
    assert abs(float(seen[0]["head"].mean()) - 20 * 6) < 6 and seen[0]["head"].shape == (24, 32, 3)  # frame 6, RGB
    assert abs(float(seen[4]["head"].mean()) - 20 * 10) < 6
    assert seen[5]["arm"].tolist() == [6, 6, 6] and abs(float(seen[5]["head"].mean()) - 20 * 6) < 6
    order = []
    sync.put = lambda key, stamp, value: order.append(key)
    body.put_next()
    assert order[-1] == "head"  # the trigger camera last: a reader never sees it ahead of the rest
    body.close()


def test_grippers_go_back_to_robot_units_by_backend(tmp_path):
    control, _ = _cfg(tmp_path)
    with pytest.raises(ValueError, match="--gripper"):  # control converts robot units: they have to be known
        replay.gripper_units(control, {}, INFO)
    policy, _ = _cfg(tmp_path, backend="policy", instruction="place", units={"grip": [0.08, 0.0]})
    assert replay.gripper_units(policy, {}, INFO) == {"grip": (0.08, 0.0)}  # the config's units, read backwards
    assert replay.gripper_units(policy, {"grip": (1.0, 2.0)}, INFO) == {"grip": (1.0, 2.0)}
    assert replay.gripper_units(_cfg(tmp_path, backend="policy", instruction="place")[0], {}, INFO) == {}


def test_video_keys_come_from_the_served_embodiment_unless_given():
    """RoboTwin's data keeps its cameras as ``observation.images.cam_high``: the server's ``/info`` says so."""
    info = {"embodiment": {"cameras": {"head": {"video": "observation.images.cam_high"}}}}
    assert replay.video_keys(["head", "wrist"], info, []) == {
        "head": "observation.images.cam_high",
        "wrist": "observation.images.wrist",  # not served: the LeRobot default
    }
    assert replay.video_keys(["head"], info, ["head=observation.images.top"]) == {"head": "observation.images.top"}
    assert replay.video_keys(["head"], None, []) == {"head": "observation.images.head"}


def test_check_runs_on_a_replay_without_ros_or_a_server(tmp_path, monkeypatch):
    root = _dataset(tmp_path / "data")
    _, path = _cfg(tmp_path)
    monkeypatch.setattr(rc, "server_info", lambda cfg: INFO)
    argv = ["--config", str(path), "--data-root", str(root), "--episode", "0", "--gripper", "grip=0,-0.9"]
    assert replay.main([*argv, "--probe", "2.5"]) == 0  # an observation syncs
    assert replay.main([*argv[:6], "--probe", "2.5"]) == 1  # no --gripper with backend control
    monkeypatch.setattr(rc, "server_info", lambda cfg: None)
    assert replay.main([*argv, "--probe", "2.5"]) == 1  # no handshake to cut the state by
