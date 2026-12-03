"""deploy_info: what a run's training data says about deploying it, written beside the weights and served by
``apexio-peraction serve core`` at ``GET /info``, so a robot client on another machine aligns without the training data."""

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("av")
torch = pytest.importorskip("torch")

from synthetic_eef import TASKS, make_dataset  # noqa: E402

from apexio.wire.array_codec import packb, unpackb  # noqa: E402
from apexio.wire.policy import fetch_info  # noqa: E402
from apexio_peraction.data.deploy_info import (  # noqa: E402
    DEPLOY_INFO_FILE,
    build_deploy_info,
    frame_path,
    load_deploy_info,
    save_deploy_info,
)
from apexio_peraction.data.embodiment import load_embodiment  # noqa: E402


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A synthetic G2 dataset and a run directory holding its deploy_info."""
    tmp = tmp_path_factory.mktemp("deploy")
    root = make_dataset(tmp / "data")
    info, frames = build_deploy_info(str(root), load_embodiment("agibot_g2_eef"))
    save_deploy_info(str(tmp / "run"), info, frames)
    return SimpleNamespace(root=root, run=tmp / "run", info=info, frames=frames)


def _raw(root):
    import pyarrow.parquet as pq

    t = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pandas()
    return np.stack(t["action"]), np.stack(t["observation.state"])


def test_deploy_info_is_in_the_datas_own_units(run_dir):
    info, emb = run_dir.info, load_embodiment("agibot_g2_eef")
    action, state = _raw(run_dir.root)
    assert (info["fps"], info["step"], info["target_fps"]) == (30.0, 2, 15.0)
    assert [d["text"] for d in info["instructions"]] == TASKS and all(d["episodes"] == 1 for d in info["instructions"])
    assert info["video_size"] == {"head": [48, 64], "left_wrist": [60, 64], "right_wrist": [60, 64]}
    # raw values, not the reader's aligned ones: l_aperture is inverted for the model, not here
    grip = emb.field("state", "l_aperture").start
    assert info["state_range"]["l_aperture"]["min"][0] == pytest.approx(state[:, grip].min(), abs=1e-6)
    assert info["start_state"]["l_aperture"]["max"][0] == pytest.approx(max(state[0, grip], state[40, grip]), abs=1e-6)
    a = emb.field("action", "l_aperture").start
    moves = np.abs(np.concatenate([action[2:40, a] - action[:38, a], action[42:76, a] - action[40:74, a]]))
    assert info["action_step_q999"]["l_aperture"][0] == pytest.approx(np.quantile(moves, 0.999), abs=1e-5)
    assert [len(v) for v in info["action_step_q999"].values()] == [f.stop - f.start for f in emb.action]
    assert set(info["action_lead_s"]) == {f.name for f in emb.action}  # every g2 action field is a state field too


def test_gripper_grasps_report_each_tasks_hold_level_transitions_and_hand_speed():
    from apexio_peraction.data.deploy_info import gripper_grasps

    emb = load_embodiment("agibot_g2_eef")
    states = np.zeros((300, emb.state_dim), np.float32)
    g, hand = emb.field("state", "r_aperture").start, emb.field("state", "r_hand_pose_root").start
    # episode 0 (a cup): closes over 12 frames to 0.55, holds, opens over 9; the hand still at both
    states[30:42, g] = np.linspace(0.0, 0.55, 12)
    states[42:120, g] = 0.55
    states[120:129, g] = np.linspace(0.55, 0.0, 9)
    states[40:110, hand] = np.linspace(0.0, 0.3, 70)  # it moves only while holding
    # episode 1 (a cloth): holds at 0.86 to the end, never released
    states[180:190, g] = np.linspace(0.0, 0.86, 10)
    states[190:300, g] = 0.86
    table = gripper_grasps(emb, states, [(0, 150), (150, 300)], ["lift the cup", "wipe"], 30.0)["r_aperture"]
    cup, cloth = table["lift the cup"], table["wipe"]
    assert cup["grasps"] == 1 and cup["hold"]["median"] == pytest.approx(0.55) and cup["hold_std"] == 0.0
    assert cup["close_s"] == pytest.approx(10 / 30, abs=0.04) and cup["open_s"] == pytest.approx(8 / 30, abs=0.04)
    assert cup["hand_mm_s"]["open"]["r_hand_pose_root"] == 0.0
    assert cloth["hold"]["median"] == pytest.approx(0.86) and cloth["open_s"] is None  # it ends closed
    assert table.keys() == {"lift the cup", "wipe"} and "head_pose_root_pad" not in cup["hand_mm_s"]["close"]


def test_the_action_lead_is_0_for_the_next_state_and_the_controllers_delay_for_a_command():
    from apexio_peraction.data.deploy_info import action_leads

    emb = load_embodiment("agibot_g2_eef")
    t = np.arange(240) / 30.0
    states = np.zeros((240, emb.state_dim), np.float32)
    hand = emb.field("state", "l_hand_pose_root")
    states[:, hand.start + 1] = 0.2 * np.sin(2.0 * t)
    a = emb.field("action", "l_hand_pose_root")
    for shift, lead in ((1, 0.0), (9, 0.2667)):
        actions = np.zeros((240, emb.action_dim), np.float32)
        actions[:, a.start : a.stop] = states[np.minimum(np.arange(240) + shift, 239), hand.start : hand.stop]
        got = action_leads(emb, actions, states, [(0, 240)], 30.0)["l_hand_pose_root"]
        assert got["lead_s"] == pytest.approx(lead, abs=0.01) and got["episodes"] == [shift]
    assert action_leads(emb, actions, states, [(0, 240)], 30.0)["r_hand_pose_root"]["lead_s"] is None  # never moves


def test_deploy_info_round_trips_with_one_frame_per_instruction(run_dir):
    assert load_deploy_info(str(run_dir.run)) == json.loads((run_dir.run / DEPLOY_INFO_FILE).read_text())
    assert [f["instruction"] for f in run_dir.info["frames"]] == TASKS
    for f in run_dir.info["frames"]:
        path = frame_path(str(run_dir.run), f["file"])
        assert path and Path(path).read_bytes()[:3] == b"\xff\xd8\xff"  # a JPEG
    assert frame_path(str(run_dir.run), "../deploy_info.json") is None
    assert load_deploy_info(str(run_dir.run.parent)) is None  # a run without it


def test_training_writes_deploy_info_once_and_never_fails_on_it(run_dir, tmp_path, caplog):
    from apexio_peraction.train.run_dir import write_deploy_info_from_dataset

    dataset = SimpleNamespace(root=run_dir.root, embodiment=load_embodiment("agibot_g2_eef"), step=2)
    write_deploy_info_from_dataset(str(tmp_path), dataset)
    written = (tmp_path / DEPLOY_INFO_FILE).stat().st_mtime_ns
    write_deploy_info_from_dataset(str(tmp_path), dataset)
    assert (tmp_path / DEPLOY_INFO_FILE).stat().st_mtime_ns == written  # written once
    broken = SimpleNamespace(root=tmp_path / "nowhere", embodiment=dataset.embodiment, step=2)
    with caplog.at_level("WARNING"):
        write_deploy_info_from_dataset(str(tmp_path / "other"), broken)  # logged, not raised: the run trains on
    assert "not written" in caplog.text and not (tmp_path / "other" / DEPLOY_INFO_FILE).exists()
    write_deploy_info_from_dataset(str(tmp_path / "plain"), SimpleNamespace())  # not a LeRobot reader: nothing to do


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as reply:
            return reply.status, reply.headers["Content-Type"], reply.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers["Content-Type"], e.read()


def test_get_info_answers_beside_the_client_being_served(run_dir):
    from websockets.sync.client import connect

    from apexio.wire._websocket import open_connection
    from apexio_peraction.serve.core import PerActionServer

    model = SimpleNamespace(
        device=torch.device("cpu"),
        cfg=SimpleNamespace(
            vision=SimpleNamespace(cameras=("head",), image_height=8, image_width=8),
            layout=SimpleNamespace(state_dim=3),
        ),
    )
    engine = SimpleNamespace(
        model=model, reset=lambda: None, transform=SimpleNamespace(embodiment=load_embodiment("agibot_g2_eef"))
    )
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"inference": {"num_denoise_steps": 4}, "data": {"num_frames": 16}})
    server = PerActionServer(engine, cfg, run_dir=str(run_dir.run), checkpoint_file="checkpoint_step_200.safetensors")
    server.handshake = lambda: {"protocol_version": 3, "layout": {"state_dim": 56}, "readiness_token": "secret"}
    port = _free_port()
    threading.Thread(target=server.run, args=("127.0.0.1", port), daemon=True).start()
    for _ in range(100):
        try:
            first = open_connection(f"ws://127.0.0.1:{port}", open_timeout=1)
            break
        except OSError:
            time.sleep(0.05)
    first.send(packb({"type": "reset"}))
    assert unpackb(first.recv(timeout=5))["type"] == "reset_ack"

    info = fetch_info(f"127.0.0.1:{port}")  # while `first` holds the one client slot
    assert info["checkpoint"] == {"run": "run", "file": "checkpoint_step_200.safetensors", "step": 200}
    assert info["inference"]["num_denoise_steps"] == 4 and info["inference"]["chunk"] == 15
    assert info["embodiment"]["name"] == "agibot_g2_eef" and "l_aperture" in info["embodiment"]["invert"]
    assert "readiness_token" not in info["handshake"]
    assert [d["text"] for d in info["data"]["instructions"]] == TASKS
    status, kind, body = _get(port, info["data"]["frames"][0]["url"])
    assert (status, kind, body[:3]) == (200, "image/jpeg", b"\xff\xd8\xff")
    assert _get(port, "/info/frames/99.jpg")[0] == 404

    with connect(f"ws://127.0.0.1:{port}") as second:  # the slot is still the first client's
        assert unpackb(second.recv(timeout=5))["code"] == "busy"
    first.close()


def test_info_names_a_hub_snapshot_by_its_repo_id_not_its_commit_hash():
    from apexio_peraction.serve.info import run_name

    snapshot = "/root/.cache/huggingface/hub/models--tencent--Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin/snapshots/0123456789abcdef"
    assert run_name(snapshot) == "tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin@0123456789ab"
    assert run_name("/runs/2026-12-03_04-05-16_debug/") == "2026-12-03_04-05-16_debug"
