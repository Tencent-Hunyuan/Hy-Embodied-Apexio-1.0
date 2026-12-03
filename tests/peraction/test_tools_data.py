"""The agent guides' post-training and offline tools (``tools/check_data.py``, ``tools/evaluate_open_loop.py``) on the
synthetic G2 dataset: what they report is what the stops show the user."""

import json
import socket
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("av")
torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import check_data  # noqa: E402
import evaluate_open_loop  # noqa: E402
from synthetic_eef import TASKS, make_dataset  # noqa: E402

from apexio_peraction.data.embodiment import load_embodiment  # noqa: E402


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("tools") / "data")


def test_inventory_lists_every_signal_of_a_lerobot_dataset(dataset):
    inv = check_data.inventory(dataset)
    names = {s["signal"]: s for s in inv["signals"]}
    assert inv["format"].startswith("LeRobot") and inv["instructions"] == TASKS
    assert len(names["observation.state"]["min"]) == 56 and names["observation.images.head"]["shape"] == [3, 48, 64]


def test_inventory_probes_each_video_as_training_decodes_it(dataset, tmp_path):
    import av

    head = next(s for s in check_data.inventory(dataset)["signals"] if s["signal"] == "observation.images.head")
    assert head["kind"] == "video" and head["codec"] == "mpeg4" and head["size"] == "64x48"
    assert head["keyframe_interval"] == 8 and head["decode_fps"] > 0
    with av.open(str(tmp_path / "long_gop.mp4"), "w") as out:  # ffmpeg's default 250 on a 30-frame file: one keyframe
        stream = out.add_stream("mpeg4", rate=30)
        stream.height, stream.width, stream.pix_fmt, stream.options = 48, 64, "yuv420p", {"g": "250"}
        for _ in range(30):  # a still scene, so that no scene cut adds a keyframe
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 128, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    assert check_data.probe_video(tmp_path / "long_gop.mp4")["keyframe_interval"] == ">= 30"


def test_inventory_reads_the_size_of_encoded_images():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 48)).save(buf, format="JPEG")
    assert check_data.encoded_image_size(np.frombuffer(buf.getvalue(), np.uint8)) == "jpeg 64x48"
    assert check_data.encoded_image_size(b"pick up the cup") is None


def test_check_reports_route_ds_items(dataset, tmp_path):
    results = {name: (verdict, value) for name, verdict, value in
               check_data.check(dataset, load_embodiment("agibot_g2_eef"), frames_out=str(tmp_path))}  # fmt: skip
    assert results["dims"][0] == "ok" and results["fps / target_fps"][0] == "ok"
    assert results["gripper action.l_aperture in [0, 1]"][0] == "ok"
    assert (
        results["rot6d action.l_hand_pose_root: unit, orthogonal columns"][0] == "fail"
    )  # random numbers, not rotations
    assert results["action source of l_aperture"][0] == "warn"  # unrelated random rows
    assert "not the state shifted in time" in results["action source of r_hand_pose_root"][1]
    assert results["camera head: first frame decodes"][0] == "ok" and (tmp_path / "head.jpg").exists()


def test_check_tells_the_next_state_from_a_command_and_a_converter_off_by_one():
    emb = load_embodiment("agibot_g2_eef")
    t = np.arange(300) / 30.0
    states = np.zeros((300, emb.state_dim), np.float32)
    hand = emb.field("state", "r_hand_pose_root")
    states[:, hand.start] = 0.3 + 0.1 * np.sin(1.5 * t)  # one smooth reach back and forth, 10 s at 30 fps
    states[:, hand.start + 3 : hand.stop] = [1, 0, 0, 0, 1, 0]
    a = emb.field("action", "r_hand_pose_root")
    bounds = [(0, 150), (150, 300)]

    def source(shift):
        actions = np.zeros((300, emb.action_dim), np.float32)
        for lo, hi in bounds:
            actions[lo:hi, a.start : a.stop] = states[
                np.minimum(np.arange(lo, hi) + shift, hi - 1), hand.start : hand.stop
            ]
        return {n: (v, m) for n, v, m in check_data._check_action_source(emb, actions, states, bounds, 30.0)}

    verdict, message = source(1)["action source of r_hand_pose_root"]
    assert verdict == "ok" and message.startswith("the next state")
    verdict, message = source(7)["action source of r_hand_pose_root"]  # a controller 6 frames behind its command
    assert verdict == "ok" and "a command leading the state by 200 ms (6.0 frames)" in message
    verdict, message = source(0)["action source of r_hand_pose_root"]
    assert verdict == "warn" and "the current state" in message
    assert source(1)["action source of l_aperture"] == ("ok", "the field never moves: no lead to measure")


def test_slot_table_and_the_init_it_must_produce(tmp_path):
    from safetensors.torch import save_file

    from apexio_peraction.train.pretrain_slicing import IN_LAYERS, OUT_LAYERS, slice_state_dict

    emb = load_embodiment("agibot_g2_eef")
    rows, inherited = check_data.slot_table(emb)
    assert inherited == {"state": 20, "action": 20}
    assert next(r for r in rows if r.get("field") == "l_hand_wrench_root")["init"] == "zero (no prior)"
    g = torch.Generator().manual_seed(0)
    pre = {}
    for name in IN_LAYERS:
        pre[f"peraction.{name}.weight"] = torch.randn(8, 100, generator=g)
    for name in OUT_LAYERS:
        pre[f"peraction.{name}.weight"], pre[f"peraction.{name}.bias"] = (
            torch.randn(100, 8, generator=g),
            torch.randn(100, generator=g),
        )
    init = slice_state_dict(pre, emb)
    save_file(pre, tmp_path / "pre.safetensors")
    save_file(init, tmp_path / "init.safetensors")
    assert all(
        v == "ok"
        for _, v, _ in check_data.verify_init(emb, tmp_path / "init.safetensors", tmp_path / "pre.safetensors")
    )
    init["peraction.action_out.weight"][3, 0] = 1.0  # a dim that has no slot, no longer zero
    save_file(init, tmp_path / "bad.safetensors")
    bad = dict(
        (n, v) for n, v, _ in check_data.verify_init(emb, tmp_path / "bad.safetensors", tmp_path / "pre.safetensors")
    )
    assert bad["action_out"] == "fail" and bad["action_in"] == "ok"


def test_eval_open_loop_replays_an_episode_and_scores_each_field(dataset, tmp_path):
    import websockets.sync.server

    from apexio.wire.array_codec import packb, unpackb
    from apexio.wire.policy import handshake_payload

    emb = load_embodiment("agibot_g2_eef")
    action = np.stack(__import__("pandas").read_parquet(dataset / "data/chunk-000/file-000.parquet")["action"])
    seen = []

    def handler(conn):
        for raw in conn:
            msg = unpackb(raw)
            if msg["type"] == "ping":
                pong = handshake_payload(
                    capabilities=[], action_dim=32, state_dim=56, gripper_dims=emb.gripper_dims, control_fps=15.0,
                    action_fields=[(f.name, f.stop - f.start) for f in emb.action],
                    state_fields=[(f.name, f.stop - f.start) for f in emb.state],
                    cameras=[f"{c.name}_camera" for c in emb.cameras], image_size=(48, 64),
                )  # fmt: skip
                conn.send(packb({"type": "pong", **pong}))
            elif msg["type"] == "reset":
                conn.send(packb({"type": "reset_ack"}))
            else:
                seen.append(msg)
                t = len(seen) * 30 - 30  # the request frames: 0, 30
                ks = np.minimum(t + 2 * (1 + np.arange(msg["count"])) - 1, 39)
                conn.send(packb({"type": "action", "actions": action[ks].tolist()}))  # the demonstration itself

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = websockets.sync.server.serve(handler, "127.0.0.1", port, compression=None, max_size=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    import render_action_overlay

    T = np.eye(4)
    T[2, 3] = 3.0  # the random xyz in [-1, 1] lie in front of the camera
    render_action_overlay.save_camera(
        tmp_path / "cam.yaml",
        {"size": [64, 48], "K": [[50, 0, 32], [0, 50, 24], [0, 0, 1]], "dist": [0] * 5, "T_cam_base": T},
    )
    try:
        evaluate_open_loop.main(["--server", f"127.0.0.1:{port}", "--data-root", str(dataset), "--episode", "0",
                        "--camera", str(tmp_path / "cam.yaml"), "--field", "l_hand_pose_root",
                        "--gripper", "l_hand_pose_root=l_aperture", "--out", str(tmp_path / "out")])  # fmt: skip
    finally:
        server.shutdown()
    report = json.loads((tmp_path / "out/report.json").read_text())
    assert report["requests"] == 2 and report["instruction"] == TASKS[0] and seen[0]["instruction"] == TASKS[0]
    assert seen[0]["images"]["head_camera"].shape == (48, 64, 3)
    assert all(r["ratio"] < 1e-6 for r in report["fields"] if r["moves"])  # it returned the demonstration
    still = {"field": "r_joints", "error": 0.002, "hold": 0.0, "ratio": 2e7, "moves": False}
    assert evaluate_open_loop._row(still).split()[-2:] == ["-", "(still)"]  # no 2e7 "ratio" for an arm at rest
    assert report["overlays"].startswith("2 images, 0 with no path point inside")
    assert sorted(p.name for p in (tmp_path / "out").glob("overlay_*.png")) == [
        "overlay_000000.png",
        "overlay_000030.png",
    ]
