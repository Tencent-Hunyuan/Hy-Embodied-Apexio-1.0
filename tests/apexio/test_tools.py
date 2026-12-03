"""The agent guides' tools that need only apexio: the path overlay, the link and request timing, the server's /info
as the guides read it, and the ROS client record report (``tools/``)."""

import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
import websockets.sync.server

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "tools"))
sys.path.insert(0, str(_REPO_ROOT / "examples" / "clients" / "ros"))
import check_link  # noqa: E402
import inspect_server  # noqa: E402
import render_action_overlay  # noqa: E402
import report as report_recording  # noqa: E402
import run_mock_body  # noqa: E402

from apexio.wire.array_codec import packb, unpackb  # noqa: E402
from apexio.wire.policy import handshake_payload  # noqa: E402

K640 = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])


def _camera_T():
    """A camera 1.5 m behind and above a base frame, looking along the base's +x."""
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]  # optical z = base x, optical x = -base y, optical y = -base z
    T[:3, 3] = -T[:3, :3] @ np.array([-1.5, 0.0, 0.8])
    return T


def test_camera_intrinsics_scale_with_the_frame_and_refuse_a_crop(tmp_path):
    K = render_action_overlay.k_from_fov(640, 480, 90, 73.74)
    assert K[0, 0] == pytest.approx(320) and K[0, 2] == 320
    render_action_overlay.save_camera(
        tmp_path / "cam.yaml", {"size": [640, 480], "K": K640, "dist": [0] * 5, "T_cam_base": None}
    )
    cam = render_action_overlay.load_camera(tmp_path / "cam.yaml")
    K2, _ = render_action_overlay.camera_at(cam, 320, 240)
    assert K2[0, 0] == 250 and K2[1, 2] == 120
    with pytest.raises(ValueError, match="aspect"):
        render_action_overlay.camera_at(cam, 400, 240)
    np.testing.assert_allclose(render_action_overlay.tf_to_matrix(1, 2, 3, 0, 0, np.sqrt(0.5), np.sqrt(0.5))[:3, :3],
                               [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-9)  # fmt: skip


def test_extrinsics_are_recovered_from_marked_frames():
    rng = np.random.default_rng(0)
    T = _camera_T()
    xyz = np.c_[rng.uniform(0.2, 0.8, 8), rng.uniform(-0.4, 0.4, 8), rng.uniform(0.6, 1.2, 8)]
    uv = render_action_overlay.project(xyz, K640, np.zeros(5), T)[0] + rng.normal(scale=0.3, size=(8, 2))
    fit, err, held = render_action_overlay.fit_extrinsics(xyz, uv, K640, np.zeros(5))
    np.testing.assert_allclose(fit, T, atol=0.02)
    assert err.max() < 1.5 and held.max() < 3.0
    with pytest.raises(ValueError, match="at least 4"):
        render_action_overlay.fit_extrinsics(xyz[:3], uv[:3], K640, np.zeros(5))


def _red(img):
    return int(((img[:, :, 2] > 200) & (img[:, :, 1] < 60) & (img[:, :, 0] < 60)).sum())


def _ink(img):
    """Saturated pixels: drawn colour on a grey or white frame."""
    img = img.astype(int)
    return int((img.max(2) - img.min(2) > 80).sum())


HAND = [1, 0, 0, 0, 1, 0]  # rot6d of the identity: approach (tool z) up, jaws along y


def test_rot6d_turns_back_into_a_rotation_and_grippers_open_along_the_jaw():
    R = render_action_overlay.rot6d_to_matrix([1, 0, 0, 0.05, 1, 0])  # a model's rot6d: only nearly orthonormal
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(R[:, 2], np.cross(R[:, 0], R[:, 1]))
    grip = {"approach": "z", "jaw": "y", "max_open": 0.08}
    segs, (t0, t1) = render_action_overlay.gripper_segments(np.zeros(3), np.eye(3), 1.0, grip)
    assert np.linalg.norm(t0 - t1) == pytest.approx(0.092) and segs[0][0][2] == pytest.approx(-0.085)
    assert np.linalg.norm(
        np.subtract(*render_action_overlay.gripper_segments(np.zeros(3), np.eye(3), 0.0, grip)[1])
    ) == pytest.approx(0.012)
    assert render_action_overlay.pick_ghosts(np.c_[np.arange(0, 100, 10.0), np.zeros(10)], 25) == [0, 3, 6, 9]


def test_draw_renders_a_chunk_in_2_5d_with_the_hand_now(tmp_path):
    T = _camera_T()
    render_action_overlay.save_camera(tmp_path / "cam.yaml", {"size": [640, 480], "K": K640, "dist": [0] * 5, "T_cam_base": T,
                                                "table_z": 0.75})  # fmt: skip
    cam = render_action_overlay.load_camera(tmp_path / "cam.yaml")
    assert cam["table_z"] == 0.75 and cam["gripper"] == {"approach": "z", "jaw": "y", "max_open": 0.08, "tcp": 0.0}
    frame = np.full((480, 640, 3), 128, np.uint8)
    pred = [[0.35 + 0.03 * k, 0.05 * np.sin(k / 3), 1.0 - 0.01 * k] + HAND for k in range(15)]
    img = render_action_overlay.draw(
        frame, {"predicted": {"poses": pred, "open": np.linspace(1, 0, 15).tolist()}, "now": pred[0]}, cam
    )
    assert img.shape == frame.shape and _ink(img) > 1000
    tube = render_action_overlay.draw(
        frame, {"predicted": [p[:3] for p in pred]}, cam
    )  # xyz only: the tube, no grippers
    assert 0 < _ink(tube) < _ink(img)
    assert not np.array_equal(render_action_overlay.draw(frame, {"now": pred[0], "now_open": 0.0}, cam),
                              render_action_overlay.draw(frame, {"now": pred[0]}, cam))  # fmt: skip


def test_an_overlay_that_shows_none_of_the_path_says_so():
    cam = {"size": [640, 480], "K": K640, "dist": np.zeros(5), "T_cam_base": _camera_T()}
    ahead = [[0.35 + 0.03 * k, 0.0, 1.0] + HAND for k in range(10)]
    behind = [[-2.0 - 0.03 * k, 0.0, 1.0] + HAND for k in range(10)]  # behind the camera: projects, but not in view
    assert (
        render_action_overlay.in_view(cam, 640, 480, ahead) == 1.0
        and render_action_overlay.in_view(cam, 640, 480, behind) == 0.0
    )
    assert render_action_overlay.in_view(cam, 640, 480, ahead + behind) == 0.5
    assert "show nothing" not in render_action_overlay.view_summary([1.0, 0.0])
    assert "show nothing" in render_action_overlay.view_summary([0.0, 0.0])


def test_a_wrist_pose_is_drawn_and_fitted_at_its_tool_point(tmp_path):
    grip = {"approach": "z", "jaw": "y", "max_open": 0.08, "tcp": 0.15}
    rows = [[0.3, 0.0, 0.9] + HAND, [0.4, 0.1, 0.9] + HAND]  # approach up
    np.testing.assert_allclose(render_action_overlay.tool_rows(rows, grip)[:, :3], [[0.3, 0, 1.05], [0.4, 0.1, 1.05]])
    np.testing.assert_allclose(render_action_overlay.tool_rows([r[:3] for r in rows], grip), [r[:3] for r in rows])
    T, rng = _camera_T(), np.random.default_rng(1)
    pose = [[rng.uniform(0.2, 0.8), rng.uniform(-0.4, 0.4), rng.uniform(0.6, 1.2)] + HAND for _ in range(8)]
    uv = render_action_overlay.project(render_action_overlay.tool_rows(pose, grip)[:, :3], K640, np.zeros(5), T)[0]
    render_action_overlay.save_camera(tmp_path / "cam.yaml", {"size": [640, 480], "K": K640, "dist": [0] * 5, "T_cam_base": None,
                                                "gripper": grip})  # fmt: skip
    (tmp_path / "points.json").write_text(json.dumps([{"pose": p, "uv": q.tolist()} for p, q in zip(pose, uv)]))
    assert (
        render_action_overlay.main(
            ["fit", "--camera", str(tmp_path / "cam.yaml"), "--points", str(tmp_path / "points.json")]
        )
        == 0
    )
    cam = render_action_overlay.load_camera(tmp_path / "cam.yaml")
    assert cam["gripper"]["tcp"] == 0.15
    np.testing.assert_allclose(cam["T_cam_base"], T, atol=1e-3)


def test_record_overlays_draw_each_chunk_on_the_frame_it_was_planned_on(tmp_path):
    T = _camera_T()
    render_action_overlay.save_camera(
        tmp_path / "cam.yaml", {"size": [640, 480], "K": K640, "dist": [0] * 5, "T_cam_base": T}
    )
    frames = tmp_path / "frames"
    frames.mkdir()
    rows = []
    for step in range(1, 11):
        rows.append({"step": step, "stamp": step / 15, "chunk": 1, "published": True,
                     "state": {"hand": [0.3 + 0.02 * step, 0.0, 0.9] + HAND}, "action": {}})  # fmt: skip
    for req in (1, 6):
        cv2.imwrite(str(frames / f"{req:06d}_head.jpg"), np.full((240, 320, 3), 255, np.uint8))  # half size
        rows.append(
            {
                "chunk": req,
                "requested": req,
                "received_step": req,
                "latency_ms": 50.0,
                "actions": [{"hand": [0.3 + 0.05 * k, 0.1 * k, 0.9] + HAND, "grip": [0.2 * k]} for k in range(5)],
            }
        )
    (tmp_path / "rec.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    written = render_action_overlay.record_overlays(
        render_action_overlay.load_camera(tmp_path / "cam.yaml"),
        tmp_path / "rec.jsonl",
        frames,
        ["hand"],
        "head",
        tmp_path / "out",
        grippers={"hand": "grip"},
        inverted={"grip"},
    )
    assert [p.name for p in written] == ["chunk_000001.png", "chunk_000006.png"]
    first, second = (cv2.imread(str(p)) for p in written)
    assert _ink(first) > 100 and _ink(second) > _ink(first)  # the second also has the first chunk, faded
    np.testing.assert_allclose(render_action_overlay.gripper_opening([0.0, 0.25, 1.0], inverted=True), [1.0, 0.75, 0.0])


def test_check_link_times_round_trips_throughput_and_requests():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed = s.getsockname()[1]
    ms, lost = check_link.rtt("127.0.0.1", closed, count=3)
    assert len(ms) == 3 and lost == 0
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ready = threading.Event()
    threading.Thread(target=check_link.sink, kwargs={"port": port, "host": "127.0.0.1", "once": True, "ready": ready},
                     daemon=True).start()  # fmt: skip
    assert ready.wait(5) and check_link.throughput("127.0.0.1", port, seconds=0.3) > 1.0
    # bandwidth() returns two triples
    raw, fitted = check_link.bandwidth(3, (480, 640), 15, (192, 256))
    assert raw[2] == pytest.approx(41.47, abs=0.01) and fitted[2] == pytest.approx(6.64, abs=0.01)  # MB/s


def _time_a_policy_server(reply_extra: dict) -> dict:
    """``check_link.time_policy`` against a fake policy server whose action replies also carry ``reply_extra``."""

    def handler(conn):
        for raw in conn:
            msg = unpackb(raw)
            if msg["type"] == "ping":
                pong = handshake_payload(capabilities=[], action_dim=2, state_dim=3, cameras=["head_camera"],
                                         image_size=(6, 8), control_fps=15.0)  # fmt: skip
                conn.send(packb({"type": "pong", **pong}))
            elif msg["type"] == "reset":
                conn.send(packb({"type": "reset_ack"}))
            else:
                assert msg["images"]["head_camera"].shape == (6, 8, 3)
                conn.send(packb({"type": "action", "actions": [[0.0, 0.0]] * msg["count"], "latency_ms": 1.0,
                                 **reply_extra}))  # fmt: skip

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = websockets.sync.server.serve(handler, "127.0.0.1", port, compression=None, max_size=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        return check_link.time_policy(f"127.0.0.1:{port}", requests=4, count=5)
    finally:
        server.shutdown()


def test_check_link_times_a_policy_server():
    res = _time_a_policy_server({})
    assert len(res["wall_ms"]) == 4 and res["server_ms"] == [1.0] * 4 and res["frame"] == (6, 8)
    assert res["stages_ms"] == {} and any("APEXIO_PERACTION_TIMING=1" in line for line in check_link.breakdown(res))


def test_check_link_splits_a_request_by_the_servers_stages():
    # what a server run with APEXIO_PERACTION_TIMING=1 puts in its replies; its own total is 5 ms, the rest of the wall is outside
    stages = {
        "unpack": 0.5,
        "preprocess/decode": 0.5,
        "preprocess": 1.0,
        "policy/engine": 2.5,
        "policy": 3.0,
        "pack": 0.5,
    }
    res = _time_a_policy_server({"timing": {"stages_ms": stages, "server_ms": 5.0, "payload_bytes": 100}})
    assert res["stages_ms"]["policy"] == [3.0] * 4 and res["timed_server_ms"] == [5.0] * 4
    assert all(o == pytest.approx(w - 5.0) for o, w in zip(res["outside_ms"], res["wall_ms"]))
    lines = check_link.breakdown(res)
    names = [line.split()[0] for line in lines[2:-1]]
    assert names == [
        "unpack",
        "preprocess",
        "decode",
        "policy",
        "engine",
        "pack",
    ]  # running order, children under parents
    assert lines[-1].startswith("largest share: policy, 3.0 ms")


INFO = {
    "server": "apexio-peraction serve core",
    "checkpoint": {"run": "r", "file": "checkpoint_step_9.safetensors", "step": 9},
    "embodiment": {
        "name": "b",
        "state": [["arm", 2, "joint"], ["grip", 1, "aperture"]],
        "action": [],
        "grippers": ["grip"],
        "invert": ["grip"],
        "relative": [],
        "flip_rotation": [],
        "masked_state": [],
    },  # fmt: skip
    "normalization": {"state": {"arm": {"mean": [0, 0], "std": [0.1, 0.1]}, "grip": {"mean": [0.5], "std": [0.1]}}},
    "data": {
        "instructions": [{"text": "pick up the right-hand cup", "episodes": 3}],
        "state_range": {"arm": {"min": [-1, -1], "max": [1, 1]}},
        "start_state": {"arm": {"min": [-0.1, -0.1], "max": [0.1, 0.1]}},
    },  # fmt: skip
}


def test_inspect_server_names_look_alike_characters_and_out_of_range_states():
    assert "pick up the right-hand cup" in inspect_server.summary(INFO)
    assert "action lead: not reported" in inspect_server.summary(INFO)
    assert "not reported" in inspect_server.grippers(INFO)
    grasps = {"grip": {"lift": {"episodes": 2, "grasps": 2, "hold": {"min": 0.5, "median": 0.55, "max": 0.6},
                                "hold_std": 0.01, "close_s": 0.4, "open_s": 0.3,
                                "hand_mm_s": {"close": {"arm": 5.0}, "open": {"arm": 2.0}}},
                       "walk": {"episodes": 1, "grasps": 0}}}  # fmt: skip
    table = inspect_server.grippers({**INFO, "data": {**INFO["data"], "gripper_grasps": grasps}})
    assert "'lift': 2 episodes, 2 grasps; hold 0.5 / 0.55 / 0.6 (std 0.01); close 0.4 s" in table
    assert "'walk': 1 episodes, no grasp" in table
    led = {**INFO, "data": {**INFO["data"], "action_lead_s": {"arm": 0.0}}}
    assert "action lead over the measured state, s (0: the next state; > 0: a command): {'arm': 0.0}" in (
        inspect_server.summary(led)
    )
    assert inspect_server.check_instruction("pick up the right-hand cup", INFO) == []
    problems = inspect_server.check_instruction("pick up the right\u2011hand cup", INFO)
    assert "U+2011 NON-BREAKING HYPHEN" in "\n".join(problems) and "closest" in problems[-1]
    out = inspect_server.check_state({"arm": [0.05, 2.0], "grip": [0.9]}, INFO)
    assert any("arm dims [1]" in o and "the data's range" in o for o in out)
    assert any("grip dims [0]: z = [-4.0]" in o for o in out)  # inverted first: 1 - 0.9 = 0.1, (0.1 - 0.5) / 0.1


def test_report_recording_numbers_and_three_curves():
    steps = [{"step": s, "stamp": s / 15, "chunk": 1 + (s - 1) // 4 * 4, "published": s > 2,
              "state": {"grip": [-0.45]}, "action": {"grip": [-0.9 * (s % 2)]}} for s in range(1, 13)]  # fmt: skip
    chunks = [
        {"chunk": c, "requested": c, "received_step": c + 1, "latency_ms": 40.0 + c, "actions": [{"grip": [0.5]}] * 6}
        for c in (1, 5, 9)
    ]
    cfg = {"rate_hz": 15, "units": {"grip": [0.0, -0.9]}, "limits": {"grip": 1.0}}
    rep = report_recording.numbers(steps, chunks, cfg)
    assert (rep["steps"], rep["published"], rep["chunks"]) == (12, 10, 3)
    assert rep["latency_ms"]["max"] == 49.0 and rep["skipped_per_chunk"]["median"] == 1.0
    assert {k: v for k, v in rep["fields"]["grip"].items() if k != "gripper"} == {"max_action_minus_state": 0.45,
                                                                                    "limit": 1.0}  # fmt: skip
    assert rep["fields"]["grip"]["gripper"]["closes"] == 4  # with units: a gripper, its command crossing 0.5
    assert rep["published_interval_ms"]["median"] == pytest.approx(66.67, abs=0.01)
    assert report_recording.to_robot("grip", 0.5, cfg) == pytest.approx(-0.45)
    img = report_recording.three_curves(steps, chunks, "grip", 0, cfg)
    assert img.shape == (460, 1200, 3) and _red(img) > 20


def test_report_recording_splits_the_latency_by_the_recorded_timing():
    stages = {"unpack": 1.0, "preprocess/decode": 2.0, "preprocess": 4.0, "policy": 30.0, "pack": 1.0}
    timing = {"fit_ms": 3.0, "send_ms": 50.0, "server": {"server_ms": 36.0, "stages_ms": stages}}
    chunks = [{"chunk": c, "requested": c, "received_step": c + 1, "latency_ms": 70.0, "timing": timing,
               "actions": [{"x": [0.0]}]} for c in (1, 5, 9)]  # fmt: skip
    steps = [{"step": 1, "stamp": 0.0, "chunk": 1, "published": True, "state": {"x": [0.0]}, "action": {"x": [0.0]}}]
    split = report_recording.numbers(steps, chunks)["latency_split_ms"]
    assert split["requests"] == 2  # the first chunk pays the warm-up
    assert split["fit"]["median"] == 3.0 and split["send"]["median"] == 50.0
    assert split["wait"]["median"] == 17.0  # 70 - 3 - 50: the request thread starting, the loop noticing the reply
    assert split["server"]["median"] == 36.0 and split["network"]["median"] == 14.0  # 50 - 36
    assert list(split["stages"]) == ["unpack", "preprocess", "preprocess/decode", "policy", "pack"]
    assert split["largest"] == "policy"
    # without the server's stages: fit, send and wait only
    bare = [{**c, "timing": {"fit_ms": 3.0, "send_ms": 60.0}} for c in chunks]
    split = report_recording.numbers(steps, bare)["latency_split_ms"]
    assert "stages" not in split and split["largest"] == "send"
    # a record from before the timing was kept has no split
    assert "latency_split_ms" not in report_recording.numbers(
        steps, [{k: v for k, v in c.items() if k != "timing"} for c in chunks]
    )


def test_report_recording_counts_a_grippers_closes_opens_and_regrasps():
    seq = [0.0] * 5 + [-0.91] * 10 + [0.0] * 3 + [-0.91] * 8 + [0.0] * 5  # a grasp, a release grasped again, a release
    steps = [{"step": s + 1, "stamp": s / 15, "chunk": 1, "published": True, "action": {"grip": [v]},
              "state": {"grip": [-0.8 if v else 0.0]}} for s, v in enumerate(seq)]  # fmt: skip
    cfg = {"rate_hz": 15, "grasp": {"grip": {"opened": 0.0, "closed": -0.91, "close_above": 0.35, "open_below": 0.5}}}
    g = report_recording.numbers(steps, [], cfg)["fields"]["grip"]["gripper"]
    assert (g["closes"], g["opens"], g["regrasped_within_1s"], g["ends"]) == (2, 2, 1, "open")
    assert g["measured_while_closed"]["median"] == pytest.approx(0.8 / 0.91, abs=1e-3)  # the fingers stop on the object
    units = report_recording.numbers(steps, [], {"rate_hz": 15, "units": {"grip": [0.0, -0.9]}})["fields"]["grip"]
    assert units["gripper"]["closes"] == 2 and "tracking_delay_ms" not in units
    assert g["dry_run"] is False
    dry = report_recording.numbers([{**s, "published": False} for s in steps], [], cfg)["fields"]["grip"]["gripper"]
    assert (dry["closes"], dry["opens"], dry["dry_run"]) == (2, 2, True)  # what the client would have sent


def test_report_recording_measures_the_tracking_delay():
    # each command (the target for the end of its step) measured 3 steps after that: 200 ms at 15 Hz
    steps = [{"step": s, "stamp": s / 15, "chunk": 1, "published": True, "action": {"x": [0.004 * s]},
              "state": {"x": [0.004 * max(0, s - 4)]}} for s in range(1, 81)]  # fmt: skip
    chunks = [{"chunk": 1, "requested": 1, "received_step": 1, "actions": [{"x": [0.0]}] * 6}]
    rep = report_recording.numbers(steps, chunks, {"rate_hz": 15})
    assert rep["fields"]["x"]["tracking_delay_ms"] == pytest.approx(200.0, abs=4)
    still = [dict(s, action={"x": [0.0]}, state={"x": [0.0]}) for s in steps]
    assert "tracking_delay_ms" not in report_recording.numbers(still, chunks, {"rate_hz": 15})["fields"]["x"]


def test_report_recording_measures_each_boundary_against_the_running_command():
    v = 0.004

    def record(lead):
        # up to step 19 the command moves v a step; the chunk asked at 19 plans from 2 steps behind the command
        steps = [{"step": s, "stamp": s / 15, "chunk": 1, "published": True, "action": {"x": [v * s]},
                  "state": {"x": [0.0]}} for s in range(1, 20)]  # fmt: skip
        new = {"chunk": 19, "requested": 19, "received_step": 20, "actions": [{"x": [v * (17 + k)]} for k in range(8)]}
        for s in range(20, 24):
            i = s - 19 + lead
            steps.append({"step": s, "stamp": s / 15, "chunk": 19, "published": True, "action": {"x": [v * (17 + i)]},
                          "state": {"x": [0.0]}, "lead": {"x": lead}})  # fmt: skip
        first = {"chunk": 1, "requested": 1, "received_step": 1, "actions": [{"x": [v * (1 + k)]} for k in range(8)]}
        return report_recording.numbers(steps, [first, new], {"rate_hz": 15})["fields"]["x"]

    behind = record(0)
    assert behind["boundary_step"]["median"] == pytest.approx(-1.0)  # 2 steps back where 1 forward was due
    assert behind["missing_lead_steps"]["median"] == pytest.approx(2.0)
    led = record(2)
    assert led["boundary_step"]["median"] == pytest.approx(1.0) and led["missing_lead_steps"]["median"] == 0.0


def test_mock_body_shows_a_scene_picture_as_the_head_camera(tmp_path):
    cv2.imwrite(str(tmp_path / "scene.png"), np.full((40, 60, 3), 200, np.uint8))
    frame, shape = run_mock_body.scene(tmp_path / "scene.png")
    assert frame[:2] == b"\xff\xd8" and shape == (40, 60, 3)


def test_launch_demo_moves_off_a_default_port_another_process_holds():
    """9100, the hub's default, is also node_exporter's: a taken port falls back to a free one instead of the hub dying."""
    import launch_demo

    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen()
        taken = held.getsockname()[1]
        moved = launch_demo._port(taken, "hub")
    assert moved != taken and moved > 0
    free = launch_demo._free_port()
    assert launch_demo._port(free, "hub") == free


def test_launch_demo_runs_the_zero_gpu_closed_loop_and_shuts_it_down():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # launch_demo starts its processes without it
    if subprocess.run([sys.executable, "-c", "import apexio"], env=env, capture_output=True).returncode:
        pytest.skip("launch_demo starts installed packages: pip install -e packages/apexio")
    ports = [f"--{name}-port=0" for name in ("console", "control", "health", "hub", "stream", "gateway", "policy")]
    run = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "tools" / "launch_demo.py"), *ports, "--exit-after-s", "3"],
        env={**env, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"},
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:]
    assert "Apexio local stack ready (mock policy, no GPU)" in run.stdout
    assert "policy.infer" in run.stdout  # the mock robot's observations went through control to the policy
