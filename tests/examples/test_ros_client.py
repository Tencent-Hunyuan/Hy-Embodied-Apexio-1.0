"""The ROS-free core of the example robot client: conversions, config checks, sync, chunk scheduling, both backends.

python -m pytest tests/examples
"""

import math
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

ROS_DIR = Path(__file__).resolve().parents[2] / "examples" / "clients" / "ros"
sys.path.insert(0, str(ROS_DIR))

import client as rc
import cv2
import messages as rm
import numpy as np
import pytest
import yaml


def _stamp(t):
    return NS(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ------------------------------------------------------------------------------------------------------- conversions


def test_rot6d_is_the_first_two_columns_and_quaternions_are_xyzw():
    s = math.sqrt(0.5)
    pose = NS(position=NS(x=1.0, y=2.0, z=3.0), orientation=NS(x=0.0, y=0.0, z=s, w=s))  # 90 deg about z
    np.testing.assert_allclose(rm.pose_vector(pose), [1, 2, 3, 0, 1, 0, -1, 0, 0], atol=1e-6)
    ident = NS(position=NS(x=0.0, y=0.0, z=0.0), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))
    np.testing.assert_allclose(rm.pose_vector(ident)[3:], [1, 0, 0, 0, 1, 0], atol=1e-6)


def test_pose_round_trip_through_a_published_message():
    rng = np.random.default_rng(0)

    class PoseStamped:
        def __init__(self):
            self.header = NS(stamp=None, frame_id="")
            self.pose = NS(position=NS(x=0, y=0, z=0), orientation=NS(x=0, y=0, z=0, w=1))

    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        v = rm.pose_vector(NS(position=NS(x=0.1, y=-0.2, z=0.3), orientation=NS(x=q[0], y=q[1], z=q[2], w=q[3])))
        noisy = v + np.r_[np.zeros(3), rng.normal(scale=1e-3, size=6)]  # model rot6d is only nearly orthonormal
        msg = rm.write("pose", PoseStamped, noisy, {"frame_id": "base_link"}, "t")
        assert msg.header.frame_id == "base_link" and msg.header.stamp == "t"
        np.testing.assert_allclose(rm.pose_vector(msg.pose), v, atol=5e-3)


def test_images_come_back_rgb_whatever_the_encoding():
    rgb = np.random.default_rng(1).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    padded = np.zeros((4, 5 * 3 + 7), np.uint8)
    padded[:, :15] = rgb[:, :, ::-1].reshape(4, 15)
    msg = NS(encoding="bgr8", height=4, width=5, step=22, data=padded.tobytes())
    np.testing.assert_array_equal(rm.image_rgb(msg), rgb)
    mono = NS(encoding="mono8", height=4, width=5, step=5, data=rgb[:, :, 0].tobytes())
    assert rm.image_rgb(mono).shape == (4, 5, 3)
    _, png = cv2.imencode(".png", rgb[:, :, ::-1])
    np.testing.assert_array_equal(rm.compressed_rgb(NS(format="png", data=png.tobytes())), rgb)
    with pytest.raises(ValueError):
        rm.image_rgb(NS(encoding="16UC1", height=1, width=1, step=2, data=b"00"))


def test_joint_states_are_read_by_name_and_odometry_splits():
    js = NS(name=["b", "a", "g"], position=[2.0, 1.0, 0.5])
    np.testing.assert_allclose(rm.read("joint_state", js, {"names": ["a", "b"], "topic": "/j"}), [1, 2])
    with pytest.raises(ValueError, match="no \\['c'\\]"):
        rm.read("joint_state", js, {"names": ["c"], "topic": "/j"})
    s = math.sqrt(0.5)
    odom = NS(
        pose=NS(pose=NS(position=NS(x=1.0, y=2.0, z=0.0), orientation=NS(x=0.0, y=0.0, z=s, w=s))),
        twist=NS(twist=NS(linear=NS(x=0.3, y=0.1, z=0.0), angular=NS(x=0.0, y=0.0, z=-0.2))),
    )
    np.testing.assert_allclose(rm.read("odom_se2", odom, {}), [1, 2, math.pi / 2], atol=1e-6)
    np.testing.assert_allclose(rm.read("odom_twist", odom, {}), [0.3, 0.1, -0.2], atol=1e-6)


def test_stamped_base_and_wrench_kinds():
    s = math.sqrt(0.5)
    pose = NS(pose=NS(position=NS(x=1.0, y=2.0, z=0.0), orientation=NS(x=0.0, y=0.0, z=s, w=s)))
    np.testing.assert_allclose(rm.read("pose_se2", pose, {}), [1, 2, math.pi / 2], atol=1e-6)
    twist = NS(twist=NS(linear=NS(x=0.3, y=0.1, z=0.0), angular=NS(x=0.0, y=0.0, z=-0.2)))
    np.testing.assert_allclose(rm.read("twist_stamped", twist, {}), [0.3, 0.1, -0.2], atol=1e-6)
    wrench = NS(wrench=NS(force=NS(x=1.0, y=2.0, z=3.0), torque=NS(x=-1.0, y=-2.0, z=-3.0)))
    np.testing.assert_allclose(rm.read("wrench", wrench, {}), [1, 2, 3, -1, -2, -3])

    class TwistStamped:
        def __init__(self):
            self.header = NS(stamp=None, frame_id="")
            self.twist = NS(linear=NS(x=0, y=0, z=0), angular=NS(x=0, y=0, z=0))

    msg = rm.write("twist_stamped", TwistStamped, np.float32([0.2, 0.0, 0.1]), {"frame_id": "base_link"}, "t")
    assert (msg.header.frame_id, msg.header.stamp) == ("base_link", "t")
    assert [msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z] == pytest.approx([0.2, 0.0, 0.1])


def test_ros1_and_ros2_stamps():
    assert rm.stamp_s(NS(sec=3, nanosec=500_000_000)) == 3.5
    assert rm.stamp_s(NS(secs=3, nsecs=250_000_000)) == 3.25


# ------------------------------------------------------------------------------------------------------------ config

BASE = {
    "backend": "policy",
    "server": "127.0.0.1:1",
    "instruction": "lift",
    "rate_hz": 15,
    "replan_steps": 4,
    "dry_run": False,
    "chunk": 6,
    "inference_mode": "parallel",
    "cameras": {"head": {"topic": "/head"}},
    "state": {
        "arm": {"topic": "/joints", "type": "joint_state", "names": ["j1", "j2"]},
        "grip": {"topic": "/grip", "type": "float"},
    },
    "action": {
        "arm": {"topic": "/arm_cmd", "type": "joint_state", "names": ["j1", "j2"]},
        "grip": {"topic": "/grip_cmd", "type": "float"},
    },
}


def _cfg(tmp_path, **over):
    d = {**BASE, **over}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(d))
    return rc.load_config(str(path))


def test_the_example_config_loads():
    cfg = rc.load_config(str(ROS_DIR / "configs" / "robotwin.yaml"))
    assert set(cfg["state"]) == set(cfg["action"]) and cfg["dry_run"] is True


def test_config_refuses_a_second_gripper_conversion_and_unnamed_joints(tmp_path):
    with pytest.raises(ValueError, match="twice"):
        _cfg(tmp_path, backend="control", units={"grip": [0, 0.08]})
    with pytest.raises(ValueError, match="names"):
        _cfg(tmp_path, state={**BASE["state"], "arm": {"topic": "/joints", "type": "joint_state"}})
    with pytest.raises(ValueError, match="one topic, one message type"):
        _cfg(tmp_path, state={**BASE["state"], "grip": {"topic": "/joints", "type": "float"}})
    with pytest.raises(ValueError, match="instruction"):
        _cfg(tmp_path, instruction="")
    assert _cfg(tmp_path)["sync"] == {"tolerance_s": 0.04, "stale_s": 0.5, "trigger": "head"}


class FakeBackend:
    """Action i of the chunk requested at step s: arm = state + 0.01 * (i + 1), grip = 100 * s + i (an id)."""

    def __init__(self, gate=None):
        self.state_fields = ("arm", "grip")
        self.state_dims = {"arm": 2, "grip": 1}
        self.action_dims = {"arm": 2, "grip": 1}
        self.cameras = ("head",)
        self.chunk, self.rate_hz = 6, 15.0
        self.gate, self.requests = gate, []

    def request(self, step, images, history):
        self.requests.append((step, [dict(f) for f in history], set(images)))
        if self.gate is not None:
            assert self.gate.wait(5)
            self.gate.clear()
        arm = history[-1]["state"][:2]
        acts = [
            (
                np.r_[arm + 0.01 * (i + 1), 100 * step + i].astype(np.float32),
                {"arm": (arm + 0.01 * (i + 1)).astype(np.float32), "grip": np.float32([100 * step + i])},
            )
            for i in range(self.chunk)
        ]
        return step, acts

    def close(self):
        pass


class Clock:
    def __init__(self):
        self.t = 100.0


def _runner(cfg, backend, clock, published):
    sync = rc.ObservationSynchronizer(cfg)
    runner = rc.RosClientRunner(cfg, backend, sync, published.append, lambda: clock.t)
    return runner, sync


def _wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def _observe(sync, clock, arm=(0.0, 0.0), grip=0.5):
    clock.t += 1 / 15
    sync.put("head", clock.t, np.zeros((8, 8, 3), np.uint8))
    sync.put("arm", clock.t - 0.01, np.float32(arm))
    sync.put("grip", clock.t + 0.005, np.float32([grip]))


def test_sync_pairs_the_nearest_message_and_refuses_stale_or_unsynced(tmp_path):
    cfg = _cfg(tmp_path)
    sync = rc.ObservationSynchronizer(cfg)
    sync.put("head", 10.0, "img")
    sync.put("arm", 9.90, np.float32([1, 1]))
    sync.put("arm", 10.02, np.float32([2, 2]))
    sync.put("grip", 10.30, np.float32([0]))
    obs, why = sync.latest(10.1)
    assert obs is None and "grip" in why
    sync.put("grip", 9.97, np.float32([7]))
    obs, _ = sync.latest(10.1)
    assert obs.values["arm"].tolist() == [2, 2] and obs.values["grip"].tolist() == [7]
    obs, why = sync.latest(10.6)
    assert obs is None and "old" in why


def test_runner_skips_actions_that_went_stale_in_flight(tmp_path):
    cfg = _cfg(tmp_path)
    gate, clock, published = threading.Event(), Clock(), []
    backend = FakeBackend(gate)
    runner, sync = _runner(cfg, backend, clock, published)
    gate.set()  # the first chunk comes back at once: step 1 runs its action 0
    _observe(sync, clock)
    runner.tick()
    assert published[-1]["grip"].tolist() == [100]
    for step in range(2, 6):  # steps 2..4 run actions 1..3; step 5 (= 1 + replan) asks again
        _observe(sync, clock)
        runner.tick()
        assert published[-1]["grip"].tolist() == [100 + step - 1]
    _wait_for(lambda: len(backend.requests) == 2)  # the request runs on the client's request thread
    assert [r[0] for r in backend.requests] == [1, 5]
    _observe(sync, clock)  # step 6: still the old chunk, the new one is in flight
    runner.tick()
    assert published[-1]["grip"].tolist() == [105]
    gate.set()
    time.sleep(0.05)
    _observe(sync, clock)  # step 7: the chunk asked at step 5 arrived: its action 2
    runner.tick()
    assert published[-1]["grip"].tolist() == [502]
    assert runner.stats.skipped == 2


def test_serial_runs_the_whole_chunk_then_holds_for_the_next(tmp_path):
    clock, published = Clock(), []
    backend = FakeBackend()
    runner, sync = _runner(_cfg(tmp_path, inference_mode="serial", replan_steps=None), backend, clock, published)
    runner._latency.append(0.2)  # would make parallel ask earlier; serial has no latency to hide
    for _ in range(8):
        _observe(sync, clock)
        runner.tick()
    assert [r[0] for r in backend.requests] == [1, 7]  # after all 6 actions of the first chunk
    assert [p["grip"][0] for p in published] == [100, 101, 102, 103, 104, 105, 700, 701]
    assert runner.stats.skipped == 0 and runner.stats.replan == 6
    with pytest.raises(ValueError, match="serial or parallel"):
        _cfg(tmp_path, inference_mode="sync")


def test_runner_sends_the_previous_head_again_with_what_it_executed(tmp_path):
    cfg = _cfg(tmp_path)
    clock, published = Clock(), []
    backend = FakeBackend()
    runner, sync = _runner(cfg, backend, clock, published)
    for _ in range(6):
        _observe(sync, clock)
        runner.tick()
    _wait_for(lambda: len(backend.requests) == 2)
    first, second = backend.requests[0][1], backend.requests[1][1]
    assert [f["step"] for f in first] == [1] and first[0]["executed"] is None
    assert [f["step"] for f in second] == [1, 2, 3, 4, 5]
    assert second[0]["executed"][-1] == 100 and second[3]["executed"][-1] == 103 and second[4]["executed"] is None
    assert backend.requests[0][2] == {"head"}


def test_limits_halt_and_dry_run_publishes_nothing(tmp_path):
    clock, published = Clock(), []
    runner, sync = _runner(_cfg(tmp_path, limits={"arm": 0.005}), FakeBackend(), clock, published)
    _observe(sync, clock)
    with pytest.raises(rc.ClientHaltError, match="arm is 0.0100 from the measured state"):
        runner.tick()
    assert not published
    runner, sync = _runner(_cfg(tmp_path, dry_run=True, limits={"arm": 0.05}), FakeBackend(), clock, published)
    for _ in range(3):
        _observe(sync, clock)
        runner.tick()
    assert not published and runner.stats.steps == 3


def test_units_convert_state_to_the_data_and_actions_back(tmp_path):
    clock, published = Clock(), []
    backend = FakeBackend()
    runner, sync = _runner(_cfg(tmp_path, units={"grip": [0.0, 0.08]}), backend, clock, published)
    _observe(sync, clock, grip=0.04)
    runner.tick()
    assert backend.requests[0][1][-1]["state"][2] == pytest.approx(0.5)
    assert published[-1]["grip"].tolist() == pytest.approx([0.08 * 100])


def test_units_clip_the_state_to_the_data_range(tmp_path):
    clock, backend = Clock(), FakeBackend()
    runner, sync = _runner(_cfg(tmp_path, units={"grip": [0.0, 0.08]}), backend, clock, [])
    _observe(sync, clock, grip=0.0815)  # a gripper a little past its data range
    runner.tick()
    assert backend.requests[0][1][-1]["state"][2] == 1.0


def test_a_constant_field_needs_no_topic(tmp_path):
    state = {**BASE["state"], "pad": {"type": "constant", "value": [0, 1]}}
    cfg = _cfg(tmp_path, state=state)
    assert "pad" not in {k for entries in rc.sources(cfg).values() for k, _, _ in entries}
    sync, clock = rc.ObservationSynchronizer(cfg), Clock()
    _observe(sync, clock)
    obs, _ = sync.latest(clock.t)
    assert obs.values["pad"].tolist() == [0, 1]
    with pytest.raises(ValueError, match="constant field needs `value`"):
        _cfg(tmp_path, state={**BASE["state"], "pad": {"type": "constant"}})


def test_snap_latches_closed_and_releases_with_hysteresis():
    snap = rc.GripperSnapFilter(threshold=-0.7, to=-0.9099, release=0.1)  # G2: 0 open .. -0.91 closed
    out = [float(snap(np.float32([v]))[0]) for v in (-0.5, -0.72, -0.75, -0.69, -0.66, -0.71, -0.4, -0.75)]
    # -0.69 / -0.66: above the threshold, so they pass, but opened less than release from -0.75: still latched, and
    # -0.71 snaps at once; -0.4 opened by more than release: released; -0.75 snaps again (it opened by >= release)
    assert out == pytest.approx([-0.5, -0.9099, -0.9099, -0.69, -0.66, -0.9099, -0.4, -0.9099])
    opening = rc.GripperSnapFilter(threshold=0.02, to=0.0, release=0.01)  # a gripper that closes towards 0
    assert [float(opening(np.float32([v]))[0]) for v in (0.05, 0.01, 0.015, 0.03)] == pytest.approx([0.05, 0, 0, 0.03])


def _grasp(**over):
    spec = {"closed": 1.0, "opened": 0.0, "close_above": 0.35, "open_below": 0.5, "open_floor": 0.25, "confirm": 3,
            "hand": "hand", "still_mm_s": 10.0, "lockout_s": 0.4, "rate_hz": 10.0, **over}  # fmt: skip
    return rc.GraspStateMachine(**spec)


def _feed(g, plan, speed=0.0):
    """One step: this command and the next planned ones (``plan`` as a list, the first being this step's)."""
    return float(g(list(plan) + [plan[-1]] * 5, speed)[0])


def test_grasp_closes_on_a_confirmed_crossing_and_holds_through_dips():
    g = _grasp()
    assert _feed(g, [0.2, 0.3, 0.4]) == pytest.approx(0.2)  # open: the model's command
    assert _feed(g, [0.5, 0.2, 0.2]) == pytest.approx(0.5)  # a one-step spike the plan does not confirm
    assert _feed(g, [0.4, 0.5, 0.55]) == 1.0 and g.is_closed  # crossed, confirmed: the closed limit
    assert g.hold == pytest.approx(0.55)  # the most the plan reached
    assert _feed(g, [0.2, 0.5, 0.55]) == 1.0  # a dip the plan does not confirm: still closed


def test_grasp_opens_relative_to_its_hold_and_only_with_the_hand_still():
    cup, cloth = _grasp(), _grasp()
    _feed(cup, [0.55] * 3)
    _feed(cloth, [0.85] * 3)
    assert _feed(cup, [0.40] * 3) == 1.0  # 0.40 is above half a cup's hold (0.275): carrying
    assert _feed(cloth, [0.40] * 3) == 0.0 and not cloth.is_closed  # below half the cloth's (0.425): released
    assert _feed(cup, [0.1] * 3, speed=40.0) == 1.0  # the hand moves: no release in transit
    assert _feed(cup, [0.1] * 3, speed=3.0) == 0.0  # still, as the demonstrations release


def test_grasp_locks_out_a_regrasp_and_follows_the_model_while_open():
    g = _grasp(lockout_s=0.4)  # 4 steps at 10 Hz
    _feed(g, [0.8] * 3)
    assert _feed(g, [0.1] * 3) == 0.0
    assert [_feed(g, [0.8] * 3) for _ in range(4)] == [0.0] * 4  # wants to close again at once: held open
    assert _feed(g, [0.8] * 3) == 1.0  # after the lockout


def test_grasp_opens_once_chunks_keep_planning_it():
    g = _grasp(open_on_plan=3)
    _feed(g, [0.85] * 3)
    plan = [0.85] * 9 + [0.0] * 6  # each chunk: closed now, open in 9 steps
    for _ in range(2):
        assert float(g([0.85] * 6, 3.0, plan)[0]) == 1.0
    assert float(g([0.85] * 6, 40.0, plan)[0]) == 1.0  # the third, but the hand moves
    assert float(g([0.85] * 6, 3.0, plan)[0]) == 0.0  # the fourth in a row, still: released
    off = _grasp()  # open_on_plan off (the default): the model's own command decides
    _feed(off, [0.85] * 3)
    assert [float(off([0.85] * 6, 3.0, plan)[0]) for _ in range(6)] == [1.0] * 6


def test_grasp_config_is_checked(tmp_path):
    state = {**BASE["state"], "hand": {"topic": "/hand", "type": "pose"}}
    ok = {"closed": 1.0, "opened": 0.0, "close_above": 0.35, "open_below": 0.5}
    assert _cfg(tmp_path, state=state, grasp={"grip": {**ok, "hand": "hand", "still_mm_s": 10}})["grasp"]
    for bad, match in (
        ({**ok, "close_above": 1.2}, "in \\(0, 1\\)"),
        ({**ok, "open_floor": 0.4}, "open_floor"),
        ({**ok, "hand": "hand"}, "go together"),
        ({**ok, "hand": "arm", "still_mm_s": 10}, "pose state field"),
        ({**ok, "open_on_plan": 3}, "needs hand"),
        ({"closed": 1.0}, "needs closed"),
    ):
        with pytest.raises(ValueError, match=match):
            _cfg(tmp_path, state=state, grasp={"grip": bad})
    with pytest.raises(ValueError, match="not also in snap"):
        _cfg(tmp_path, grasp={"grip": ok}, snap={"grip": {"threshold": 0.6, "to": 1.0, "release": 0.1}})


class GripBackend(FakeBackend):
    """The gripper's plan per request step: closedness 0 until step 4, then 0.8 (a grasp), from step 12 on 0."""

    def request(self, step, images, history):
        _, acts = super().request(step, images, history)
        out = []
        for i, (raw, fields) in enumerate(acts):
            g = 0.0 if step + i < 4 or step + i >= 12 else 0.8
            out.append((np.r_[raw[:2], g].astype(np.float32), {**fields, "grip": np.float32([g])}))
        return step, out


def test_runner_grasps_what_it_publishes_and_records_it(tmp_path):
    import json

    cfg = _cfg(tmp_path, inference_mode="serial", replan_steps=3, record=str(tmp_path / "rec.jsonl"),
               grasp={"grip": {"closed": 1.0, "opened": 0.0, "close_above": 0.35, "open_below": 0.5,
                               "lockout_s": 0.0}})  # fmt: skip
    clock, published = Clock(), []
    runner, sync = _runner(cfg, GripBackend(), clock, published)
    for _ in range(16):
        _observe(sync, clock)
        runner.tick()
    runner.close()
    grip = [round(float(p["grip"][0]), 2) for p in published]
    assert grip[:2] == [0.0, 0.0] and set(grip[3:11]) == {1.0} and grip[-1] == 0.0  # closed fully, then released
    rows = [json.loads(line) for line in (tmp_path / "rec.jsonl").read_text().splitlines()]
    assert {r["grasp"]["grip"] for r in rows if "grasp" in r} == {"open", "closed"}


def test_the_gripper_logic_is_checked_against_the_datas_grasps(tmp_path):
    grasps = {"grip": {"lift the cup": {"episodes": 3, "grasps": 3, "hold": {"min": 0.52, "median": 0.55, "max": 0.6}},
                       "wipe the table": {"episodes": 2, "grasps": 2, "hold": {"min": 0.83, "median": 0.85,
                                                                               "max": 0.86}}}}  # fmt: skip
    info = {"embodiment": {"invert": ["grip"]}, "data": {"gripper_grasps": grasps}}
    cfg = _cfg(tmp_path, instruction="lift the cup")
    assert any("neither grasp nor snap is set" in w for w in rc.check_against_info(cfg, info))
    units = {"grip": [0.0, -0.9]}
    snap = _cfg(tmp_path, units=units, snap={"grip": {"threshold": -0.6, "to": -0.9099, "release": 0.1}})
    warned = [w for w in rc.check_against_info(snap, info) if "never snaps" in w]
    assert len(warned) == 1 and "'lift the cup'" in warned[0]  # 0.52 of the way is -0.47, short of -0.6
    grasp = _cfg(tmp_path, units=units, grasp={"grip": {"closed": -0.9099, "opened": 0.0, "close_above": 0.6,
                                                         "open_below": 0.5}})  # fmt: skip
    assert any("never closes" in w and "'lift the cup'" in w for w in rc.check_against_info(grasp, info))
    fine = _cfg(tmp_path, units=units, grasp={"grip": {"closed": -0.9099, "opened": 0.0, "close_above": 0.35,
                                                        "open_below": 0.5}})  # fmt: skip
    assert not [w for w in rc.check_against_info(fine, info) if "grasp" in w]


def test_runner_snaps_what_it_publishes(tmp_path):
    clock, published = Clock(), []
    runner, sync = _runner(
        _cfg(tmp_path, snap={"grip": {"threshold": 50, "to": 1000, "release": 1}}), FakeBackend(), clock, published
    )
    _observe(sync, clock)
    runner.tick()
    assert published[-1]["grip"].tolist() == [1000]
    with pytest.raises(ValueError, match="snap.grip needs"):
        _cfg(tmp_path, snap={"grip": {"threshold": 1, "to": 2}})
    with pytest.raises(rc.ClientHaltError, match="1-D gripper"):
        _runner(_cfg(tmp_path, snap={"arm": {"threshold": 1, "to": 2, "release": 1}}), FakeBackend(), clock, [])


def test_a_task_switch_drops_the_chunk_and_asks_at_once(tmp_path):
    clock, published = Clock(), []
    backend = FakeBackend()
    backend.tasks = []
    backend.set_task = backend.tasks.append
    runner, sync = _runner(_cfg(tmp_path), backend, clock, published)
    for _ in range(2):
        _observe(sync, clock)
        runner.tick()
    rc.interact(runner, ["lift", "place"], lines=["1", "9", ""])  # "9": no such task, ignored
    _observe(sync, clock)
    runner.tick()  # step 3: no request in flight, so the switch applies now
    assert backend.tasks == ["place"] and [r[0] for r in backend.requests] == [1, 3]
    assert published[-1]["grip"].tolist() == [300]  # the new chunk's action 0, not the old one's 2


def test_start_pose_runs_before_every_task_and_nothing_moves_without_one(tmp_path):
    start = {
        "min_duration_s": 0.2,
        "timeout_s": 5,
        "fields": {"arm": {"target": [0.1, -0.1], "tolerance": 0.01, "max_velocity": 1.0, "max_acceleration": 5.0}},
    }
    clock, published = Clock(), []
    backend = FakeBackend()
    backend.ready = False  # a policy backend started without an instruction

    def set_task(_text):
        backend.ready = True

    backend.set_task = set_task
    runner, sync = _runner(_cfg(tmp_path, instruction="", tasks=["lift"], start_pose=start), backend, clock, published)
    arm = (0.0, 0.0)

    def run(ticks):
        nonlocal arm
        for _ in range(ticks):
            _observe(sync, clock, arm=arm)
            runner.tick()
            if published:
                arm = tuple(published[-1]["arm"])  # the robot follows its command

    run(3)
    assert not published and not backend.requests
    for _ in range(2):  # picking the task again restarts it from the start pose
        rc.interact(runner, ["lift"], lines=["0"])
        n, asked = len(published), len(backend.requests)
        # Until the policy is asked again: the way back is as long as the policy moved the arm, and how far that was
        # depends on when its replies came in (a fixed 12 ticks failed about one run in ten on a loaded machine).
        for _ in range(300):
            run(1)
            if len(backend.requests) > asked:
                break
            time.sleep(0.001)
        prep = [p for p in published[n:] if set(p) == {"arm"}]  # the start pose commands only its fields
        assert len(prep) >= 3 and prep[-1]["arm"].tolist() == pytest.approx([0.1, -0.1], abs=0.01)
        assert len(backend.requests) > asked
        assert backend.requests[asked][1][-1]["state"][:2] == pytest.approx([0.1, -0.1], abs=0.01)
    with pytest.raises(ValueError, match="start_pose.fields"):
        _cfg(tmp_path, start_pose={"fields": {"head": {"target": [0]}}})
    with pytest.raises(rc.ClientHaltError, match="start_pose"):
        _runner(_cfg(tmp_path, start_pose={"fields": {"arm": {"target": [0.1, 0.1]}}}), FakeBackend(), clock, [])
    with pytest.raises(ValueError, match="names_topic"):
        _cfg(tmp_path, action={**BASE["action"], "grip": {"topic": "/g", "type": "float", "names_topic": "/n"}})


def test_the_g2_config_loads():
    cfg = rc.load_config(str(ROS_DIR / "configs" / "g2.yaml"))
    assert (
        cfg["backend"] == "policy" and cfg["dry_run"] is True and set(cfg["start_pose"]["fields"]) <= set(cfg["action"])
    )
    assert set(cfg["action"]) | set(cfg["unactuated"]) == {
        "l_hand_pose_root",
        "r_hand_pose_root",
        "l_aperture",
        "r_aperture",
        "torso_pose_root",
        "base_velocity_body",
    }
    rc.RosClientRunner._start_pose(cfg, NS(state_dims={}))  # the preset builds from it


def test_hold_publishes_the_measured_state_and_a_zero_twist(tmp_path):
    actions = {**BASE["action"], "base": {"topic": "/cmd_vel", "type": "twist"}}
    cfg = _cfg(tmp_path, action=actions, units={"grip": [0.0, 0.08]}, limits={"arm": 1e-6})
    clock, published = Clock(), []
    runner, sync = _runner(cfg, rc.build_backend(cfg, hold=True), clock, published)
    for _ in range(3):
        _observe(sync, clock, arm=(0.3, -0.2), grip=0.04)
        runner.tick()
    assert len(published) == 3
    assert published[-1]["arm"].tolist() == pytest.approx([0.3, -0.2])
    assert published[-1]["grip"].tolist() == pytest.approx([0.04]) and published[-1]["base"].tolist() == [0, 0, 0]
    with pytest.raises(rc.ClientHaltError, match="same-named state"):
        rc.build_backend(_cfg(tmp_path, action={**actions, "extra": {"topic": "/e", "type": "float"}}), hold=True)


def test_a_twist_gets_zero_whenever_no_action_goes_out(tmp_path):
    actions = {**BASE["action"], "base": {"topic": "/cmd_vel", "type": "twist"}}
    cfg = _cfg(tmp_path, action=actions)
    clock, published = Clock(), []
    runner, sync = _runner(cfg, rc.build_backend(cfg, hold=True), clock, published)
    _observe(sync, clock)
    runner.tick()
    assert set(published[-1]) == {"arm", "grip", "base"}
    runner.estop = True
    _observe(sync, clock)
    runner.tick()
    assert set(published[-1]) == {"base"} and published[-1]["base"].tolist() == [0, 0, 0]
    runner.estop = False
    clock.t += 1  # no observation: stale
    runner.tick()
    assert set(published[-1]) == {"base"} and runner.stats.stale == 1
    n = len(published)
    runner.close()
    assert set(published[n]) == {"base"}
    runner, sync = _runner(
        _cfg(tmp_path, action=actions, dry_run=True), rc.build_backend(cfg, hold=True), clock, published := []
    )
    clock.t += 1
    runner.tick()
    runner.close()
    assert not published


def test_a_request_without_reply_halts(tmp_path):
    gate, clock = threading.Event(), Clock()
    runner, sync = _runner(_cfg(tmp_path, request_timeout_s=0.2), FakeBackend(gate), clock, [])
    _observe(sync, clock)
    t0 = time.monotonic()
    with pytest.raises(rc.ClientHaltError, match="no reply 0.2 s after the request"):
        runner.tick()
    assert time.monotonic() - t0 < 1
    gate.set()
    runner.close()


def test_a_chunk_from_before_a_stall_is_dropped(tmp_path):
    clock, published = Clock(), []
    backend = FakeBackend()
    runner, sync = _runner(_cfg(tmp_path), backend, clock, published)
    _observe(sync, clock)
    runner.tick()  # step 1: the chunk asked at step 1, action 0
    assert runner.max_age == pytest.approx(2 * 6 / 15)
    clock.t += 5  # the cameras stall for 5 s
    _observe(sync, clock)
    runner.tick()  # step 2 would run action 1 of a chunk planned 5 s ago
    assert [r[0] for r in backend.requests] == [1, 2] and published[-1]["grip"].tolist() == [200]


def test_replan_comes_earlier_when_the_latency_needs_it(tmp_path):
    clock, published = Clock(), []
    backend = FakeBackend()
    runner, sync = _runner(_cfg(tmp_path), backend, clock, published)
    runner._latency.append(0.2)  # 3 steps at 15 Hz, + 1: of a 6-step chunk, ask after 2, not 4
    for _ in range(3):
        _observe(sync, clock)
        runner.tick()
    _wait_for(lambda: len(backend.requests) == 2)
    assert [r[0] for r in backend.requests] == [1, 3] and runner.stats.replan == 2


LEADS = {"data": {"action_lead_s": {"arm": 0.0, "grip": 0.0}}}  # actions that are the next state


def _delayed_run(tmp_path, ticks=40, **over):
    """A controller like a real one: a step late, then a first-order lag of one step (2 steps behind in all). Each
    chunk the fake backend returns moves on at 0.01 a step from the measured state. Returns the published arm
    targets (dim 0) and the runner."""
    clock, published = Clock(), []
    backend = FakeBackend()
    backend.info = LEADS
    runner, sync = _runner(_cfg(tmp_path, **over), backend, clock, published)
    arm = np.zeros(2)
    for s in range(1, ticks + 1):
        k = s - 3  # the published index of step s - 2: one step to reach it, one step late
        arm += ((published[k]["arm"] if k >= 0 else 0.0) - arm) / 2
        _observe(sync, clock, arm=tuple(arm))
        runner.tick()
        _wait_for(lambda: runner.pending is None or runner.pending[1].done())
    return np.array([p["arm"][0] for p in published], np.float64), runner


def test_without_a_lead_the_command_steps_back_and_the_arm_runs_slow(tmp_path):
    arm, _ = _delayed_run(tmp_path)
    steps = np.diff(arm)
    assert steps.min() < -0.004  # back at a boundary
    assert steps[20:].mean() < 0.7 * 0.01  # every boundary loses the delay: well below the model's 0.01 a step


def test_a_lead_of_the_tracking_delay_keeps_the_command_going(tmp_path):
    arm, runner = _delayed_run(tmp_path, tracking_delay_s={"arm": 2 / 15})
    steps = np.diff(arm)
    assert runner._lead == {"arm": pytest.approx(2.0)}
    assert runner.stats.replan <= 6 - 2 - 2  # of 6: at least 1 for the latency, 1 to spare, 2 for the lead
    assert steps.min() > -1e-6  # never back, the build-up included
    np.testing.assert_allclose(steps[25:], 0.01, atol=5e-4)  # then the model's own speed, boundaries and all
    assert steps[25:].mean() == pytest.approx(0.01, abs=1e-4)
    assert runner._lead_on == 1.0


def test_a_lead_needs_what_the_model_leads_by_already(tmp_path):
    clock = Clock()
    with pytest.raises(rc.ClientHaltError, match="neither the server"):
        _runner(_cfg(tmp_path, tracking_delay_s={"arm": 0.2}), FakeBackend(), clock, [])
    runner, _ = _runner(_cfg(tmp_path, tracking_delay_s={"arm": 0.2}, action_lead_s={"arm": 0.1}), FakeBackend(),
                        clock, [])  # fmt: skip
    assert runner._lead == {"arm": pytest.approx(1.5)}  # (0.2 - 0.1) s at 15 Hz
    backend = FakeBackend()
    backend.info = {"data": {"action_lead_s": {"arm": 0.2}}}  # a command-trained model on a robot like the data's
    assert _runner(_cfg(tmp_path, tracking_delay_s={"arm": 0.2}), backend, clock, [])[0]._lead == {"arm": 0.0}
    backend.info = LEADS
    with pytest.raises(rc.ClientHaltError, match="no room in a chunk of 6"):
        _runner(_cfg(tmp_path, tracking_delay_s={"arm": 0.4}), backend, clock, [])  # 6 steps
    with pytest.raises(ValueError, match="seconds in"):
        _cfg(tmp_path, tracking_delay_s={"arm": -0.1})
    with pytest.raises(ValueError, match="not in action"):
        _cfg(tmp_path, tracking_delay_s={"base": 0.1})
    assert "tracking_delay_s is unset" in rc.check_against_info(_cfg(tmp_path), LEADS)[0]


def test_the_log_says_whether_the_lead_is_on(tmp_path, caplog):
    backend = FakeBackend()
    backend.info = LEADS
    with caplog.at_level("INFO", logger="apexio.ros"):
        off, _ = _runner(_cfg(tmp_path), backend, Clock(), [])
        on, _ = _runner(_cfg(tmp_path, tracking_delay_s={"arm": 2 / 15}), backend, Clock(), [])
        for runner in (off, on):
            runner.stats.last_log = -1e9  # due now
            runner._log_stats("")
    messages = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert ("WARNING", "lead off: tracking_delay_s is unset, the controller's tracking delay is not compensated") in (
        messages
    )
    assert ("INFO", "lead on: {'arm': 2.0} steps") in messages
    lines = [m for _, m in messages if m.startswith("step 0:")]
    assert lines[0].endswith(", lead off") and lines[1].endswith(", lead 0% of 2.0 steps")


def test_the_lead_falls_back_without_stepping_back(tmp_path):
    backend = FakeBackend()
    backend.info = LEADS
    runner, _ = _runner(_cfg(tmp_path, tracking_delay_s={"arm": 2 / 15}), backend, Clock(), [])
    runner.chunk, runner.step, runner._lead_on = backend.request(1, {}, [{"state": np.zeros(3)}]), 2, 1.0
    before = runner._current()[1]["arm"][0]  # action 1 + 2 of the lead
    assert before == pytest.approx(0.04)
    runner._lead_published(False)  # a step with nothing published, no observation: the step count stays
    assert runner._lead_on == 0.5 and runner._current()[1]["arm"][0] < before
    runner.step += 1  # the next step: one further, one step of lead less
    assert runner._current()[1]["arm"][0] == pytest.approx(before)
    runner._lead_published(True)
    assert runner._lead_on == 0.75


def test_limits_allow_the_lead(tmp_path):
    backend = FakeBackend()
    backend.info = LEADS
    runner, _ = _runner(_cfg(tmp_path, tracking_delay_s={"arm": 2 / 15}, limits={"arm": 0.02}), backend, Clock(), [])
    state, fields = {"arm": np.zeros(2, np.float32)}, {"arm": np.float32([0.04, 0.04]), "grip": np.float32([0])}
    runner._lead_on = 1.0
    runner._check(fields, state)  # 0.04 within 0.02 x (1 + 2)
    runner._lead_on = 0.0
    with pytest.raises(rc.ClientHaltError, match="over its limit 0.02"):
        runner._check(fields, state)


def test_upsampler_reaches_each_target_over_one_step_then_repeats_it():
    out = []
    up = rc.Upsampler(out.append, rate_hz=10, publish_hz=200)  # one step 0.1 s, a command every 5 ms
    up.set({"arm": [0.0, 0.0], "base": [0.2, 0, 0]})
    time.sleep(0.05)
    assert out[0]["arm"].tolist() == [0, 0]  # the first target as is
    up.set({"arm": [1.0, 2.0]})
    time.sleep(0.2)
    up.set({"base": [0.0, 0, 0]})  # a partial target keeps the other fields
    time.sleep(0.15)
    up.close()
    n = len(out)
    time.sleep(0.03)
    assert len(out) == n and 55 < n < 95  # ~0.4 s at 200 Hz, and nothing after close
    arm = np.array([o["arm"] for o in out])
    assert np.all(np.diff(arm[:, 0]) >= 0) and np.allclose(arm[:, 1], 2 * arm[:, 0])
    ramp = arm[(arm[:, 0] > 0) & (arm[:, 0] < 1), 0]
    assert 10 <= len(ramp) <= 25  # ~20 commands between the two targets
    assert out[-1]["arm"].tolist() == [1, 2] and out[-1]["base"].tolist() == [0, 0, 0]


def test_runner_streams_at_publish_hz_and_zeroes_the_base_on_exit(tmp_path):
    actions = {**BASE["action"], "base": {"topic": "/cmd_vel", "type": "twist"}}
    cfg = _cfg(tmp_path, action=actions, publish_hz=150)
    clock, published = Clock(), []
    runner, sync = _runner(cfg, rc.build_backend(cfg, hold=True), clock, published)
    for _ in range(3):
        _observe(sync, clock, arm=(0.3, -0.2))
        runner.tick()
        time.sleep(1 / 15)
    assert len(published) > 3 * 5 and published[-1]["arm"].tolist() == pytest.approx([0.3, -0.2])
    runner.close()
    assert set(published[-1]) == {"base"}
    with pytest.raises(ValueError, match="below rate_hz"):
        _cfg(tmp_path, publish_hz=5)


def test_check_reports_rates_stamps_and_whether_it_syncs(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    sync, clock = rc.ObservationSynchronizer(cfg), Clock()
    for _ in range(5):
        _observe(sync, clock)
    sync.stamped.update(head=True, arm=True)
    with caplog.at_level("INFO", logger="apexio.ros"):
        assert rc.probe(cfg, sync, lambda: clock.t, lambda: True, seconds=0.05, every=0.01) == 0
    report = caplog.records[-1].getMessage()
    assert "15.0 Hz  header" in report and "8x8 RGB" in report and "arrival" in report
    assert "an observation syncs" in report
    assert rc.probe(cfg, sync, lambda: clock.t + 5, lambda: True, seconds=0.05, every=0.01) == 1


def test_config_that_does_not_fit_the_server_halts(tmp_path):
    backend = FakeBackend()
    backend.action_dims = {"arm": 2, "grip": 1, "base": 3}
    with pytest.raises(rc.ClientHaltError, match="no publisher: \\['base'\\]"):
        _runner(_cfg(tmp_path), backend, Clock(), [])
    backend.action_dims = {"arm": 3, "grip": 1}
    with pytest.raises(rc.ClientHaltError, match="carries 2 values"):
        _runner(_cfg(tmp_path), backend, Clock(), [])


# ----------------------------------------------------------------------------------------- the policy server's /info

INFO = {
    "embodiment": {"grippers": ["grip"]},
    "data": {
        "instructions": [{"text": "lift the cup", "episodes": 30}, {"text": "wipe the table", "episodes": 12}],
        "target_fps": 15.0,
        "state_range": {"arm": {"min": [-1.0, -1.0], "max": [1.0, 1.0]}, "grip": {"min": [0.0], "max": [1.0]}},
        "start_state": {"arm": {"min": [-0.1, -0.1], "max": [0.1, 0.1]}, "grip": {"min": [0.0], "max": [0.2]}},
        "action_step_q999": {"arm": [0.02, 0.04], "grip": [0.3]},
        "video_size": {"head": [480, 640]},
    },
}


def test_the_config_is_checked_against_the_training_data(tmp_path):
    cfg = _cfg(tmp_path, instruction="lift a cup", tasks=["wipe the table"], limits={"arm": 0.01})
    warnings = rc.check_against_info(cfg, INFO)
    assert len(warnings) == 3
    assert "'lift a cup' is not one of the 2 training instructions" in warnings[0] and "'lift the cup'" in warnings[0]
    assert "limits.arm 0.01 is below" in warnings[1]
    assert "the server does not say what the model's actions are" in warnings[2]  # a deploy_info before action_lead_s
    led = _cfg(tmp_path, instruction="lift the cup", limits={"arm": 0.2}, tracking_delay_s={"arm": 0.1})
    assert rc.check_against_info(led, INFO) == [
        "limits.arm 0.2 is over 3 x the data's per-step motion (q99.9 0.04): no jump trips it"
    ]
    assert rc.check_against_info(cfg, None) == [] and rc.check_against_info(cfg, {"data": None}) == []
    assert rc.suggested_limits(_cfg(tmp_path), INFO) == {"arm": 0.06, "grip": 0.45}
    assert rc.suggested_limits(_cfg(tmp_path, units={"grip": [0.0, -0.9]}), INFO) == {"arm": 0.06}


def test_the_first_observation_is_checked_against_the_training_data():
    head = np.zeros((480, 640, 3), np.uint8)
    ok = {"arm": np.float32([0.05, 0.0]), "grip": np.float32([0.1])}
    assert rc.check_observation_against_info(INFO, ok, {"head": head}) == []
    far = rc.check_observation_against_info(INFO, {"arm": np.float32([0.0, 57.3])}, {})  # degrees, not radians
    assert len(far) == 1 and "state.arm dims [1]" in far[0] and "units, order or frame" in far[0]
    start = rc.check_observation_against_info(INFO, {"arm": np.float32([0.6, 0.0])}, {})
    assert "outside the demonstrations' start poses" in start[0]
    assert rc.check_observation_against_info(INFO, {"grip": np.float32([-0.9])}, {}, skip={"grip"}) == []
    wide = rc.check_observation_against_info(INFO, {}, {"head": np.zeros((720, 1280, 3), np.uint8)})
    assert "camera head streams 1280x720, the data was recorded at 640x480" in wide[0]


def test_record_frames_keeps_the_images_each_chunk_was_planned_on(tmp_path):
    import json

    cfg = _cfg(tmp_path, record=str(tmp_path / "rec.jsonl"), record_frames=str(tmp_path / "frames"))
    clock, published = Clock(), []
    runner, sync = _runner(cfg, FakeBackend(), clock, published)
    for _ in range(6):
        _observe(sync, clock)
        runner.tick()
        _wait_for(lambda: runner.pending is None or runner.pending[1].done())
    runner.close()
    rows = [json.loads(line) for line in (tmp_path / "rec.jsonl").read_text().splitlines()]
    chunks = [r for r in rows if "actions" in r]
    assert chunks and all("requested" in c for c in chunks)
    assert all((tmp_path / "frames" / f"{c['requested']:06d}_head.jpg").exists() for c in chunks)


def test_the_record_carries_the_backends_request_timing(tmp_path):
    import json

    timing = {"fit_ms": 2.0, "send_ms": 40.0, "server": {"server_ms": 30.0, "stages_ms": {"policy": 25.0}}}

    def chunks_recorded(name: str, stages: dict | None) -> list:
        backend = FakeBackend()
        if stages:
            backend.timing = stages
        clock = Clock()
        runner, sync = _runner(_cfg(tmp_path, record=str(tmp_path / f"{name}.jsonl")), backend, clock, [])
        for _ in range(3):
            _observe(sync, clock)
            runner.tick()
            _wait_for(lambda: runner.pending is None or runner.pending[1].done())
        runner.close()
        rows = [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
        return [r for r in rows if "actions" in r]

    with_timing, without = chunks_recorded("with", timing), chunks_recorded("without", None)
    assert with_timing and all(c["timing"] == timing for c in with_timing)
    assert without and all("timing" not in c for c in without)  # absent, not empty


def test_the_runner_warns_at_start_and_on_the_first_observation(tmp_path, caplog):
    backend = FakeBackend()
    backend.info = INFO
    clock = Clock()
    with caplog.at_level("WARNING", logger="apexio.ros"):
        runner, sync = _runner(_cfg(tmp_path), backend, clock, [])
        assert any("'lift' is not one of the 2 training instructions" in r.message for r in caplog.records)
        _observe(sync, clock, arm=(0.0, 57.3))
        runner.tick()
    assert any(r.message.startswith("step 1: state.arm dims [1]") for r in caplog.records)
    assert rc.server_info({"policy_info": ""}) is None  # control backend without policy_info: nothing asked


# ---------------------------------------------------------------------------------------------------------- backends


def test_policy_backend_against_a_policy_protocol_server():
    import websockets.sync.server

    from apexio.wire.array_codec import packb, unpackb
    from apexio.wire.policy import handshake_payload

    seen = []

    def handler(conn):
        for raw in conn:
            msg = unpackb(raw)
            seen.append(msg)
            if msg["type"] == "ping":
                conn.send(
                    packb(
                        {
                            "type": "pong",
                            **handshake_payload(
                                capabilities=[],
                                action_dim=3,
                                state_dim=3,
                                state_fields=[("arm", 2), ("grip", 1)],
                                action_fields=[("arm", 2), ("grip", 1)],
                                cameras=["head_camera"],
                                image_size=(6, 8),
                            ),
                        }
                    )
                )
            elif msg["type"] == "reset":
                conn.send(packb({"type": "reset_ack"}))
            else:
                conn.send(
                    packb(
                        {
                            "type": "action",
                            "actions": [[0.1, 0.2, 0.9]] * msg["count"],
                            "timing": {"stages_ms": {"policy": 2.0}, "server_ms": 3.0},
                        }
                    )
                )

    port = _free_port()
    server = websockets.sync.server.serve(handler, "127.0.0.1", port, compression=None, max_size=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        b = rc.PolicyBackend(f"127.0.0.1:{port}", "lift", 4)
        assert b.state_fields == ("arm", "grip") and b.cameras == ("head",)
        frame = [{"step": 7, "state": np.float32([1, 2, 3]), "timestamp_ns": 1, "executed": None}]
        start, acts = b.request(7, {"head": np.zeros((60, 100, 3), np.uint8)}, frame)
        obs = seen[-1]
        timing = b.timing  # fit and send are this client's own; the server's rides in the reply
        assert timing is not None and timing["fit_ms"] >= 0 and timing["send_ms"] > 0
        assert timing["server"] == {"stages_ms": {"policy": 2.0}, "server_ms": 3.0}
        b.set_task("place")
        b.request(8, {"head": np.zeros((60, 100, 3), np.uint8)}, frame)
        b.close()
    finally:
        server.shutdown()
    assert start == 7 and len(acts) == 4 and acts[0][1]["grip"].tolist() == pytest.approx([0.9])
    assert (
        obs["images"]["head_camera"].shape == (6, 8, 3) and obs["instruction"] == "lift" and obs["state"] == [1, 2, 3]
    )
    assert [m["type"] for m in seen] == ["ping", "reset", "obs", "reset", "obs"] and seen[-1]["instruction"] == "place"


def test_control_backend_against_a_robot_protocol_v2_server():
    from apexio.wire.robot.protocol import OP_CLEAR_GOAL, OP_PREDICT, OP_SET_GOAL
    from apexio.wire.robot.schema import ServerMetadata
    from apexio.wire.robot.server import WebSocketServerTransport

    seen = []

    def handler(op, payload):
        seen.append((op, payload))
        if op == OP_SET_GOAL:
            return {"goal_set": True}
        if op == OP_CLEAR_GOAL:
            return {"goal_cleared": True}
        if op == OP_PREDICT:
            head = payload["history"][-1]["step"]
            act = {
                "raw_action": [0.5, 0.5, 1.0, 9.0, 9.0, 9.0],
                "fields": {"arm": [0.5, 0.5], "grip": [1.0], "base_pose": [9.0, 9.0, 9.0]},
            }
            return {"request_id": payload["request_id"], "chunk": {"actions": [act] * 3, "start_step": head}}
        return {}

    port = _free_port()
    md = ServerMetadata(
        cameras=("head",),
        state_schema=("arm", "grip"),
        action_dim=6,
        policy_action_horizon=3,
        action_schema=(
            {"name": "arm", "start": 0, "end": 2},
            {"name": "grip", "start": 2, "end": 3},
            {"name": "base_pose", "start": 3, "end": 6},
        ),
        expected_control_fps=15.0,
    )
    server = WebSocketServerTransport(host="127.0.0.1", port=port)
    threading.Thread(target=server.serve, args=(handler,), kwargs={"metadata": md}, daemon=True).start()
    b = rc.ControlBackend(f"127.0.0.1:{port}", "lift")
    history = [
        {"step": 4, "state": np.float32([0, 0, 0]), "timestamp_ns": 10, "executed": np.float32([1, 2, 3, 4, 5, 6])},
        {"step": 5, "state": np.float32([0, 0, 1]), "timestamp_ns": 20, "executed": None},
    ]
    start, acts = b.request(5, {"head": np.zeros((4, 4, 3), np.uint8)}, history)
    assert (
        b.timing is not None and b.timing["fit_ms"] == 0.0 and b.timing["send_ms"] > 0
    )  # report_recording splits by it
    b.set_task("lift")
    b.close()
    assert [op for op, _ in seen[2:]] == [OP_CLEAR_GOAL, OP_SET_GOAL] and seen[3][1]["goal"]["language"] == "lift"
    assert b.action_dims == {"arm": 2, "grip": 1, "base_pose": 3} and b.chunk == 3
    assert start == 5 and acts[0][1]["base_pose"].tolist() == [9, 9, 9]
    assert seen[0][0] == OP_SET_GOAL and seen[0][1]["goal"]["language"] == "lift"
    frames = seen[1][1]["history"]
    assert [f["step"] for f in frames] == [4, 5] and not frames[0]["images"] and "head" in frames[1]["images"]
    assert list(frames[0]["executed_action"]) == [1, 2, 3, 4, 5, 6] and frames[1].get("executed_action") is None
