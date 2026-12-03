"""Measured skill startup, multi-chunk motion limits, interruption and G2 geometry."""

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import G2_PROFILE, g2_codec, input_event

from apexio.cognition_sys2.decider import Decision
from apexio.cognition_sys2.supervisor import CognitionSys2Supervisor
from apexio.control.action_codec import ActionCodec
from apexio.control.lanes import ControlPosePreset, PrepareLane
from apexio.motion import Trajectory, rot6d_to_matrix, rotation_path, wrap_angle
from apexio.stream import Command, Item, ObsState, Report


def profile(target=(1.0, 0.0, 0.0), **options):
    return {
        "min_duration_s": 2,
        "timeout_s": 30,
        "fields": {"arm": {"target": list(target), "tolerance": 0.002, "max_velocity": 0.2, "max_acceleration": 0.3}},
        **options,
    }


@pytest.fixture
def prepared(env):
    env.service.preparation.start_poses["wipe"] = ControlPosePreset(profile(), env.service.preparation.codec)
    env.service.preparation.skills.add("wipe")
    return env


def state(env, step, arm=(0.0, 0.0, 0.0)):
    env.s.put("obs.state", step, ObsState(np.array(arm, dtype=float)))


def send(env, kind="set_goal", issuer="cognition_sys2", cid="start", **args):
    if kind == "set_goal":
        args = {"instruction": "wipe", "skill_id": "wipe", **args}
    cmd = Command(cid, issuer, kind, args, ttl_s=5)
    env.applier.handle(Item(0, env.s.head_step() or 0, time.time_ns(), cmd))
    return cmd


def test_unactuated_torso_neither_moves_nor_blocks_arrival():
    cfg = ControlConfig.from_profile(str(G2_PROFILE))
    assert cfg.layout.unactuated == ("torso_pose_root",)
    raw = cfg.skills["put_cup_right_of_sink"]["start_pose"]["fields"]
    assert "torso_pose_root" in raw  # kept in the profile as a record
    codec = g2_codec(15)
    preset = ControlPosePreset(cfg.start_poses["put_cup_right_of_sink"], codec)
    assert "torso_pose_root" not in {f.field.name for f in preset.fields}
    state = np.zeros(codec.state_dim)
    for f in preset.fields:
        state[f.field.state] = f.target
    state[codec.state_fields["torso_pose_root"].state] = 5.0  # far from every torso target
    assert preset.within(state)
    assert Trajectory(preset, state, 0, 15, 2 * codec.horizon).steps == math.ceil(2 * 15)


def test_already_at_initial_pose_skips_restoration(prepared):
    state(prepared, 10, (1, 0, 0))
    send(prepared)
    assert prepared.service.goal.text == "wipe"
    assert prepared.applier.pending is None and prepared.service.mux.source == "policy"
    assert prepared.s.latest("control.report").value.status == "ok"


def test_multi_chunk_trajectory_overlap_velocity_acceleration_and_measured_start(prepared):
    state(prepared, 10)
    send(prepared)
    assert prepared.s.latest("control.report").value.status == "preparing"
    assert prepared.service.goal.text is None
    lane = prepared.service.preparation
    first = lane.sample(10)
    assert first["chunk"]["actions"][0]["raw_action"] == [0, 0, 0]
    assert lane.job.trajectory.start_step == 10 + lane.lead_steps()
    state(prepared, 14)
    lane.sample(14)
    trajectory = lane.job.trajectory
    assert trajectory.steps >= 2 * lane.codec.horizon
    commands = {}
    chunks = 0
    for step in range(14, trajectory.end_step + 8, 2):
        observed = trajectory.at(max(14, step - 1))
        state(prepared, step, observed)
        response = lane.sample(step)
        chunks += 1
        for k, action in enumerate(response["chunk"]["actions"]):
            raw = np.asarray(action["raw_action"])
            if step + k in commands:
                np.testing.assert_array_equal(raw, commands[step + k])
            commands[step + k] = raw
        prepared.applier.tick()
        if prepared.applier.pending is None:
            break
        assert prepared.service.goal.text is None
    q = np.array([commands[s] for s in sorted(commands)])
    velocity = np.diff(q, axis=0) * lane.fps
    acceleration = np.diff(velocity, axis=0) * lane.fps
    assert np.linalg.norm(velocity, axis=1).max() <= 0.2 + 1e-5
    assert np.linalg.norm(acceleration, axis=1).max() <= 0.3 + 1e-4
    assert chunks > 2 and prepared.s.latest("control.report").value.status == "ok"
    assert prepared.service.goal.text == "wipe" and prepared.service.mux.source == "policy"


def test_commands_reaching_endpoint_do_not_replace_measured_arrival(prepared):
    state(prepared, 10)
    send(prepared)
    state(prepared, 14)
    prepared.service.preparation.sample(14)
    end = prepared.service.preparation.job.trajectory.end_step
    for step in (end, end + 1, end + 2):
        state(prepared, step)
        prepared.service.preparation.sample(step)
        prepared.applier.tick()
    assert prepared.service.goal.text is None and prepared.applier.pending


@pytest.mark.parametrize("control", ["hold", "estop", "clear_goal"])
def test_pause_stop_or_clear_interrupts_restoration_without_starting_skill(prepared, control):
    state(prepared, 10)
    send(prepared)
    send(prepared, control, issuer="operator", cid="interrupt")
    prepared.applier.tick()
    assert prepared.applier.pending is None and prepared.service.preparation.job is None
    assert prepared.service.mux.source == "hold" and prepared.service.goal.text is None
    assert prepared.applier.reports["start"][1].status == "rejected"


def test_release_cannot_bypass_restoration(prepared):
    state(prepared, 10)
    send(prepared)
    send(prepared, "release", issuer="operator", cid="release")
    assert prepared.s.latest("control.report").value.status == "rejected"
    assert prepared.applier.pending and prepared.service.mux.source == "prepare"


def test_operator_hold_blocks_cognition_sys2_restore(prepared):
    state(prepared, 10)
    send(prepared, "hold", issuer="operator", cid="operator")
    send(prepared)
    assert prepared.s.latest("control.report").value.status == "rejected"
    assert prepared.applier.pending is None and prepared.service.preparation.job is None
    assert prepared.service.mux.issuer == "operator"


def test_preparation_timeout_holds_and_never_commits(prepared, monkeypatch):
    state(prepared, 10)
    send(prepared)
    deadline = prepared.service.preparation.job.deadline
    import apexio.control.applier as module

    monkeypatch.setattr(module.time, "monotonic", lambda: deadline + 1)
    prepared.applier.tick()
    assert prepared.service.mux.source == "hold" and prepared.service.goal.text is None
    assert "timed out" in prepared.s.latest("control.report").value.detail


def test_preparation_duplicate_command_preserves_same_job(prepared):
    state(prepared, 10)
    cmd = send(prepared)
    job = prepared.service.preparation.job
    prepared.applier.handle(Item(1, 10, time.time_ns(), cmd))
    assert prepared.service.preparation.job is job
    assert prepared.s.latest("control.report").value.status == "preparing"
    send(prepared, cid="start", text="different")
    assert prepared.service.preparation.job is job
    assert prepared.s.latest("control.report").value.status == "rejected"


def test_session_change_drops_preparation(prepared):
    state(prepared, 10)
    send(prepared)
    prepared.service.session_id += 1
    prepared.applier.tick()
    assert prepared.service.goal.text is None and prepared.service.mux.source == "hold"


def test_finish_moves_to_end_pose_then_holds_without_starting_a_goal(env):
    lane = env.service.preparation
    lane.end_poses["wipe"] = ControlPosePreset(profile(), lane.codec)
    state(env, 10)
    send(env, "finish", cid="end", skill_id="wipe")
    assert env.s.latest("control.report").value.status == "preparing" and env.service.mux.source == "prepare"
    state(env, 12)
    lane.sample(12)
    state(env, 14)
    lane.sample(14)
    end = lane.job.trajectory.end_step
    for step in (end, end + 1, end + 2):
        state(env, step, (1, 0, 0))
        lane.sample(step)
        env.applier.tick()
    assert env.applier.pending is None and env.service.mux.source == "hold"
    assert env.s.latest("control.report").value.detail == "end pose reached" and env.service.goal.text is None


def test_finish_without_end_pose_is_a_hold(env):
    state(env, 10)
    send(env, "finish", cid="end", skill_id="wipe")
    assert env.s.latest("control.report").value.status == "ok" and env.service.mux.source == "hold"


def test_preparing_report_extends_cognition_sys2_wait_and_is_not_success(env):
    cognition_sys2 = CognitionSys2Supervisor(env.s, lambda *_: Decision("reply"), {"wipe": "wipe"})
    try:
        cognition_sys2.apply(
            Decision("set_goal", "wipe", "clean"),
            SimpleNamespace(kind="user_input", text="clean", payload={"utterance": "clean"}),
        )
        cmd, _, deadline, _, _ = cognition_sys2.command
        cognition_sys2.on_report(Report(cmd, "preparing", timeout_s=120))
        assert cognition_sys2.command.cmd_id == cmd and cognition_sys2.command.deadline > deadline + 100
        assert cognition_sys2.task.phase == "preparing" and cognition_sys2.task.status == "active"
        assert env.s.latest("control.command").value.args["skill_id"] == "wipe"
    finally:
        cognition_sys2.close()


@pytest.mark.parametrize("angle", [0.3, math.pi, math.pi - 0.0001])
def test_pose_rotation_interpolation_stays_on_so3(angle):
    sf = [{"name": "pose", "dim": 9, "kind": "eef_pose"}]
    codec = ActionCodec.from_schemas(sf, [{"name": "pose", "start": 0, "end": 9}], horizon=4)
    r0 = np.eye(3)
    r1 = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    start = np.r_[np.zeros(3), r0[:, 0], r0[:, 1]]
    target = np.r_[[0.1, 0, 0], r1[:, 0], r1[:, 1]]
    cfg = {
        "min_duration_s": 1,
        "timeout_s": 120,
        "fields": {
            "pose": {
                "target": target.tolist(),
                "tolerance": 0.001,
                "max_velocity": 0.1,
                "max_acceleration": 0.2,
                "rotation_tolerance": 0.01,
                "max_angular_velocity": 0.3,
                "max_angular_acceleration": 0.5,
            }
        },
    }
    trajectory = Trajectory(ControlPosePreset(cfg, codec), start, 10, 15, 2 * codec.horizon)
    matrices = [rot6d_to_matrix(trajectory.at(s)[3:]) for s in range(10, trajectory.end_step + 1)]
    for r in matrices:
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-10)
        assert np.linalg.det(r) == pytest.approx(1)
    angular_steps = np.array(
        [math.acos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)) * 15 for a, b in zip(matrices, matrices[1:])]
    )
    assert angular_steps.max() <= 0.3 + 1e-4
    assert np.abs(np.diff(angular_steps) * 15).max() <= 0.5 + 1e-3
    np.testing.assert_allclose(matrices[-1], r1, atol=1e-8)


from apexio.control.config import ControlConfig
from apexio.control.server import ControlServer


def test_invalid_position_and_limits_rejected(env):
    codec = env.service.preparation.codec
    for patch in (
        {"target": [1, 2]},
        {"target": [float("nan"), 0, 0]},
        {"max_velocity": 0},
        {"max_acceleration": float("inf")},
    ):
        cfg = profile()
        cfg["fields"]["arm"].update(patch)
        with pytest.raises(ValueError):
            ControlPosePreset(cfg, codec)


def test_missing_or_stale_observation_never_starts(prepared):
    send(prepared)
    assert prepared.s.latest("control.report").value.status == "rejected" and prepared.service.goal.text is None
    prepared.s.put("obs.state", 10, ObsState(np.zeros(3)), timestamp_ns=time.time_ns() - 6_000_000_000)
    send(prepared, cid="stale")
    assert "stale" in prepared.s.latest("control.report").value.detail
    prepared.s.put("obs.state", 11, ObsState(np.zeros(3)), timestamp_ns=time.time_ns() - 1_500_000_000)
    send(prepared, cid="slow-client")
    assert "stale" not in prepared.s.latest("control.report").value.detail


def test_preparation_cannot_fall_back_to_old_policy(prepared):
    state(prepared, 10)
    send(prepared)
    # A broken preparation source may hold; it never replays the old skill.
    prepared.service.preparation.job = None
    _, source, selected = prepared.service.mux.sample_with_source(10)
    assert source == "hold" and selected == "prepare"


@pytest.mark.usefixtures("env")
def test_client_raw_goal_is_routed_to_cognition_sys2_when_start_poses_configured():
    from apexio.control.pipeline import ControlPipeline
    from apexio.stream import Stream

    service = ControlPipeline(Stream(), image_tap=False, start_poses={"wipe": profile()})
    try:
        called = []
        handler = service.wrap_transport_handler(lambda *args: called.append(args) or {"ok": True})
        result = handler("set_goal", {"goal": {"language": "clean"}, "goal_id": "raw"})
        assert result["routed"] == "evt" and called == []
        ack = handler("inject_event", {"utterance": "clean", "direct_goal": True})
        assert not ack["goal_latched"] and called == []
        with pytest.raises(ValueError):
            handler("set_goal", {"goal": {"target_state": [1, 2, 3]}})
    finally:
        service.close()


def test_goal_change_during_restore_drops_old_start(prepared):
    state(prepared, 10)
    send(prepared)
    prepared.service.goal.set("new goal", step=10)
    prepared.applier.tick()
    assert prepared.applier.pending is None and prepared.service.goal.text == "new goal"
    assert prepared.service.mux.source == "hold"


def test_other_goal_rpc_during_restore_holds_immediately_and_applier_reports(prepared):
    state(prepared, 10)
    send(prepared)
    assert prepared.service.mux.source == "prepare"
    prepared.service.dispatch_rpc("clear_goal", {"goal_id": None}, issuer="client")
    assert prepared.service.mux.source == "hold" and prepared.applier.pending  # stopped; report not sent yet
    prepared.applier.tick()
    assert prepared.applier.pending is None and prepared.service.preparation.job is None
    assert prepared.s.latest("control.report").value.status == "rejected"


def test_missing_skill_id_cannot_bypass_configured_start_pose(prepared):
    state(prepared, 10)
    cmd = Command("raw", "cognition_sys2", "set_goal", {"instruction": "wipe"})
    prepared.applier.handle(Item(0, 10, time.time_ns(), cmd))
    assert prepared.service.goal.text is None and prepared.s.latest("control.report").value.status == "rejected"


def test_restoring_from_own_hold_returns_to_hold_for_explicit_cognition_sys2_release(prepared):
    state(prepared, 10)
    send(prepared, "hold", cid="hold")
    send(prepared)
    lane = prepared.service.preparation
    state(prepared, 14)
    lane.sample(14)
    end = lane.job.trajectory.end_step
    for step in (end, end + 1):
        state(prepared, step, (1, 0, 0))
        prepared.applier.tick()
    assert prepared.service.goal.text == "wipe" and prepared.service.mux.source == "hold"
    assert prepared.s.latest("control.report").value.status == "ok"


def test_nan_measurement_aborts_without_old_skill_fallback(prepared):
    state(prepared, 10)
    send(prepared)
    state(prepared, 11, (float("nan"), 0, 0))
    prepared.applier.tick()
    assert prepared.service.goal.text is None and prepared.service.mux.source == "hold"
    with pytest.raises(RuntimeError):
        prepared.service.mux.sample_with_source(11)


def test_sink_left_is_reached_by_preparation_only_from_the_sink():
    """navigate_to_sink_left's base is moved over in a straight line by the start-pose preparation, the sink front to
    its left within the timeout."""
    cfg = ControlConfig.from_profile(str(G2_PROFILE))
    codec = g2_codec(15)
    preset = ControlPosePreset(cfg.start_poses["navigate_to_sink_left"], codec)
    sf = codec.state_fields
    lead = math.ceil(codec.horizon * 0.5)

    def seconds(base):
        state = np.zeros(codec.state_dim)
        state[sf["base_se2_map"].state] = base
        return (Trajectory(preset, state, 0, 15, 2 * codec.horizon).steps + lead) / 15

    sink = cfg.skill_arrivals["navigate_to_sink"]["target"]
    assert seconds(sink) < preset.timeout


def test_g2_profile_configuration_wires_into_transport():
    cfg = ControlConfig.from_profile(str(G2_PROFILE))
    transport = ControlServer.from_config(cfg)
    try:
        assert len(transport.pipeline.start_poses) == 6
        assert transport.pipeline.task_router.task_mode == "event"
    finally:
        transport.close()


def test_cognition_sys2_pause_during_preparation_ignores_old_failure(prepared):
    cognition_sys2 = CognitionSys2Supervisor(prepared.s, lambda *_: Decision("reply"), {"wipe": "wipe"})
    try:
        state(prepared, 10)
        cognition_sys2.apply(
            Decision("set_goal", "wipe", "clean"),
            SimpleNamespace(kind="user_input", text="clean", payload={"utterance": "clean"}),
        )
        prepared.applier.handle(prepared.s.latest("control.command"))
        cognition_sys2.step()
        assert cognition_sys2.task.phase == "preparing"
        input_event(prepared.s, task_action="pause")
        cognition_sys2.step()
        prepared.applier.handle(prepared.s.latest("control.command"))
        cognition_sys2.step()
        assert cognition_sys2.task.status == "paused" and cognition_sys2.command is None
        assert prepared.service.goal.text is None and prepared.service.mux.source == "hold"
    finally:
        cognition_sys2.close()


def test_real_websocket_skill_preparation_and_pause():
    import threading

    from conftest import free_port

    from apexio.stream.transport import RemoteStream
    from apexio.wire.robot.client import WebSocketClientTransport
    from apexio.wire.robot.schema import ControlRequest, ObservationFrame, ServerMetadata

    port = free_port()
    transport = ControlServer(
        host="127.0.0.1",
        port=port,
        gil_watchdog=False,
        idle_timeout_s=1,
        state_fields=[{"name": "arm", "dim": 3, "kind": "eef_pose"}],
        start_poses={"wipe": profile()},
    )
    metadata = ServerMetadata(
        capabilities=("predict", "set_goal", "clear_goal"),
        embodiment="test",
        cameras=(),
        action_dim=3,
        action_schema=({"name": "arm", "start": 0, "end": 3},),
        history_length=1,
        obs_stride=1,
        num_history_groups=1,
        policy_action_horizon=4,
        expected_control_fps=15,
    )

    def handler(op, payload):
        if op != "predict":
            return {"ok": True}
        return {
            "request_id": payload["request_id"],
            "chunk": {"start_step": payload["history"][-1]["step"], "actions": [{"raw_action": [9, 9, 9]}] * 4},
            "diagnostics": {},
        }

    thread = threading.Thread(target=lambda: transport.serve(handler, metadata=metadata), daemon=True)
    thread.start()
    wire = None
    remote = None
    try:
        end = time.monotonic() + 5
        while time.monotonic() < end and transport.upstream is None:
            time.sleep(0.01)
        wire = WebSocketClientTransport(host="127.0.0.1", port=port, connect_timeout_s=5)
        remote = RemoteStream(
            f"ws://127.0.0.1:{transport.upstream.port}",
            subscribe=["control.report", "control.goal", "control.lane"],
            since="now",
        )

        def predict(step, q):
            return wire.predict(
                ControlRequest(
                    request_id=str(step),
                    history=(ObservationFrame(step=step, state=tuple(q), images={}, timestamp_ns=time.time_ns()),),
                )
            )

        predict(10, (0, 0, 0))
        remote.put(
            "control.command",
            10,
            Command("ws-start", "cognition_sys2", "set_goal", {"instruction": "wipe", "skill_id": "wipe"}),
        )
        end = time.monotonic() + 3
        while time.monotonic() < end and transport.applier.pending is None:
            time.sleep(0.01)
        assert transport.applier.pending and transport.pipeline.goal.text is None
        first = predict(14, (0, 0, 0))
        assert first.chunk.metadata["source"] == "prepare"
        assert abs(first.chunk.actions[0]["raw_action"][0]) < 0.01
        remote.put("control.command", 14, Command("ws-pause", "operator", "hold"))
        end = time.monotonic() + 3
        while time.monotonic() < end and transport.applier.pending is not None:
            time.sleep(0.01)
        assert transport.applier.pending is None and transport.pipeline.goal.text is None
        out = predict(15, (0.01, 0, 0))
        assert out.chunk.metadata["source"] == "hold"
    finally:
        if remote:
            remote.close()
        if wire:
            wire.close()
        transport.close()
        thread.join(timeout=3)


def test_slow_policy_inference_does_not_block_pause_or_preparation_tick(prepared):
    import threading

    state(prepared, 10)
    send(prepared)
    entered, release = threading.Event(), threading.Event()

    def busy():
        with prepared.service._lock:
            entered.set()
            release.wait(3)

    thread = threading.Thread(target=busy)
    thread.start()
    try:
        assert entered.wait(1)
        started = time.monotonic()
        prepared.applier.tick()
        assert time.monotonic() - started < 0.1
        send(prepared, "hold", issuer="operator", cid="interrupt")
        assert not release.is_set() and prepared.applier.pending is None
        assert prepared.service.mux.source == "hold"
    finally:
        release.set()
        thread.join(timeout=3)


def test_resume_after_interrupted_preparation_retries_skill_instead_of_old_goal(prepared):
    cognition_sys2 = CognitionSys2Supervisor(prepared.s, lambda *_: Decision("reply"), {"wipe": "wipe"})
    try:
        state(prepared, 10)
        cognition_sys2.apply(
            Decision("set_goal", "wipe", "clean"),
            SimpleNamespace(kind="user_input", text="clean", payload={"utterance": "clean"}),
        )
        prepared.applier.handle(prepared.s.latest("control.command"))
        cognition_sys2.step()
        input_event(prepared.s, task_action="pause")
        cognition_sys2.step()
        prepared.applier.handle(prepared.s.latest("control.command"))
        cognition_sys2.step()
        assert cognition_sys2.pending_skill == "wipe" and prepared.service.goal.text is None
        input_event(prepared.s, task_action="resume")
        cognition_sys2.step()
        resumed = prepared.s.latest("control.command")
        assert resumed.value.kind == "set_goal" and resumed.value.args["skill_id"] == "wipe"
        prepared.applier.handle(resumed)
        cognition_sys2.step()
        assert prepared.service.mux.source == "prepare" and prepared.service.goal.text is None
        lane = prepared.service.preparation
        state(prepared, 14)
        lane.sample(14)
        end = lane.job.trajectory.end_step
        for step in (end, end + 1):
            state(prepared, step, (1, 0, 0))
            prepared.applier.tick()
            cognition_sys2.step()
        # Originally held: the cognition_sys2 explicitly releases only after goal startup succeeds.
        prepared.applier.handle(prepared.s.latest("control.command"))
        cognition_sys2.step()
        assert cognition_sys2.task.status == "active" and cognition_sys2.pending_skill is None
        assert prepared.service.goal.text == "wipe" and prepared.service.mux.source == "policy"
    finally:
        cognition_sys2.close()


def test_backend_refuses_prepared_goal_keeps_hold(prepared):
    state(prepared, 10)
    send(prepared)
    prepared.service.wrap_transport_handler(lambda *_: {"ok": False, "error": "refused"})
    lane = prepared.service.preparation
    state(prepared, 14)
    lane.sample(14)
    end = lane.job.trajectory.end_step
    for step in (end, end + 1):
        state(prepared, step, (1, 0, 0))
        prepared.applier.tick()
    assert prepared.applier.pending is None and prepared.service.goal.text is None
    assert prepared.service.mux.source == "hold" and prepared.s.latest("control.report").value.status == "rejected"


def test_client_restart_stops_restoration_before_new_session_chunk(prepared):
    state(prepared, 100)
    send(prepared)
    service = prepared.service
    service._record_frames({"request_id": "old"}, [{"state": [0, 0, 0]}], (100,), (time.time_ns(),), time.time_ns())
    service._record_frames({"request_id": "new"}, [{"state": [0, 0, 0]}], (5,), (time.time_ns(),), time.time_ns())
    assert service.mux.source == "hold"  # stops at once; the cleanup and the report are the applier's
    prepared.applier.tick()
    assert prepared.applier.pending is None and service.preparation.job is None and service.goal.text is None
    assert prepared.s.latest("control.report").value.status == "rejected"


def test_base_velocity_only_protocol_brakes_smoothly_and_preserves_overlap():
    from apexio.stream import Stream

    sf = [
        {"name": "base_se2_map", "dim": 3, "kind": "base_pose_se2"},
        {"name": "base_velocity_body", "dim": 3, "kind": "base_velocity_se2"},
    ]
    codec = ActionCodec.from_schemas(sf, [{"name": "base_velocity_body", "start": 0, "end": 3}], horizon=15)
    cfg = {
        "min_duration_s": 4,
        "timeout_s": 60,
        "fields": {
            "base_se2_map": {
                "target": [0, 0, 0],
                "tolerance": 0.01,
                "max_velocity": 0.1,
                "max_acceleration": 0.1,
                "rotation_tolerance": 0.02,
                "max_angular_velocity": 0.2,
                "max_angular_acceleration": 0.3,
            }
        },
    }
    stream = Stream(realtime_window_s=None)
    lane = PrepareLane(stream, codec, 15, {"skill": cfg})
    moving = np.array([0, 0, 0, 0.3, 0.2, 0.4])
    stream.put("obs.state", 0, ObsState(moving.copy()))
    assert lane.begin("skill", stream.latest("obs.state"))  # position matches, but still moving
    first = lane.sample(0)["chunk"]["actions"]
    velocity = np.array([a["raw_action"] for a in first])
    initial = np.vstack((moving[3:], velocity))
    assert np.linalg.norm(np.diff(initial[:, :2], axis=0) * 15, axis=1).max() <= 0.1 + 1e-6
    assert np.abs(np.diff(initial[:, 2]) * 15).max() <= 0.3 + 1e-6
    assert np.linalg.norm(velocity[0, :2]) > 0.1  # decelerate from measured speed, never snap to cap
    np.testing.assert_allclose(velocity, moving[3:][None, :].repeat(15, axis=0), atol=1e-7)
    stream.put("obs.state", 5, ObsState(moving.copy()))
    second = lane.sample(5)["chunk"]["actions"]
    np.testing.assert_array_equal([a["raw_action"] for a in first[5:]], [a["raw_action"] for a in second[:10]])
    assert np.linalg.norm(second[-1]["raw_action"][:2]) < np.linalg.norm(velocity[0, :2])


def test_g2_profile_restores_the_base_in_closed_loop():
    """The shipped profile's base is planar (kind base_pose_se2): the end pose of a navigation is reached by the body
    velocities of the chunk alone, inside the profile's limits."""
    from apexio.stream import Stream

    cfg, codec = ControlConfig.from_profile(str(G2_PROFILE)), g2_codec(15)
    stream = Stream(realtime_window_s=None)
    lane = PrepareLane(stream, codec, 15, cfg.start_poses, cfg.end_poses)
    preset = lane.end_poses["navigate_to_sink"]
    base, vel = codec.state_fields["base_se2_map"], codec.state_fields["base_velocity_body"]
    limit = next(f for f in preset.fields if f.is_planar)
    assert limit.field is base and limit.rotation_tolerance > 0  # the yaw has its own, wrapped, tolerance
    measured = np.zeros(codec.state_dim)
    for f in preset.fields:
        measured[f.field.state] = f.target
    measured[base.state] = [2.359, 1.001, -1.063]  # where a G2 navigation stopped: 0.25 m, 0.26 rad off
    stream.put("obs.state", 0, ObsState(measured.copy()))
    assert lane.begin("navigate_to_sink", stream.latest("obs.state"), end=True)
    plan = {}
    for step in range(1, 15 * 30):
        if step % 5 == 1:  # a request every 5 steps, overlapping chunks
            for k, a in enumerate(lane.sample(step - 1)["chunk"]["actions"]):
                plan[step - 1 + k] = np.asarray(a["raw_action"])[vel.action]
            if lane.job.arrived_frames >= 2:
                break
        v, pose = plan[step - 1], measured[base.state].copy()
        c, s = math.cos(pose[2]), math.sin(pose[2])
        pose[:2] += np.array([[c, -s], [s, c]]) @ v[:2] / 15
        pose[2] = wrap_angle(pose[2] + v[2] / 15)
        measured[base.state], measured[vel.state] = pose, v
        stream.put("obs.state", step, ObsState(measured.copy()))
    assert lane.job.arrived_frames >= 2 and preset.within(measured) and step < 15 * 10
    v = np.array([plan[k] for k in sorted(plan)])
    assert np.linalg.norm(v[:, :2], axis=1).max() <= limit.max_velocity + 1e-6
    assert np.abs(v[:, 2]).max() <= limit.max_angular_velocity + 1e-6
    assert np.linalg.norm(v[-1]) < 1e-3  # the trajectory ends at rest


def test_non_goal_rpc_does_not_cancel_running_preparation(prepared):
    state(prepared, 10)
    send(prepared)
    job = prepared.service.preparation.job
    prepared.service.dispatch_rpc("health", {}, issuer="client")
    assert prepared.service.preparation.job is job and prepared.service.mux.source == "prepare"


def test_rotation_path_near_half_turn_with_arbitrary_axis_reaches_exact_target():

    axis = np.array([1.0, -2.0, 3.0])
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    theta = math.pi - 1e-6
    r = np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * (skew @ skew)
    _, at = rotation_path(np.r_[np.eye(3)[:, 0], np.eye(3)[:, 1]], np.r_[r[:, 0], r[:, 1]])
    np.testing.assert_allclose(rot6d_to_matrix(at(1)), r, atol=1e-8)


def test_skills_are_defined_once_and_reach_cognition_sys2_via_stream():
    from apexio.control.config import ControlConfig
    from apexio.stream import Stream

    cfg = ControlConfig.from_profile(str(G2_PROFILE))
    assert cfg.skill_instructions["navigate_to_sink"] == "move to sink"
    assert set(cfg.start_poses) == set(cfg.skills)
    s = Stream()
    transport = ControlServer.from_config(cfg, stream=s)
    cognition_sys2 = CognitionSys2Supervisor(s, None)
    try:
        assert cognition_sys2.skills == cfg.skill_instructions  # without skills it reads meta.skills
        assert s.latest("meta.skills.descriptions").value == cfg.skill_descriptions
        refs = s.latest("meta.skills.done_images").value
        assert set(refs) == set(cfg.skills) and all(v[:2] == b"\xff\xd8" for v in refs.values())  # JPEG
    finally:
        cognition_sys2.close()
        transport.close()
    assert set(cfg.skill_descriptions) == set(cfg.skills)
    from apexio.trigger.config import TriggerConfig

    with pytest.raises(ValueError, match="watch_region"):
        TriggerConfig.from_dict({"watch_region": ["sink"]})
    with pytest.raises(ValueError, match="description"):
        ControlConfig.from_dict({"skills": {"a": {"instruction": "x", "description": "  "}}})
    with pytest.raises(ValueError, match="done_image"):
        ControlConfig.from_dict({"skills": {"a": {"instruction": "x", "done_image": "/nonexistent.jpg"}}})
    for bad in (
        {"target": [1, 2]},
        {"target": [1, 2, 3], "tolerance": 0, "rotation_tolerance": 0.3},
        {"target": [1, 2, float("nan")], "tolerance": 0.3, "rotation_tolerance": 0.3},
    ):
        with pytest.raises(ValueError, match="arrival"):
            ControlConfig.from_dict({"skills": {"a": {"instruction": "x", "arrival": bad}}})
    assert set(cfg.skill_arrivals) == {"navigate_to_sink", "navigate_to_sink_left", "navigate_to_home_position"}
    assert "base_se2_map" not in cfg.start_poses["tidy_wooden_box"]["fields"]
    # a place is written once, at the navigation's end: the arrival check takes end_pose's base, manipulation start
    # poses carry no base
    assert cfg.skill_arrivals["navigate_to_sink"]["target"] == [2.383, 0.749, -0.8034]
    assert "base_se2_map" not in cfg.start_poses["put_cup_right_of_sink"]["fields"]
    assert {"navigate_to_sink", "wipe_stains"} <= set(cfg.end_poses)
    assert cfg.active_parts["move to sink"] == ("base_velocity_body", "base_se2_map") and len(cfg.active_parts) == 6
    with pytest.raises(ValueError, match="active_part"):
        ControlConfig.from_dict({"skills": {"a": {"instruction": "x", "active_part": "legs"}}})
    only_text = ControlConfig.from_dict({"skills": {"a": {"instruction": "x", "start_pose": None}}})
    assert only_text.start_poses == {} and only_text.skill_instructions == {"a": "x"}
    with pytest.raises(ValueError):
        ControlConfig.from_dict({"skills": {"a": {"start_pose": None}}})
    with pytest.raises(ValueError, match="unknown keys"):
        ControlConfig.from_dict({"initial_poses": {}})
    with pytest.raises(ValueError, match="unknown keys"):
        ControlConfig.from_dict({"skills": {"a": {"instruction": "x", "done_img": "typo"}}})
