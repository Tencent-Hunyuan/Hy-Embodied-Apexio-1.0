"""control config assembly + task_router (no GPU).

control's control plane: authority / goal_state / Mux.

Deployment profile: sections, overrides, every component's config from the G2 profile, hub authentication.

hold / release / estop: CommandApplier + ControlPipeline + HoldLane, a fake PerAction called directly (no websocket)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import G2_PROFILE

from apexio import profile
from apexio.cognition_sys2.config import CognitionSys2Config
from apexio.console.config import ConsoleConfig
from apexio.control.applier import CommandApplier
from apexio.control.authority import Authority
from apexio.control.config import ControlConfig, PolicyConfig
from apexio.control.goal_state import GoalLatch
from apexio.control.lanes import LaneMux, MuxDeniedError
from apexio.control.pipeline import ControlPipeline
from apexio.hub.config import HubConfig
from apexio.routing import TaskRouter, is_clear
from apexio.stream import Command, LaneRecord, ObsState, Stream
from apexio.stream.transport import StreamServer
from apexio.trigger.config import TriggerConfig

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_without_profile():
    cfg = ControlConfig.from_profile()
    assert cfg.policy == PolicyConfig() and cfg.policy.vision_predictor == "prediction" and cfg.layout is None
    assert cfg.host == "127.0.0.1" and cfg.port == 9000 and cfg.image_format == "raw"
    assert cfg.health_port is None and cfg.task_mode == "passthrough"


def test_g2_profile_merge_and_cli_override():
    cfg = ControlConfig.from_profile(str(G2_PROFILE), ["control.port=9123", "control.policy.url=127.0.0.1:9999"])
    assert (
        cfg.policy.url == "127.0.0.1:9999"
        and cfg.policy.vision_predictor == "prediction"
        and cfg.policy.prediction is True
    )
    assert cfg.stream_port == 9101 and cfg.transport == {"realtime_window_s": 15.0, "idle_timeout_s": -1}
    assert cfg.port == 9123 and cfg.health_port == 9001
    assert cfg.layout.state_dim == 56 and cfg.layout.model_action_dim == 32 and cfg.layout.action_dim == 35


def test_layout_rejects_bad_fields():
    good = ControlConfig.from_profile(str(G2_PROFILE)).layout
    import yaml

    from apexio.control.layout import Layout

    raw = yaml.safe_load(G2_PROFILE.read_text())["control"]["layout"]
    assert Layout.from_dict(raw) == good
    for change in (
        {"base": {"pose": "base_velocity_body", "velocity": "base_velocity_body"}},
        {"gripper": {"state_indices": [39], "action_indices": [18, 19], "open": 0, "closed": -0.9}},
        {"gripper": {"state_indices": [39, 40], "action_indices": [18, 99], "open": 0, "closed": -0.9}},
        {"state_fields": [["a", 0, "pose"]]},
        {"cameras": {}},
        {"extra": 1},
        {"parts": {"legs": ["knee"]}},
        {"parts": {"legs": []}},
        {"unactuated": ["knee"]},
        {"gripper": {**raw["gripper"], "close": -0.9}},
        {"base": {**raw["base"], "frame": "map"}},
        {"state_fields": [f if f[0] != "base_se2_map" else [f[0], 3, "pose"] for f in raw["state_fields"]]},
        {"cameras": {"head": {**raw["cameras"]["head"], "fps": 15}}},
    ):
        with pytest.raises(ValueError):
            Layout.from_dict({**raw, **change})


def test_layout_gripper_and_base_conversions():
    layout = ControlConfig.from_profile(str(G2_PROFILE)).layout
    robot = np.array([0.0, -0.45, -0.9], np.float32)
    np.testing.assert_allclose(layout.gripper_to_model(robot), [0, 0.5, 1], atol=1e-6)
    np.testing.assert_allclose(layout.gripper_to_robot(layout.gripper_to_model(robot)), robot, atol=1e-6)
    state = np.zeros(56, np.float32)
    state[50:53] = [1.0, 2.0, np.pi / 2]  # facing +y
    chunk = np.zeros((2, 32), np.float32)
    chunk[:, 29] = 0.3  # vx 0.3 m/s in the body frame
    chunk[:, 18] = 1.0  # left gripper closed (model units)
    actions = layout.wire_actions(chunk, state, dt=0.1)
    np.testing.assert_allclose(actions[0]["fields"]["base_se2_map"], [1.0, 2.03, np.pi / 2], atol=1e-6)
    np.testing.assert_allclose(actions[1]["fields"]["base_se2_map"], [1.0, 2.06, np.pi / 2], atol=1e-6)
    assert actions[0]["fields"]["l_aperture"] == [np.float32(-0.9)] and len(actions[0]["raw_action"]) == 35


def test_policy_velocities_are_clipped_to_the_layout_limits():
    import yaml

    from apexio.control.layout import Layout

    raw = yaml.safe_load(G2_PROFILE.read_text())["control"]["layout"]
    layout = Layout.from_dict({**raw, "limits": {"base_velocity_body": [0.5, 0.1, 0.6]}})
    chunk = np.zeros((2, 32), np.float32)
    chunk[0, 29:32] = [1.5, -0.3, 0.2]  # vx and vy over, wz inside
    chunk[1, 29:32] = [0.4, 0.05, -2.0]
    model, clipped = layout.clip(chunk)
    np.testing.assert_allclose(model[:, 29:32], [[0.5, -0.1, 0.2], [0.4, 0.05, -0.6]], atol=1e-7)
    assert clipped == 3 and chunk[0, 29] == 1.5  # the caller's chunk is untouched
    state = np.zeros(56, np.float32)
    actions = layout.wire_actions(chunk, state, dt=0.1)  # the base pose follows the clipped velocity
    np.testing.assert_allclose(actions[0]["fields"]["base_velocity_body"], [0.5, -0.1, 0.2], atol=1e-7)
    np.testing.assert_allclose(actions[0]["fields"]["base_se2_map"], [0.05, -0.01, 0.02], atol=1e-6)
    assert Layout.from_dict({**raw, "limits": {"base_velocity_body": 0.5}}).clip(chunk)[1] == 2  # one number: every dim
    assert (
        Layout.from_dict({k: v for k, v in raw.items() if k != "limits"}).clip(chunk)[1] == 0
    )  # none set: nothing clipped
    for bad in (
        {"l_hand_pose_root": 1.0},
        {"base_velocity_body": [0.5, 0.1]},
        {"base_velocity_body": 0},
        {"base_velocity_body": [0.5, 0.1, float("inf")]},
        {"base_se2_map": 1.0},
        {"nope": 1.0},
        {"base_velocity_body": True},
    ):
        with pytest.raises(ValueError, match="limits"):
            Layout.from_dict({**raw, "limits": bad})


def test_a_fixed_base_arm_with_one_camera():
    from apexio.control.layout import Layout
    from apexio.control.server import ControlServer

    arm = {
        "cameras": {"front": {"warmup_shape": [48, 64, 3]}},
        "state_fields": [["joints", 6, "joint_position"], ["gripper", 1, "gripper_aperture"]],
        "model_action_fields": [["joints", 6, "joint_position"], ["gripper", 1, "gripper_aperture"]],
        "gripper": {"state_indices": [6], "action_indices": [6], "open": 0.0, "closed": 1.0},
    }
    layout = Layout.from_dict(arm)
    assert not layout.has_base and layout.action_dim == 7 and [c.policy_name for c in layout.cameras] == ["front"]
    actions = layout.wire_actions(np.ones((2, 7), np.float32), np.zeros(7, np.float32), dt=0.1)
    assert len(actions[0]["raw_action"]) == 7 and set(actions[0]["fields"]) == {"joints", "gripper"}
    with pytest.raises(ValueError, match="both pose and velocity"):
        Layout.from_dict({**arm, "base": {"pose": "joints"}})
    cfg = ControlConfig.from_dict({"layout": arm, "skills": {"reach": {"instruction": "reach the cup"}}})
    ControlServer.from_config(cfg).close()  # hold / prepare without a base
    with pytest.raises(ValueError, match="mobile base"):
        ControlConfig.from_dict(
            {
                "layout": arm,
                "skills": {
                    "go": {
                        "instruction": "x",
                        "arrival": {"target": [0, 0, 0], "tolerance": 0.1, "rotation_tolerance": 0.1},
                    }
                },
            }
        )


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        ControlConfig.from_dict({"policy": {"denoise_step": 2}})
    with pytest.raises(ValueError):
        ControlConfig.from_dict({"task_mode": "cognition_sys2"})
    with pytest.raises(ValueError, match="transport"):
        ControlConfig.from_dict({"transport": {"kind": "websocket"}})
    # a misspelt key below the first level is an error too, not a silent default
    pose = {"fields": {"arm": {"target": [0], "tolerance": 0.1, "max_velocity": 1, "max_acceleration": 1}}}
    ControlConfig.from_dict({"skills": {"a": {"instruction": "a", "start_pose": pose}}})
    for bad in (
        {"start_pose": {**pose, "timeout": 5}},
        {"end_pose": {"fields": {"arm": {"max_speed": 1}}}},
        {"arrival": {"target": [0, 0, 0], "tolerance": 0.3, "rotation_tolerance": 0.3, "radius": 1}},
    ):
        with pytest.raises(ValueError, match="unknown keys"):
            ControlConfig.from_dict({"skills": {"a": {"instruction": "a", **bad}}})
    with pytest.raises(ValueError, match="same instruction"):
        ControlConfig.from_dict({"skills": {"a": {"instruction": "go"}, "b": {"instruction": "go"}}})


def test_task_router_modes():
    s = Stream()
    r = TaskRouter(task_mode="passthrough", issuer="operator")
    out = r.submit(s, "wipe", 7)
    assert out.via == "control.command" and out.item.kind == "set_goal" and out.item.args["instruction"] == "wipe"
    assert out.item.based_on_step == 7 and s.latest("control.command").value is out.item
    ev = TaskRouter(task_mode="event").submit(s, "look left", 8, source="client.set_goal")
    assert ev.via == "system.event" and ev.item.kind == "user_input" and ev.item.payload["utterance"] == "look left"
    assert ev.item.text and s.latest("system.event").value is ev.item
    for word in ("", "null", " None ", "clear"):
        assert is_clear(word)
        assert TaskRouter(task_mode="event").route(word, 1).item.kind == "clear_goal"
    with pytest.raises(ValueError):
        TaskRouter(task_mode="x")


# ---------------------------------------------------------------- authority
def test_default_authority_file():
    a = Authority.load()
    assert a.check_kind("cognition_sys2", "set_goal") is None
    assert a.check_kind("operator", "estop") is None
    assert "may not" in a.check_kind("cognition_sys2", "estop_release")
    for kind in ("set_goal", "hold", "clear_goal", "release"):
        assert "unknown issuer" in a.check_kind("trigger", kind)
    assert a.check_kind("cognition_sys2", "override") is not None
    assert a.outranks("operator", "cognition_sys2")
    assert a.bypass_supersede("operator") and not a.bypass_supersede("cognition_sys2")


def test_authority_from_dict():
    a = Authority.from_dict({"issuers": {"x": {"priority": 5, "commands": ["hold"]}}})
    assert a.check_kind("x", "hold") is None
    assert a.priority("nobody") == -1


# ---------------------------------------------------------------- goal_state
def test_goal_state_epoch_and_publish():
    s = Stream()
    g = GoalLatch()
    g.set("wipe", "g1", step=10, issuer="cognition_sys2")
    assert g.text is not None and g.epoch == 1 and g.changed_step == 10
    rec = g.publish(s)
    assert rec.text == "wipe" and rec.issuer == "cognition_sys2" and s.latest("control.goal").step == 10
    g.clear(step=12, issuer="operator")
    assert g.text is None and g.epoch == 2 and g.goal_id is None
    g.publish(s)
    assert s.latest("control.goal").value.text is None and s.latest("control.goal").value.epoch == 2
    g.set("x")  # goal_id generated, the step unchanged
    assert g.goal_id.startswith("goal-") and g.changed_step == 12


# ---------------------------------------------------------------- mux
class _Lane:
    def __init__(self, name, chunk):
        self.name, self.chunk = name, chunk

    def sample(self, step):
        return None if self.chunk is None else {**self.chunk, "start_step": step}


def _mux(**lanes):
    s = Stream()
    return s, LaneMux(s, lanes, authority=Authority.load())


def test_mux_default_and_select_writes_record():
    s, m = _mux(policy=_Lane("policy", {"src": "cb"}), hold=_Lane("hold", {"src": "hold"}))
    assert s.latest("control.lane").value == LaneRecord(source="policy", issuer="init", reason="default")
    assert m.sample_with_source(5) == ({"src": "cb", "start_step": 5}, "policy", "policy")
    m.select("hold", issuer="operator", reason="test")
    assert s.latest("control.lane").value.source == "hold"
    assert m.sample_with_source(6)[0]["src"] == "hold"


def test_mux_priority_blocks_lower_issuer():
    _, m = _mux(policy=_Lane("policy", {}), hold=_Lane("hold", {}))
    m.select("hold", issuer="operator")
    with pytest.raises(MuxDeniedError):
        m.select("policy", issuer="trigger")
    m.select("policy", issuer="operator")  # the same issuer can lift its own
    m.select("hold", issuer="trigger")  # anyone can set it on the default lane
    m.select("policy", issuer="cognition_sys2")  # a higher priority overrides
    with pytest.raises(MuxDeniedError):
        m.select("nope", issuer="operator")


def test_mux_fallback_and_error():
    _, m = _mux(policy=_Lane("policy", {"src": "cb"}), hold=_Lane("hold", None))
    m.select("hold", issuer="operator")
    with pytest.raises(RuntimeError):
        m.sample_with_source(3)
    _, m2 = _mux(policy=_Lane("policy", None))
    with pytest.raises(RuntimeError):
        m2.sample_with_source(1)


def test_overrides_are_nested_and_yaml_typed():
    out = profile.parse_overrides(
        [
            "control.policy.url=h:1",
            "control.port=9001",
            "trigger.gate=false",
            "control.policy.prediction=false",
            "cognition_sys2.notes=",
        ]
    )
    assert out == {
        "control": {"policy": {"url": "h:1", "prediction": False}, "port": 9001},
        "trigger": {"gate": False},
        "cognition_sys2": {"notes": ""},
    }
    for bad in ("port=1", "robot.port=1", "control.port", "control..port=1"):
        with pytest.raises(ValueError):
            profile.parse_overrides([bad])


def test_load_merges_overrides_into_the_section(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text("control:\n  policy: {url: a:1, prediction: true}\n  port: 9000\n")
    section, base = profile.load_profile_section(str(path), "control", ["control.policy.url=b:2"])
    assert section == {"policy": {"url": "b:2", "prediction": True}, "port": 9000} and base == tmp_path
    path.write_text("robot: {}\n")
    with pytest.raises(ValueError, match="unknown sections"):
        profile.load_profile_section(str(path), "control")
    assert profile.load_profile_section(None, "trigger") == ({}, None)


def test_every_section_of_the_g2_profile_loads():
    control = ControlConfig.from_profile(str(G2_PROFILE))
    assert control.policy.url and control.layout.state_dim == 56 and len(control.skills) == 6
    assert all(Path(p).is_file() for p in control.done_images.values())  # relative to the profile
    trigger = TriggerConfig.from_profile(str(G2_PROFILE))
    assert trigger.gate.enabled is False and trigger.watch_region and trigger.engine_kwargs()["watch_region"]
    assert TriggerConfig.from_profile(str(G2_PROFILE), ["trigger.gate.enabled=true"]).gate.enabled is True
    sys2 = CognitionSys2Config.from_profile(str(G2_PROFILE))
    assert not sys2.model and not sys2.base_url  # the operator's endpoint: required, never shipped
    assert Path(sys2.notes).is_file() and sys2.api_key_env == "APEXIO_COGNITION_SYS2_API_KEY"
    console = ConsoleConfig.from_profile(str(G2_PROFILE))
    assert console.port == 8800 and console.task_mode == "event"
    assert profile.hub_url(str(G2_PROFILE)) == "ws://127.0.0.1:9100"
    assert profile.upstream_url(str(G2_PROFILE)) == "ws://127.0.0.1:9101"
    hub = HubConfig.from_profile(str(G2_PROFILE), ["hub.port=9200"])
    assert hub.port == 9200 and hub.recording.dir and hub.tokens is None
    assert profile.hub_url(str(G2_PROFILE), ["hub.port=9200"]) == "ws://127.0.0.1:9200"


def test_unknown_keys_are_rejected_in_every_section():
    for cls in (TriggerConfig, ConsoleConfig):
        with pytest.raises(ValueError, match="unknown keys"):
            cls.from_dict({"threshold": 1})
    with pytest.raises(ValueError, match="unknown keys"):
        CognitionSys2Config.from_dict({"api_key": "secret"})
    with pytest.raises(ValueError, match="gate"):
        TriggerConfig.from_dict({"gate": "qwen"})


def test_hub_tokens_are_optional_off_loopback(caplog):
    StreamServer(Stream(), "0.0.0.0", 0)  # a development network: allowed, with a warning
    assert "without tokens" in caplog.text
    StreamServer(Stream(), "0.0.0.0", 0, tokens={"secret": ["operator"]})
    StreamServer(Stream(), "127.0.0.1", 0)
    assert HubConfig.from_dict({"host": "0.0.0.0"}).tokens is None
    with pytest.raises(ValueError, match="unknown keys"):
        HubConfig.from_dict({"stream_tokens": {}})
    HubConfig.from_dict({"host": "0.0.0.0", "tokens": {"secret": ["operator"]}})


STATE = [
    {"name": "arm", "dim": 3, "kind": "eef_pose"},
    {"name": "wrench", "dim": 2, "kind": "eef_wrench"},
    {"name": "vel", "dim": 1, "kind": "base_velocity_se2"},
]
ACTION = [{"name": "arm", "start": 0, "end": 3}, {"name": "vel", "start": 3, "end": 4}]
H = 4


def _fake(op, payload):
    if op == "predict":
        head = int(payload["history"][-1]["step"])
        return {
            "request_id": payload["request_id"],
            "chunk": {
                "actions": [{"raw_action": [9.0, 9.0, 9.0, 1.0]}] * H,
                "start_step": head,
                "diagnostics": {},
                "metadata": {},
            },
            "diagnostics": {"progress": 0.3, "aux": {}},
        }
    return {"ok": True}


@pytest.fixture
def env():
    return _env()


def _env(**service_kw):
    s = Stream()
    svc = ControlPipeline(s, image_tap=False, authority=Authority.load(), **service_kw)
    handler = svc.wrap_transport_handler(_fake)
    svc.configure(SimpleNamespace(action_schema=ACTION, policy_action_horizon=H), state_fields=STATE)
    ap = CommandApplier(svc, authority=Authority.load())
    n = iter(range(1, 10**6))

    def predict(step):
        state = [float(step), 1.0, 2.0, 5.0, 6.0, 0.7]
        return handler(
            "predict",
            {"request_id": f"r{step}", "history": [{"step": step, "state": state, "timestamp_ns": 10**18 + step}]},
        )

    def cmd(issuer, kind, **args):
        cid = f"c{next(n)}"
        s.put(
            "control.command",
            s.head_step() or 0,
            Command(id=cid, issuer=issuer, kind=kind, args=args, based_on_step=args.pop("_based", None)),
        )
        ap.handle(s.latest("control.command"))
        return s.latest("control.report").value

    return SimpleNamespace(s=s, svc=svc, ap=ap, predict=predict, cmd=cmd)


def test_hold_returns_current_pose_and_policy_keeps_running(env):
    assert env.predict(10)["chunk"]["actions"][0]["raw_action"] == [9.0, 9.0, 9.0, 1.0]
    assert env.cmd("cognition_sys2", "hold", reason="safety.x").status == "ok"
    out = env.predict(11)
    assert out["request_id"] == "r11" and out["chunk"]["start_step"] == 11 and len(out["chunk"]["actions"]) == H
    assert out["chunk"]["actions"][0]["raw_action"] == [11.0, 1.0, 2.0, 0.0]  # arm = measured, vel = 0
    assert out["diagnostics"]["progress"] == 0.3  # PerAction infers as usual
    assert env.s.latest("policy.output").step == 11
    sent = env.s.latest("control.action").value
    assert (sent.source, sent.selected) == ("hold", "hold")
    assert (
        env.s.latest("control.lane").value.source == "hold"
        and env.s.latest("control.lane").value.issuer == "cognition_sys2"
    )


def test_hold_repeats_latched_pose_until_another_lane_or_session(env):
    """Resending the measurement every frame lets a part under gravity sink further the longer it holds: during a hold
    the latched pose is repeated."""
    env.cmd("cognition_sys2", "hold")
    assert env.predict(11)["chunk"]["actions"][0]["raw_action"] == [11.0, 1.0, 2.0, 0.0]
    assert env.predict(12)["chunk"]["actions"][0]["raw_action"] == [
        11.0,
        1.0,
        2.0,
        0.0,
    ]  # the measurement changed, the command does not follow
    env.cmd("cognition_sys2", "release")
    assert env.predict(13)["chunk"]["actions"][0]["raw_action"][0] == 9.0
    env.cmd("cognition_sys2", "hold")
    assert env.predict(14)["chunk"]["actions"][0]["raw_action"][0] == 14.0  # another lane ran: latched again
    assert env.predict(5)["chunk"]["actions"][0]["raw_action"][0] == 5.0  # a new client session: latched again


def test_a_kind_the_authority_allows_but_control_does_not_execute_is_rejected(env):
    env.ap.authority = env.ap.authority.from_dict({"issuers": {"door": {"priority": 10, "commands": ["hodl"]}}})
    rep = env.cmd("door", "hodl")
    assert rep.status == "rejected" and "unknown command kind" in rep.detail


def test_release_priority_and_goal_change_does_not_stale_hold(env):
    env.predict(20)
    env.cmd("operator", "hold")
    assert "lower priority" in env.cmd("cognition_sys2", "release").detail  # cannot lift the operator's hold
    assert "unknown issuer" in env.cmd("trigger", "release").detail
    env.cmd("operator", "set_goal", text="wipe")  # the goal changed
    assert env.cmd("operator", "release", _based=0).status == "ok"  # control commands get no supersede check
    assert env.predict(21)["chunk"]["actions"][0]["raw_action"][0] == 9.0
    assert env.cmd("cognition_sys2", "release").status == "ok"  # already on PerAction: idempotent


def test_estop_latch(env):
    env.predict(30)
    assert env.cmd("operator", "estop").status == "ok"
    assert "estop latched" in env.cmd("operator", "release").detail
    assert "estop latched" in env.cmd("cognition_sys2", "hold").detail
    assert "may not" in env.cmd("cognition_sys2", "estop_release").detail
    assert env.predict(31)["chunk"]["actions"][0]["raw_action"][0] == 31.0
    assert env.cmd("operator", "estop_release").status == "ok"
    assert env.s.latest("control.lane").value.source == "hold"


def test_hold_without_goal_runs_policy_but_executes_hold():
    env = _env(hold_without_goal=True)
    out = env.predict(10)
    assert out["chunk"]["actions"][0]["raw_action"] == [10.0, 1.0, 2.0, 0.0]  # no goal: the measured pose, velocity 0
    assert out["diagnostics"]["progress"] == 0.3 and env.s.latest("policy.output").step == 10  # inference as usual
    sent = env.s.latest("control.action").value
    assert (sent.source, sent.selected) == ("hold", "policy")
    assert env.cmd("operator", "set_goal", instruction="wipe").status == "ok"
    assert env.predict(11)["chunk"]["actions"][0]["raw_action"] == [9.0, 9.0, 9.0, 1.0]
    assert env.cmd("operator", "clear_goal").status == "ok"
    assert env.predict(12)["chunk"]["actions"][0]["raw_action"] == [12.0, 1.0, 2.0, 0.0]


def test_hold_without_goal_requires_codec():
    svc = ControlPipeline(Stream(), image_tap=False, hold_without_goal=True)
    with pytest.raises(ValueError):
        svc.configure(SimpleNamespace(action_schema=ACTION, policy_action_horizon=H), state_fields=None)


def test_active_parts_release_only_the_skill_body_part():
    """free: navigation moves only the base, manipulation keeps the base still."""
    state = [
        {"name": "arm", "dim": 2, "kind": "eef_pose"},
        {"name": "waist", "dim": 1, "kind": "eef_pose"},
        {"name": "wheels", "dim": 1, "kind": "base_velocity_se2"},
    ]
    action = [
        {"name": "arm", "start": 0, "end": 2},
        {"name": "waist", "start": 2, "end": 3},
        {"name": "wheels", "start": 3, "end": 4},
    ]
    s = Stream()
    svc = ControlPipeline(
        s, image_tap=False, authority=Authority.load(), active_parts={"go": ("wheels",), "pick": ("arm",)}
    )
    handler = svc.wrap_transport_handler(_fake)
    svc.configure(SimpleNamespace(action_schema=action, policy_action_horizon=H), state_fields=state)
    ap = CommandApplier(svc, authority=Authority.load())

    def predict(step, arm_x):
        return handler(
            "predict",
            {
                "request_id": f"r{step}",
                "history": [{"step": step, "state": [arm_x, 1.0, 2.0, 5.0], "timestamp_ns": 10**18 + step}],
            },
        )["chunk"]["actions"][0]["raw_action"]

    def goal(text, n):
        s.put("control.command", 0, Command(id=f"g{n}", issuer="operator", kind="set_goal", args={"instruction": text}))
        ap.handle(s.latest("control.command"))

    goal("go", 1)
    assert predict(10, 0.5) == [0.5, 1.0, 2.0, 1.0]  # arms / torso = the latched measurement, base = PerAction
    assert predict(11, 0.7) == [0.5, 1.0, 2.0, 1.0]  # locked at the goal's start even when the measurement drifts
    goal("pick", 2)
    assert predict(12, 0.7) == [9.0, 9.0, 2.0, 0.0]  # arms = PerAction, torso latched, base velocity 0
    goal("other", 3)
    assert predict(13, 0.7) == [9.0, 9.0, 9.0, 1.0]  # no active configured: unchanged
    with pytest.raises(ValueError):
        ControlPipeline(Stream(), image_tap=False, active_parts={"go": ("wheels",)}).configure(
            SimpleNamespace(action_schema=action, policy_action_horizon=H), state_fields=None
        )


def test_hold_keeps_the_base_pose_at_its_measurement():
    """The latched pose holds the arm; the base pose (``layout.base.pose``) follows the measurement, so hold never
    drives the base back to the latch point."""
    state = [{"name": "arm", "dim": 1, "kind": "eef_pose"}, {"name": "odom", "dim": 1, "kind": "pose"}]
    action = [{"name": "arm", "start": 0, "end": 1}, {"name": "odom", "start": 1, "end": 2}]
    s = Stream()
    svc = ControlPipeline(s, image_tap=False, authority=Authority.load(), hold_without_goal=True, base_pose="odom")
    handler = svc.wrap_transport_handler(_fake)
    svc.configure(SimpleNamespace(action_schema=action, policy_action_horizon=H), state_fields=state)

    def raw(step, x):
        return handler(
            "predict",
            {"request_id": f"r{step}", "history": [{"step": step, "state": [x, x], "timestamp_ns": 10**18 + step}]},
        )["chunk"]["actions"][0]["raw_action"]

    assert raw(1, 1.0) == [1.0, 1.0]
    assert raw(2, 2.0) == [1.0, 2.0]  # arm latched, base pose = this measurement


def test_hold_rejected_without_codec():
    s = Stream()
    svc = ControlPipeline(s, image_tap=False)
    svc.wrap_transport_handler(_fake)
    svc.configure(SimpleNamespace(action_schema=ACTION, policy_action_horizon=H), state_fields=None)
    ap = CommandApplier(svc, authority=Authority.load())
    s.put("control.command", 0, Command(id="h", issuer="operator", kind="hold"))
    ap.handle(s.latest("control.command"))
    assert "unknown lane" in s.latest("control.report").value.detail


def test_state_fields_that_give_no_hold_lane_are_refused():
    """A layout whose action fields have no state field of the same name would leave estop without a hold lane."""
    svc = ControlPipeline(Stream(), image_tap=False)
    with pytest.raises(ValueError, match="hold lane"):
        svc.configure(SimpleNamespace(action_schema=ACTION, policy_action_horizon=H), state_fields=STATE[:1])


def test_hold_never_falls_back_to_policy_on_bad_state(env):
    env.cmd("operator", "hold")
    with pytest.raises(ValueError, match="state dim"):
        env.svc.wrap_transport_handler(_fake)(
            "predict",
            {"request_id": "bad", "history": [{"step": 50, "state": [1.0, 2.0], "timestamp_ns": 10**18 + 50}]},
        )


def test_policy_history_drops_held_frames_but_keeps_current():
    from apexio.control.pipeline import policy_history

    s = Stream()
    for step, source in ((1, "policy"), (2, "hold"), (3, "prepare"), (4, "hold")):
        s.put("obs.state", step, ObsState(np.zeros(2), source=source))
    frames = [{"step": k} for k in (1, 2, 3, 4)]
    assert [f["step"] for f in policy_history(s, frames)] == [1, 3, 4]
    assert policy_history(Stream(), frames) == frames  # no obs.state: handed to PerAction unchanged
