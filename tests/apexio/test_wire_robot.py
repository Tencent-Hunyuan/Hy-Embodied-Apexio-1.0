"""The Robot Protocol v2 front end: a real websocket (apexio.wire.robot's client) -> ControlServer -> a fake PerAction.

The control step / timestamp_ns the client puts in an ObservationFrame are kept exactly.

The front end's aux split: the goal version of ``policy.predicted_state``, the frame step of ``policy.vision``'s realized.

Robot Protocol v2 with ``image_format: jpeg``: a request's camera frames travel as JPEG and come back as the arrays they were
(shape, dtype; pixels within JPEG's error), decoded one by one or on the server's thread pool.

ActionCodec: the hold action from the G2 layout of the demo profile."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from conftest import G2_STATE_DIM, control_and_hub, fake_policy_server, free_port, g2_codec

from apexio.control.action_codec import ActionCodec
from apexio.control.pipeline import ControlPipeline
from apexio.control.server import ControlServer
from apexio.stream import Command, Stream
from apexio.wire.robot.client import WebSocketClientTransport
from apexio.wire.robot.image_compression import compress_images_for_wire, decompress_images_from_wire
from apexio.wire.robot.schema import ControlRequest, EventSpec, GoalSpec, ObservationFrame, ServerMetadata

STATE_DIM, HORIZON = 4, 3


class FakeRobotClient:
    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, op, payload):
        self.calls.append((op, payload))
        if op == "predict":
            last = payload["history"][-1]
            base = np.asarray(last["state"], np.float32)
            head = int(last["step"])
            aux = {
                "predicted_state": {
                    "request_step": head,
                    "target_steps": [head + 1, head + 2],
                    "values": np.zeros((2, 3), np.float32),
                },
                "realized_state": {
                    "steps": [f["step"] for f in payload["history"]],
                    "values": np.ones((len(payload["history"]), 3), np.float32),
                },
                "vision": {
                    "step": head,
                    "target_step": head + 5,
                    "realized": {"features": np.ones((4, 2), np.float16), "field_ids": np.arange(4)},
                    "pred": {"features": np.ones((4, 2), np.float16), "field_ids": np.arange(4)},
                },
            }
            return {
                "request_id": payload["request_id"],
                "chunk": {
                    "actions": [{"raw_action": (base + i).tolist()} for i in range(HORIZON)],
                    "start_step": head,
                    "diagnostics": {},
                    "metadata": {},
                },
                "diagnostics": {"progress": 0.5, "aux": aux},
            }
        if op == "inject_event":
            return {"has_action": True, "response_text": "ok", "goal_latched": True}
        return {"ok": True}


@pytest.fixture
def server():
    port = free_port()
    fake = FakeRobotClient()
    transport = ControlServer(host="127.0.0.1", port=port, gil_watchdog=False)
    meta = ServerMetadata(
        capabilities=("predict", "set_goal", "clear_goal", "inject_event"),
        embodiment="fake",
        cameras=("head",),
        action_dim=STATE_DIM,
        history_length=4,
        obs_stride=2,
        num_history_groups=2,
        policy_action_horizon=HORIZON,
        expected_control_fps=15.0,
    )
    threading.Thread(target=lambda: transport.serve(fake, metadata=meta), daemon=True).start()
    client = WebSocketClientTransport(host="127.0.0.1", port=port, connect_timeout_s=10.0)
    yield transport, fake, client
    client.close()


def _request(head_step: int, *, n: int = 4, t0_ns: int = 1_700_000_000_000_000_000, bad=None) -> ControlRequest:
    frames = []
    for k in range(n):
        step = head_step - (n - 1) + k
        frames.append(
            ObservationFrame(
                step=step,
                state=tuple(float(step + j) for j in range(STATE_DIM)),
                images={"head": np.zeros((2, 2, 3), np.uint8)} if k == n - 1 else {},
                timestamp_ns=t0_ns + step * 66_666_667,
            )
        )
    if bad:
        frames = bad(frames)
    return ControlRequest(request_id=f"r{head_step}", history=tuple(frames))


def test_client_step_and_timestamp_are_authoritative(server):
    transport, fake, client = server
    client.set_goal("g1", GoalSpec(language="wipe the table"))
    heads = [30, 31, 33, 34]  # the client missed beats: steps are not contiguous and the server must not fill them
    for h in heads:
        resp = client.predict(_request(h))
        assert resp.chunk.start_step == h
    st = transport.stream
    assert [it.step for it in st.channel("obs.state").slice_steps(0, 10**9)] == heads
    assert [it.step for it in st.channel("policy.output").slice_steps(0, 10**9)] == heads
    last = st.latest("obs.state")
    assert last.value.client_timestamp_ns == 1_700_000_000_000_000_000 + 34 * 66_666_667
    assert abs(last.timestamp_ns - time.time_ns()) < 30e9  # Item.timestamp_ns is control's wall clock
    goal = st.latest("control.goal")
    assert goal.value.text == "wipe the table" and goal.value.goal_id == "g1" and goal.value.epoch == 1
    assert st.latest("policy.output").value.goal_epoch == 1
    sent = [c for c in fake.calls if c[0] == "predict"][-1][1]
    assert [f["step"] for f in sent["history"]] == [31, 32, 33, 34]
    acts = [(it.step, it.value) for it in st.channel("control.action").slice_steps(0, 10**9)]
    assert [s for s, _ in acts] == heads
    a = acts[-1][1]
    assert (a.source, a.selected, a.start_step, a.num_actions, a.goal_epoch) == ("policy", "policy", 34, HORIZON, 1)


def test_aux_is_split_into_streams_and_hidden_from_client(server):
    transport, _, client = server
    client.set_goal("g1", GoalSpec(language="x"))
    resp = client.predict(_request(40))
    assert "aux" not in resp.diagnostics and resp.diagnostics["progress"] == 0.5
    st = transport.stream
    out = st.latest("policy.output").value
    assert out.progress == 0.5 and out.goal_epoch == 1
    assert tuple(out.predicted_state.target_steps) == (41, 42)
    assert tuple(out.realized_state.target_steps) == (37, 38, 39, 40)
    kinds = sorted((it.value.kind, it.value.target_step) for it in st.channel("policy.vision").slice_steps(0, 10**9))
    assert kinds == [("pred", 45), ("realized", 40)]


def _wait(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def _reports(transport, cmd_id):
    return [
        it.value for it in transport.stream.channel("control.report").slice_steps(0, 10**9) if it.value.cmd_id == cmd_id
    ]


def test_applier_executes_cognition_sys2_clear_goal_in_policy(server):
    transport, fake, client = server
    client.set_goal("g1", GoalSpec(language="wipe"))
    client.predict(_request(50))
    epoch = transport.pipeline.goal.epoch
    transport.stream.put(
        "control.command",
        50,
        Command(id="c1", issuer="cognition_sys2", kind="clear_goal", args={"epoch": epoch}, based_on_step=50),
    )
    assert _wait(lambda: _reports(transport, "c1"))
    assert _reports(transport, "c1")[0].status == "ok"
    assert [c for c in fake.calls if c[0] == "clear_goal"]  # actually run by PerAction
    g = transport.stream.latest("control.goal").value
    assert g.text is None and g.epoch == epoch + 1 and g.issuer == "cognition_sys2"


def test_applier_rejects_stale_unauthorized_and_unsupported(server):
    transport, fake, client = server
    client.predict(_request(60))
    client.set_goal("g1", GoalSpec(language="wipe"))  # the goal change lands on step 60

    def put(c):
        return transport.stream.put("control.command", 60, c)

    put(Command(id="stale", issuer="cognition_sys2", kind="clear_goal", args={"epoch": 99}))
    put(Command(id="auth", issuer="trigger", kind="set_goal", args={"instruction": "x"}))
    put(Command(id="unsup", issuer="cognition_sys2", kind="override"))
    put(Command(id="old", issuer="cognition_sys2", kind="clear_goal", based_on_step=10))
    for cid in ("stale", "auth", "unsup", "old"):
        assert _wait(lambda cid=cid: _reports(transport, cid)), cid
        assert _reports(transport, cid)[0].status == "rejected", cid
    assert not [c for c in fake.calls if c[0] == "clear_goal"]
    assert transport.pipeline.goal.text == "wipe"


def test_applier_cognition_sys2_set_goal(server):
    transport, _, client = server
    client.predict(_request(70))
    transport.stream.put(
        "control.command",
        70,
        Command(
            id="sg", issuer="cognition_sys2", kind="set_goal", args={"instruction": "open the drawer"}, based_on_step=70
        ),
    )
    assert _wait(lambda: _reports(transport, "sg"))
    assert _reports(transport, "sg")[0].status == "ok"
    assert transport.pipeline.goal.text == "open the drawer"
    assert transport.stream.latest("control.goal").value.issuer == "cognition_sys2"


def test_applier_operator_bypasses_supersede_but_cognition_sys2_does_not(server):
    transport, _, client = server
    client.predict(_request(90))
    client.set_goal("g1", GoalSpec(language="wipe"))  # the goal change lands on step 90
    transport.stream.put(
        "control.command",
        90,
        Command(id="op", issuer="operator", kind="set_goal", args={"instruction": "a"}, based_on_step=10),
    )
    transport.stream.put(
        "control.command",
        90,
        Command(id="br", issuer="cognition_sys2", kind="set_goal", args={"instruction": "b"}, based_on_step=10),
    )
    for cid in ("op", "br"):
        assert _wait(lambda cid=cid: _reports(transport, cid)), cid
    assert _reports(transport, "op")[0].status == "ok"
    assert _reports(transport, "br")[0].status == "rejected"
    assert transport.pipeline.goal.text == "a"


def test_event_task_mode_routes_client_set_goal_to_cognition_sys2():
    port = free_port()
    fake = FakeRobotClient()
    transport = ControlServer(host="127.0.0.1", port=port, gil_watchdog=False, task_mode="event")
    meta = ServerMetadata(
        capabilities=("predict", "set_goal", "clear_goal"),
        embodiment="fake",
        cameras=("head",),
        action_dim=STATE_DIM,
        history_length=4,
        obs_stride=2,
        num_history_groups=2,
        policy_action_horizon=HORIZON,
        expected_control_fps=15.0,
    )
    threading.Thread(target=lambda: transport.serve(fake, metadata=meta), daemon=True).start()
    client = WebSocketClientTransport(host="127.0.0.1", port=port, connect_timeout_s=10.0)
    try:
        client.predict(_request(20))
        client.set_goal("g1", GoalSpec(language="wipe the table"))
        assert not [c for c in fake.calls if c[0] == "set_goal"]  # not passed straight to PerAction
        ev = transport.stream.latest("system.event").value
        assert ev.kind == "user_input" and ev.payload["utterance"] == "wipe the table"
        assert transport.pipeline.goal.text is None
        client.set_goal("g2", GoalSpec(language=""))  # empty text = clear, still passed straight through
        assert [c for c in fake.calls if c[0] == "clear_goal"]
        client.clear_goal(reason="stop")
        assert len([c for c in fake.calls if c[0] == "clear_goal"]) == 2
    finally:
        client.close()
        transport.close()


def test_image_tap_writes_jpeg_to_stream(server):
    transport, _, client = server
    client.predict(_request(80))
    assert _wait(lambda: transport.stream.has("obs.image.head") and len(transport.stream.channel("obs.image.head")))
    it = transport.stream.latest("obs.image.head")
    assert it.step == 80 and it.value.jpeg[:2] == b"\xff\xd8"


def test_goal_mirror_tracks_clear_and_event(server):
    transport, _, client = server
    client.set_goal("g1", GoalSpec(language="a"))
    client.clear_goal(reason="done")
    assert (
        transport.stream.latest("control.goal").value.text is None
        and transport.stream.latest("control.goal").value.epoch == 2
    )
    ack = client.inject_event(EventSpec(utterance="pick cup", direct_goal=True))
    assert ack.goal_latched
    g = transport.stream.latest("control.goal").value
    assert g.text == "pick cup" and g.epoch == 3


@pytest.mark.parametrize(
    "bad",
    [
        lambda fr: [ObservationFrame(step=f.step, state=f.state, images=f.images, timestamp_ns=0) for f in fr],
        lambda fr: [fr[0], fr[0], *fr[2:]],
        lambda fr: list(reversed(fr)),
        lambda fr: [
            ObservationFrame(step=f.step, state=f.state, images=f.images, timestamp_ns=10**18 - i)
            for i, f in enumerate(fr)
        ],
    ],
)
def test_bad_clock_rejected_before_stream_and_policy(server, bad):
    transport, fake, client = server
    with pytest.raises(RuntimeError, match="step|timestamp_ns"):  # the server's ValueError, as the client reports it
        client.predict(_request(20, bad=bad))
    assert not [c for c in fake.calls if c[0] == "predict"]
    assert not transport.stream.has("obs.state") or len(transport.stream.channel("obs.state")) == 0


# --------------------------------------------------------------------------- #
# obs.frame: every frame the client reported goes into the stream as it is
# --------------------------------------------------------------------------- #


def _frames(transport):
    return [(it.step, it.value) for it in transport.stream.channel("obs.frame").slice_steps(0, 10**9)]


def test_every_history_frame_is_recorded_exactly_once(server):
    transport, _, client = server
    client.predict(_request(30))  # 27..30
    client.predict(_request(32))  # 29..32: 29 / 30 were seen and did not change, only 31 / 32 are new
    fr = _frames(transport)
    assert [s for s, _ in fr] == [27, 28, 29, 30, 31, 32]
    t0 = 1_700_000_000_000_000_000
    for s, v in fr:
        assert v.client_timestamp_ns == t0 + s * 66_666_667  # the client's value
        assert v.state.tolist() == [float(s + j) for j in range(STATE_DIM)]
        assert v.revision == 0 and v.executed is None
    assert dict(fr)[30].request_step == 30 and dict(fr)[31].request_step == 32
    assert dict(fr)[32].cameras == ("head",) and dict(fr)[31].cameras == ()
    meta = transport.stream.latest("diagnostics.trace").value.meta
    assert meta["frames_new"] == 2 and meta["frames_revised"] == 0 and meta["frame_conflicts"] == 0


def test_executed_action_is_recorded_verbatim(server):
    transport, _, client = server
    ex = tuple(float(x) for x in (0.125, -1.5, 3.0, 7.75))
    req = _request(40)
    frames = [
        ObservationFrame(
            step=f.step,
            state=f.state,
            images=f.images,
            timestamp_ns=f.timestamp_ns,
            executed_action=ex if f.step == 39 else None,
        )
        for f in req.history
    ]
    client.predict(ControlRequest(request_id="rx", history=tuple(frames)))
    got = {s: v.executed for s, v in _frames(transport)}
    assert got[39].tolist() == list(ex) and got[40] is None and got[38] is None


def test_latest_frame_revision_and_old_frame_conflict(server):
    transport, _, client = server
    client.predict(_request(50))
    req = _request(50)  # the same head, the client replaced the newest frame
    h = list(req.history)
    h[-1] = ObservationFrame(
        step=50, state=tuple(9.0 for _ in range(STATE_DIM)), images=h[-1].images, timestamp_ns=h[-1].timestamp_ns + 5
    )
    h[-2] = ObservationFrame(
        step=49, state=tuple(8.0 for _ in range(STATE_DIM)), images={}, timestamp_ns=h[-2].timestamp_ns
    )  # a changed past frame: not written back, a conflict is counted
    client.predict(ControlRequest(request_id="rev", history=tuple(h)))
    fr = _frames(transport)
    assert [(s, v.revision) for s, v in fr] == [(47, 0), (48, 0), (49, 0), (50, 0), (50, 1)]
    assert fr[-1][1].state.tolist() == [9.0] * STATE_DIM
    meta = transport.stream.latest("diagnostics.trace").value.meta
    assert meta["frames_revised"] == 1 and meta["frame_conflicts"] == 1


def test_head_regression_is_a_new_session(server):
    transport, _, client = server
    client.predict(_request(100))
    client.predict(_request(5))
    assert [s for s, _ in _frames(transport)][-4:] == [2, 3, 4, 5]


class Fake:
    """``deliver``: the next reply carries the Stage 2 prediction rollout of that earlier request step."""

    def __init__(self, vis_step_lag=0):
        self.lag, self.request_ids, self.deliver = vis_step_lag, {}, None

    def __call__(self, op, payload):
        if op != "predict":
            return {"ok": True}
        head = int(payload["history"][-1]["step"])
        self.request_ids[head] = payload["request_id"]
        vis = {
            "step": head - self.lag,
            "target_step": head - self.lag + 5,
            "realized": {"features": np.ones((4, 2), np.float16), "field_ids": np.arange(4)},
            "pred": {"features": np.ones((4, 2), np.float16), "field_ids": np.arange(4)},
        }
        aux = {"vision": vis}
        if self.deliver is not None:
            s, self.deliver = self.deliver, None
            aux["prediction"] = {
                "request_step": s,
                "request_id": self.request_ids.get(s, "unknown"),
                "predicted_state": {"target_steps": [s + 1, s + 2], "values": np.zeros((2, 3), np.float32)},
                "vision_prediction": {
                    "step": s,
                    "target_step": s + 5,
                    "pred": {"features": np.zeros((4, 2), np.float16), "field_ids": np.arange(4)},
                },
            }
        return {
            "request_id": payload["request_id"],
            "chunk": {"actions": [{"raw_action": [0.0]}], "start_step": head, "diagnostics": {}, "metadata": {}},
            "diagnostics": {"progress": 0.1, "aux": aux},
        }


def _svc(fake):
    s = Stream(realtime_window_s=None)
    svc = ControlPipeline(s, image_tap=False)
    h = svc.wrap_transport_handler(fake)

    def predict(step):
        return h(
            "predict",
            {"request_id": f"r{step}", "history": [{"step": step, "state": [0.0], "timestamp_ns": 10**18 + step}]},
        )

    return s, svc, h, predict


def test_deferred_future_state_keeps_epoch_of_originating_request():
    fake = Fake()
    s, svc, h, predict = _svc(fake)
    h("set_goal", {"goal_id": "g1", "goal": {"language": "wipe"}})
    predict(40)  # inferred with epoch 1, the delayed rollout is on the server
    h("clear_goal", {"goal_id": "g1"})  # the goal changes before the rollout arrives -> epoch 2
    assert svc.goal.epoch == 2
    fake.deliver = 40
    predict(41)
    fut = s.latest("policy.predicted_state")
    assert fut.step == 40 and (fut.value.goal_epoch, fut.value.goal_id) == (1, "g1")  # not the current epoch 2
    pred = s.latest("policy.vision_prediction")
    assert pred.step == 40 and (pred.value.kind, pred.value.target_step) == ("pred", 45)


def test_deferred_future_state_for_unknown_request_is_dropped():
    fake = Fake()
    s, svc, _, predict = _svc(fake)
    predict(10)
    fake.deliver = 999
    predict(11)
    assert s.latest("policy.predicted_state") is None and svc.outputs.unmatched == 1


def test_future_state_map_resets_on_new_session_and_is_bounded():
    _, svc, _, predict = _svc(Fake())
    for st in range(1000, 1000 + svc.outputs.KEEP + 50):
        predict(st)
    assert len(svc.outputs._req_goal) == svc.outputs.KEEP
    predict(3)  # the client restarts
    assert list(svc.outputs._req_goal) == [3]


def test_reply_carries_wall_clock_marks_for_client_latency():
    s, _, _, predict = _svc(Fake())
    t = predict(7)["server_timing"]
    assert 0 < t["recv_ns"] <= t["policy_ns"] <= t["policy_done_ns"]
    assert "recv_ns" not in (s.latest("policy.output").value.chunk.get("server_timing") or {})  # stream unaffected


def test_realized_vision_uses_frame_step_reported_by_policy():
    s, _, _, predict = _svc(Fake(vis_step_lag=2))
    predict(50)
    by_kind = {it.value.kind: it for it in s.channel("policy.vision").slice_steps(0, 10**9)}
    real, pred = by_kind["realized"], by_kind["pred"]
    assert real.step == 50  # the item still lands on the request's step
    assert (real.value.step, real.value.target_step) == (48, 48)
    assert (pred.value.step, pred.value.target_step) == (48, 53)


def test_deferred_prediction_vision_precedes_same_reply_realized_in_trigger():
    """Stage 2 prediction vision arriving with its target step's reply must not sort after that reply's realized."""
    from apexio.trigger.engine import TriggerEngine

    def fake_prediction(op, payload):
        if op != "predict":
            return {"ok": True}
        head = int(payload["history"][-1]["step"])
        aux = {
            "vision": {
                "step": head,
                "target_step": head + 5,
                "realized": {"features": np.ones((4, 2), np.float16), "field_ids": np.arange(4)},
            }
        }
        if head == 5:
            aux["prediction"] = {
                "request_step": 0,
                "request_id": "0:r0",
                "vision": {
                    "step": 0,
                    "target_step": 5,
                    "pred": {"features": -np.ones((4, 2), np.float16), "field_ids": np.arange(4)},
                },
            }
        return {
            "request_id": payload["request_id"],
            "chunk": {"actions": [{"raw_action": [0.0]}], "start_step": head, "diagnostics": {}, "metadata": {}},
            "diagnostics": {"progress": 0.1, "aux": aux},
        }

    s, _, _, predict = _svc(fake_prediction)
    trig = TriggerEngine(s, None)
    try:
        predict(0)
        trig.step()
        predict(5)
        trig.step()
        sig = s.latest("trigger.signal")
        assert sig is not None and sig.step == 5 and sig.value["vision_error"] == pytest.approx(2.0)
    finally:
        trig.close()


def _frame(seed, shape=(48, 64, 3)):
    """A smooth image: JPEG keeps it within a few grey levels."""
    y, x = np.mgrid[: shape[0], : shape[1]]
    planes = [np.clip(seed * 20 + x + y + 30 * c, 0, 255) for c in range(shape[2])]
    return np.stack(planes, axis=-1).astype(np.uint8)


def _payload():
    return {
        "request_id": "r",
        "history": [
            {"step": 1, "state": [0.5, 1.5], "images": {"head": _frame(1), "wrist": _frame(2, (32, 32, 3))}},
            {"step": 2, "state": [0.5, 1.5], "images": {}},  # a frame without images stays as it is
            {"step": 3, "images": _frame(3), "depth_images": _frame(4), "mask": np.ones((4, 4), np.uint8)},
        ],
        "extra": ({"images": {"rgba": _frame(5, (16, 16, 4))}},),
    }


@pytest.mark.parametrize("parallel", [False, True])
def test_frames_round_trip_as_jpeg(parallel):
    sent = _payload()
    wire = compress_images_for_wire(sent)
    first = wire["history"][0]
    assert set(first) == {"step", "state", "jpeg", "shape", "dtype"}  # the images key is replaced
    assert isinstance(first["jpeg"]["head"], bytes) and first["shape"]["head"] == (48, 64, 3)
    assert len(first["jpeg"]["head"]) < sent["history"][0]["images"]["head"].nbytes / 4
    assert wire["history"][1] == sent["history"][1]
    assert wire["history"][2]["depth_images"] is sent["history"][2]["depth_images"]  # depth is never JPEG-coded

    pool = ThreadPoolExecutor(2) if parallel else None
    try:
        back = decompress_images_from_wire(wire, executor=pool)
    finally:
        if pool:
            pool.shutdown()
    for got, want in ((back["history"][0]["images"]["head"], sent["history"][0]["images"]["head"]),
                      (back["history"][0]["images"]["wrist"], sent["history"][0]["images"]["wrist"]),
                      (back["history"][2]["images"], sent["history"][2]["images"])):  # fmt: skip
        assert got.shape == want.shape and got.dtype == np.uint8
        assert np.abs(got.astype(int) - want.astype(int)).max() <= 6
    rgba = back["extra"][0]["images"]["rgba"]
    assert rgba.shape == (16, 16, 4) and (rgba[..., 3] == 255).all()  # alpha is not sent: it comes back opaque
    assert set(back["history"][0]) == {"step", "state", "images"} and back["history"][0]["state"] == [0.5, 1.5]
    np.testing.assert_array_equal(back["history"][2]["mask"], sent["history"][2]["mask"])
    assert isinstance(back["extra"], tuple) and back["request_id"] == "r"


def test_a_broken_jpeg_field_is_an_error():
    wire = compress_images_for_wire({"images": {"head": _frame(1)}})
    with pytest.raises(ValueError, match="shape and dtype maps"):
        decompress_images_from_wire({**wire, "shape": (48, 64, 3)})
    with pytest.raises(TypeError, match="must be bytes"):
        decompress_images_from_wire({"jpeg": "text", "shape": (1, 1, 3), "dtype": "uint8"})


def test_control_takes_jpeg_frames(tmp_path):
    """``control.image_format=jpeg``: the client compresses, the wire server decodes on its pool, the policy server
    still gets frames of its image size (the fake one asserts that)."""
    policy_port = free_port()
    server = fake_policy_server(policy_port)
    try:
        with control_and_hub(policy_port, tmp_path, "control.image_format=jpeg") as ports:
            client = WebSocketClientTransport(host="127.0.0.1", port=ports.wire, connect_timeout_s=10)
            assert client.metadata().wire_image_format == "jpeg"
            images = {c: _frame(i, (40, 64, 3)) for i, c in enumerate(("head", "left_wrist", "right_wrist"))}
            frame = ObservationFrame(step=1, state=tuple([0.0] * G2_STATE_DIM), images=images, timestamp_ns=10**18)
            assert len(client.predict(ControlRequest(request_id="r0", history=(frame,))).chunk.actions) == 15
            client.close()
    finally:
        server.shutdown()


def test_g2_hold_action_from_layout():
    codec = g2_codec(20)
    assert codec.state_dim == 56 and codec.action_dim == 35
    state = np.arange(56, dtype=np.float32)
    a = codec.hold_action(state)
    assert a[0:9].tolist() == state[0:9].tolist()  # l_hand_pose_root
    assert a[9:18].tolist() == state[15:24].tolist()  # r_hand_pose_root (skips l_hand_wrench)
    assert a[18] == state[39] and a[19] == state[40]  # aperture
    assert a[20:29].tolist() == state[41:50].tolist()  # torso_pose_root
    assert not a[29:32].any()  # base_velocity_body = 0
    assert a[32:35].tolist() == state[50:53].tolist()  # base_se2_map
    ch = codec.hold_chunk(state, 123)
    assert ch["start_step"] == 123 and len(ch["actions"]) == 20
    assert ch["actions"][0]["fields"]["r_aperture"] == [40.0]


def test_wire_arrays_roundtrip_float16():
    from apexio.wire.array_codec import packb, unpackb

    x = np.arange(6, dtype=np.float16).reshape(2, 3)
    got = unpackb(packb({"a": x}))["a"]
    assert np.array_equal(got, x) and got.dtype == np.float16


def test_fail_closed():
    sf = [{"name": "a", "dim": 2}, {"name": "b", "dim": 1}]
    with pytest.raises(ValueError, match="no state field"):
        ActionCodec.from_schemas(sf, [{"name": "c", "start": 0, "end": 1}], horizon=4)
    with pytest.raises(ValueError, match="dim"):
        ActionCodec.from_schemas(sf, [{"name": "a", "start": 0, "end": 3}], horizon=4)
    with pytest.raises(ValueError, match="contiguous"):
        ActionCodec.from_schemas(
            sf, [{"name": "a", "start": 0, "end": 2}, {"name": "b", "start": 3, "end": 4}], horizon=4
        )
    c = ActionCodec.from_schemas(sf, [{"name": "b", "start": 0, "end": 1}], horizon=4)
    with pytest.raises(ValueError, match="state dim"):
        c.hold_action([1.0, 2.0])
    assert c.hold_action([1.0, 2.0, 3.0]).tolist() == [3.0]
