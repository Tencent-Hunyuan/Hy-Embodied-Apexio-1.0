"""RemotePolicyDriver against a scripted PerAction socket: reset timing, aux mapping, deferred prediction delivery.

A policy server that hangs, drops the connection or refuses the reconnect: control still answers with hold, then
the policy drives again (ControlPipeline -> ControlRPCDispatcher -> RemotePolicyDriver -> a real websocket server)."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import websockets
import websockets.sync.server
from conftest import G2_BODY, G2_LAYOUT, G2_STATE_DIM, free_port, pack_f16

from apexio.control.pipeline import ControlPipeline
from apexio.control.policy_driver import PolicyUnavailableError, RemotePolicyDriver
from apexio.control.server import ControlRPCDispatcher
from apexio.stream import Stream
from apexio.stream.diagnostics import Tracer
from apexio.wire.array_codec import packb, unpackb
from apexio.wire.policy import CAPABILITIES, fit_image, handshake_payload
from apexio.wire.robot.schema import ControlRequest, GoalSpec, ObservationFrame

PONG = {
    "type": "pong",
    **handshake_payload(capabilities=CAPABILITIES, action_dim=32, state_dim=G2_STATE_DIM, **G2_BODY, image_size=(6, 8)),
}


class FakeConn:
    """Replies like the PerAction server: aux for every obs, the previous obs' prediction rollout on the next reply."""

    def __init__(self):
        self.sent, self._reply, self._prediction = [], None, None
        self.action = [0.0] * 32  # every row of a chunk

    def send(self, data):
        msg = unpackb(data)
        self.sent.append(msg)
        if msg["type"] != "obs":
            self._reply = (
                PONG
                if msg["type"] == "ping"
                else {"type": "prediction_ack"}
                if msg["type"] == "prediction"
                else {"type": "reset_ack"}
            )
            if msg["type"] == "prediction":
                tag = msg["tag"]
                self._prediction = {
                    "tag": tag,
                    "state": pack_f16(np.full((15, G2_STATE_DIM), tag)),
                    "vision": pack_f16(np.zeros((3, 4))),
                }
            elif msg["type"] == "reset":
                self._prediction = None
            return
        tag = msg["aux"]["tag"]
        reply = {
            "type": "action",
            "actions": [self.action] * 15,
            "aux": {
                "tag": tag,
                "progress": 0.25,
                "state": pack_f16(np.full(G2_STATE_DIM, 0.5)),
                "field_ids": [0, 0, 1],
                "vision_realized": pack_f16(np.ones((3, 4))),
                **({"vision_intent": pack_f16(np.full((3, 4), 2.0))} if msg["aux"].get("intent") else {}),
            },
        }
        if self._prediction is not None:
            reply["aux_prediction"] = self._prediction
        if not msg["aux"].get("defer_prediction"):
            self._prediction = {
                "tag": tag,
                "state": pack_f16(np.full((15, G2_STATE_DIM), tag)),
                "vision": pack_f16(np.zeros((3, 4))),
            }
        self._reply = reply

    def recv(self, _timeout=None):
        return packb(self._reply)

    def close(self):
        pass


def _request(step):
    images = {c: np.full((40, 64, 3), step % 251, dtype=np.uint8) for c in ("head", "left_wrist", "right_wrist")}
    return ControlRequest(
        request_id=f"s:{step}",
        history=(ObservationFrame(step=step, state=tuple([0.0] * G2_STATE_DIM), images=images, timestamp_ns=step + 1),),
    )


def test_aux_and_deferred_prediction(monkeypatch):
    conn = FakeConn()
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **k: conn)
    policy = RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT)
    policy.set_goal("g", GoalSpec(language="move to sink"))

    assert policy.capabilities["signals"] == ["progress", "state", "vision"]
    r0 = policy.predict([_request(0)])[0]
    assert [m["type"] for m in conn.sent] == ["ping", "reset", "obs"]
    conn.sent.pop(0)
    assert conn.sent[1]["instruction"] == "move to sink" and conn.sent[1]["aux"] == {"tag": 0, "prediction": True}
    head = conn.sent[1]["images"]["head_camera"]  # fitted to the handshake's image_size
    assert head.shape == (6, 8, 3) and head.dtype == np.uint8
    assert r0.diagnostics["progress"] == 0.25 and len(r0.chunk.actions) == 15
    aux = r0.diagnostics["aux"]
    vis = aux["vision"]
    assert (vis["step"], vis["target_step"]) == (0, 15)
    assert np.allclose(vis["realized"]["features"], 1.0) and "pred" not in vis
    assert "vision_intent" not in aux  # QueryDecoder skipped by default at inference
    assert aux["realized_state"]["values"].shape == (1, G2_STATE_DIM) and "prediction" not in aux

    pred = policy.predict([_request(15)])[0].diagnostics["aux"]["prediction"]  # request 0's rollout, with reply 15
    assert conn.sent[-1]["type"] == "obs" and len(conn.sent) == 3  # same goal: no second reset
    assert (pred["request_step"], pred["request_id"]) == (0, "s:0")
    fut = pred["predicted_state"]
    assert fut["target_steps"] == list(range(1, 16)) and fut["values"].shape == (15, G2_STATE_DIM)
    assert (pred["vision"]["step"], pred["vision"]["target_step"]) == (0, 15) and "vision_prediction" not in pred
    assert np.allclose(pred["vision"]["pred"]["features"], 0.0)  # Stage 2 vision goes to policy.vision

    policy.set_goal("g2", GoalSpec(language="move to home"))
    r30 = policy.predict([_request(30)])[0]
    assert [m["type"] for m in conn.sent[3:]] == ["reset", "obs"]  # new sentence: new episode
    assert "prediction" not in r30.diagnostics["aux"]  # rollout from before the reset dropped


def test_client_restart_with_the_same_sentence_is_a_new_episode(monkeypatch):
    conn = FakeConn()
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **k: conn)
    policy = RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT)
    conn.sent.pop(0)  # the handshake ping
    policy.set_goal("g", GoalSpec(language="move to sink"))
    policy.predict([_request(0)])
    policy.predict([_request(15)])
    policy.set_goal("g", GoalSpec(language="move to sink"))  # the restarted client latches it again
    r = policy.predict([_request(0)])[0]  # its steps count from 0 again
    assert [m["type"] for m in conn.sent] == ["reset", "obs", "obs", "reset", "obs"]
    assert "prediction" not in r.diagnostics["aux"]  # the old session's rollout dropped


def test_latent_vision_prediction_is_opt_in(monkeypatch):
    conn = FakeConn()
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **k: conn)
    with pytest.raises(ValueError, match="prediction rollout"):
        RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT, prediction=False)
    policy = RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT, vision_predictor="intent_decoder")
    conn.sent.pop(0)  # the handshake ping
    aux = policy.predict([_request(0)])[0].diagnostics["aux"]  # no goal: still predicts, prompt ""
    assert conn.sent[1]["instruction"] == "" and np.allclose(aux["vision"]["pred"]["features"], 2.0)
    assert "vision_intent" not in aux
    pred = policy.predict([_request(15)])[0].diagnostics["aux"]["prediction"]
    assert "vision" not in pred and (pred["vision_prediction"]["step"], pred["vision_prediction"]["target_step"]) == (
        0,
        15,
    )


def test_a_server_that_only_returns_actions_drives_the_robot(monkeypatch):
    bare = {
        "type": "pong",
        **handshake_payload(
            capabilities=[], action_dim=32, state_dim=G2_STATE_DIM, gripper_dims=G2_LAYOUT.gripper_action
        ),
    }

    class ActionsOnly(FakeConn):
        def send(self, data):
            msg = unpackb(data)
            self.sent.append(msg)
            self._reply = (
                bare
                if msg["type"] == "ping"
                else {"type": "reset_ack"}
                if msg["type"] == "reset"
                else {"type": "action", "actions": [[0.0] * 32] * msg["count"]}
            )

    conn = ActionsOnly()
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **k: conn)
    policy = RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT)
    assert policy.capabilities["signals"] == [] and not policy.prediction
    policy.warmup()
    response = policy.predict([_request(0)])[0]
    assert len(response.chunk.actions) == 15 and response.diagnostics["aux"] == {}
    assert all("aux" not in m for m in conn.sent if m["type"] == "obs")  # nothing asked that it cannot give
    head = conn.sent[-1]["images"]["head_camera"]
    assert head.shape == (40, 64, 3)  # no image_size: sent as the robot has it


def test_handshake_refuses_a_mismatched_server(monkeypatch):

    swapped = [list(f) for f in G2_BODY["state_fields"]]
    swapped[0][0] = "l_hand_pose"
    wrong = [
        {"cameras": ["head_camera"]},
        {"state_fields": swapped},
        {"state_gripper_dims": [18, 19]},
        {"gripper_dims": []},
        {"control_fps": 30.0},
        {"frame_offsets": [0, 5]},  # the profile's future_steps is 15
    ]  # each item of the body checked
    for pong in (
        {"type": "pong"},  # an old server: no protocol version
        {**PONG, "layout": {"action_dim": 14, "state_dim": G2_STATE_DIM}},
        *(
            {
                "type": "pong",
                **handshake_payload(
                    capabilities=CAPABILITIES, action_dim=32, state_dim=G2_STATE_DIM, **{**G2_BODY, **w}
                ),
            }
            for w in wrong
        ),
    ):
        conn = FakeConn()
        conn_pong = dict(pong)
        monkeypatch.setattr(FakeConn, "recv", lambda self, timeout=None, p=conn_pong: packb(p))
        monkeypatch.setattr("websockets.sync.client.connect", lambda *a, c=conn, **k: c)
        with pytest.raises(ConnectionError):
            RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT)
    # a server that does not report its fields / cameras (third-party, older) is accepted on dims and grippers
    bare = {
        "type": "pong",
        **handshake_payload(
            capabilities=CAPABILITIES, action_dim=32, state_dim=G2_STATE_DIM, gripper_dims=G2_LAYOUT.gripper_action
        ),
    }
    monkeypatch.setattr(FakeConn, "recv", lambda self, timeout=None: packb(bare))
    RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT)


def test_fit_image_crops_to_the_aspect_and_keeps_a_fitted_frame():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (400, 640, 3), dtype=np.uint8)  # G2 head, 16:10 -> 4:3 crops the sides
    out = fit_image(frame, 192, 256)
    assert out.shape == (192, 256, 3) and out.dtype == np.uint8
    assert np.array_equal(fit_image(out, 192, 256), out)  # the server's second resize is the identity
    assert np.array_equal(fit_image(frame[:, 53:586], 192, 256), out)  # = the centered 533 x 400 crop, resized


def test_trigger_signals_follow_capabilities_and_request():
    from apexio.wire.policy import trigger_signals

    full = CAPABILITIES
    assert trigger_signals(full, prediction=True, vision_predictor="intent_decoder") == ["progress", "state", "vision"]
    assert trigger_signals(full, prediction=False, vision_predictor="intent_decoder") == [
        "progress",
        "vision",
    ]  # no rollout
    assert trigger_signals(["state", "vision_realized"], prediction=True, vision_predictor="intent_decoder") == []
    assert trigger_signals(
        ["vision_realized", "vision_prediction", "predicted_state"], prediction=True, vision_predictor="prediction"
    ) == [
        "state",
        "vision",
    ]


def test_velocities_outside_the_limits_are_clipped_and_counted(monkeypatch):
    """The G2 profile bounds the base velocity the policy may command (control.layout.limits)."""

    conn = FakeConn()
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **k: conn)
    policy = RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT)
    svc = ControlPipeline(Stream(), image_tap=False)
    dispatch = svc.wrap_transport_handler(ControlRPCDispatcher(policy).handle)

    def predict(step):
        images = {c.name: np.zeros((8, 8, 3), np.uint8) for c in G2_LAYOUT.cameras}
        return dispatch(
            "predict",
            {
                "request_id": f"r{step}",
                "history": [
                    {"step": step, "state": [0.0] * G2_STATE_DIM, "images": images, "timestamp_ns": 10**18 + step}
                ],
            },
        )

    assert G2_LAYOUT.limits == {"base_velocity_body": (0.5, 0.1, 0.6)}
    conn.action = [0.0] * 29 + [0.4, 0.05, -0.5]  # inside: untouched
    assert predict(1)["chunk"]["actions"][0]["fields"]["base_velocity_body"] == [
        np.float32(x) for x in (0.4, 0.05, -0.5)
    ]
    assert svc.health()["actions_clipped"] == 0
    conn.action = [0.0] * 29 + [2.0, 0.0, -3.0]  # a wild chunk: vx and wz of every row
    out = predict(2)
    assert out["chunk"]["actions"][-1]["fields"]["base_velocity_body"] == [np.float32(x) for x in (0.5, 0.0, -0.6)]
    np.testing.assert_allclose(
        out["chunk"]["actions"][0]["fields"]["base_se2_map"], [0.5 / 15, 0, -0.6 / 15], atol=1e-6
    )
    assert svc.health()["actions_clipped"] == 30


def test_control_and_the_policy_share_one_goal_latch(monkeypatch):
    """An empty set_goal clears both; a clear of a goal that is not the current one changes neither."""

    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **k: FakeConn())
    policy = RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT)
    svc = ControlPipeline(Stream(), image_tap=False)
    dispatch = svc.wrap_transport_handler(ControlRPCDispatcher(policy).handle)

    def latches():
        return (svc.goal.text, policy._goal_text)

    dispatch("set_goal", {"goal_id": "g1", "goal": {"language": "move to sink"}})
    assert latches() == ("move to sink", "move to sink")
    dispatch("clear_goal", {"goal_id": "old", "reason": "stale"})
    assert latches() == ("move to sink", "move to sink")
    dispatch("set_goal", {"goal_id": "g2", "goal": {"language": " "}})
    assert latches() == (None, "")


TIMEOUT = 0.5


class FlakyPolicyServer:
    """``fake_policy_server``'s replies (conftest); ``mode``: ``hang`` (an obs gets no reply), ``drop`` (an obs closes
    the connection), ``busy`` (a ping gets the busy error: the reconnect fails)."""

    def __init__(self):
        self.mode, self.release, self.received = "ok", threading.Event(), []  # received: (connection, type)
        self._n = 0
        port = free_port()
        self.url = f"127.0.0.1:{port}"
        self.server = websockets.sync.server.serve(self._handle, "127.0.0.1", port, compression=None, max_size=None)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _handle(self, conn):
        self._n += 1
        n = self._n
        try:
            for raw in conn:
                msg = unpackb(raw)
                self.received.append((n, msg["type"]))
                if msg["type"] == "ping":
                    reply = (
                        {"type": "error", "code": "busy", "message": "serving another"}
                        if self.mode == "busy"
                        else {
                            "type": "pong",
                            **handshake_payload(
                                capabilities=["progress", "state", "vision_realized"],
                                action_dim=32,
                                state_dim=G2_STATE_DIM,
                                **G2_BODY,
                            ),
                        }
                    )
                elif msg["type"] == "reset":
                    reply = {"type": "reset_ack"}
                elif self.mode == "hang":
                    self.release.wait(10)
                    continue
                elif self.mode == "drop":
                    conn.close()
                    return
                else:
                    reply = {
                        "type": "action",
                        "actions": [[0.0] * 32] * msg["count"],
                        "aux": {
                            "tag": msg["aux"]["tag"],
                            "progress": 0.5,
                            "state": pack_f16(np.zeros(G2_STATE_DIM)),
                            "field_ids": [0, 1],
                            "vision_realized": pack_f16(np.ones((2, 4))),
                        },
                    }
                conn.send(packb(reply))
        except websockets.ConnectionClosed:
            pass

    def close(self):
        self.release.set()
        self.server.shutdown()


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(
        "apexio.control.policy_driver.RECONNECT_EVERY_S", 0.0
    )  # each request reconnects (backoff: own test)
    s = FlakyPolicyServer()
    yield s
    s.close()


def _control(server, *, hold=True):
    policy = RemotePolicyDriver(server.url, G2_LAYOUT, request_timeout_s=TIMEOUT)
    svc = ControlPipeline(Stream(), image_tap=False, tracer=Tracer())
    dispatch = svc.wrap_transport_handler(ControlRPCDispatcher(policy).handle)
    if hold:
        svc.configure(policy.metadata, state_fields=G2_LAYOUT.state_fields)

    def predict(step):
        images = {c.name: np.zeros((8, 8, 3), np.uint8) for c in G2_LAYOUT.cameras}
        return dispatch(
            "predict",
            {
                "request_id": f"r{step}",
                "history": [
                    {"step": step, "state": [0.0] * G2_STATE_DIM, "images": images, "timestamp_ns": 10**18 + step}
                ],
            },
        )

    return policy, svc, predict


def _source(svc):
    sent = svc.stream.latest("control.action").value
    return sent.source, sent.selected


def test_hung_server_gets_hold_and_the_policy_drives_again_once_it_is_back(server):
    policy, svc, predict = _control(server)
    try:
        predict(1)
        assert _source(svc) == ("policy", "policy")
        server.mode = "hang"
        t0 = time.monotonic()
        out = predict(2)
        assert time.monotonic() - t0 < TIMEOUT + 1.5  # the deadline, not the server, ends it
        assert _source(svc) == ("hold", "policy") and out["request_id"] == "r2"
        hold = svc.mux.lanes["hold"].codec.hold_action(np.zeros(G2_STATE_DIM, np.float32))
        assert out["chunk"]["start_step"] == 2 and out["chunk"]["actions"][0]["raw_action"] == hold.tolist()
        assert "TimeoutError" in out["diagnostics"]["policy_error"]
        assert svc.stream.latest("policy.output").step == 1  # nothing written for the failed request
        assert svc.health()["policy_failures"] == 1 and svc.tracer.stats.errors == 1  # the policy.infer span

        server.mode = "busy"  # the reconnect fails: hold again
        predict(3)
        assert _source(svc) == ("hold", "policy") and svc.health()["policy_failures"] == 2

        server.mode = "ok"
        server.release.set()
        predict(4)
        assert _source(svc) == ("policy", "policy") and svc.stream.latest("policy.output").step == 4
        last = max(n for n, _ in server.received)
        assert [t for n, t in server.received if n == last] == ["ping", "reset", "obs"]  # handshake, new episode
    finally:
        policy.close()


def test_dropped_connection_gets_hold_then_reconnects(server):
    policy, svc, predict = _control(server)
    try:
        predict(1)
        server.mode = "drop"
        out = predict(2)
        assert _source(svc) == ("hold", "policy") and "ConnectionClosed" in out["diagnostics"]["policy_error"]
        server.mode = "ok"
        predict(3)
        assert _source(svc) == ("policy", "policy") and svc.health()["policy_failures"] == 1
    finally:
        policy.close()


def test_without_a_hold_lane_the_failure_goes_to_the_robot(server):
    policy, svc, predict = _control(server, hold=False)
    try:
        server.mode = "hang"
        with pytest.raises(PolicyUnavailableError):
            predict(1)
        assert svc.health()["policy_failures"] == 1 and not svc.stream.has("policy.output")
        server.mode = "ok"
        server.release.set()
        predict(2)
        assert _source(svc) == ("policy", "policy")
    finally:
        policy.close()


def test_a_hung_server_is_not_waited_for_again_before_the_reconnect_backoff(server, monkeypatch):
    monkeypatch.setattr("apexio.control.policy_driver.RECONNECT_EVERY_S", 0.6)
    policy, svc, predict = _control(server)
    try:
        predict(1)
        server.mode = "hang"
        predict(2)  # waits out the deadline once
        connections = max(n for n, _ in server.received)
        t0 = time.monotonic()
        out = predict(3)
        assert time.monotonic() - t0 < 0.2 and _source(svc) == ("hold", "policy")  # hold at once, no reconnect
        assert (
            "reconnecting" in out["diagnostics"]["policy_error"] and max(n for n, _ in server.received) == connections
        )
        server.mode = "ok"
        server.release.set()
        time.sleep(0.7)
        predict(4)
        assert _source(svc) == ("policy", "policy") and svc.health()["policy_failures"] == 2
    finally:
        policy.close()


def test_committed_actions_feed_deferred_prediction_rollout(monkeypatch):
    """When ``defer_prediction=True``, ``control`` writes the exact committed chunk to ``control.action`` (including
    ``HoldLane`` during standby with ``hold_without_goal=True``) and sends those committed model actions to Stage 2
    via ``MSG_PREDICTION`` / ``MSG_PREDICTION_ACK``."""
    conn = FakeConn()
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **k: conn)
    policy = RemotePolicyDriver("127.0.0.1:1", G2_LAYOUT, defer_prediction=True)
    svc = ControlPipeline(
        Stream(), image_tap=False, hold_without_goal=True, on_action_committed=policy.commit_prediction
    )
    dispatch = svc.wrap_transport_handler(ControlRPCDispatcher(policy).handle)
    svc.configure(policy.metadata, state_fields=G2_LAYOUT.state_fields)

    def predict(step, state=None):
        images = {c.name: np.zeros((8, 8, 3), np.uint8) for c in G2_LAYOUT.cameras}
        s = [0.0] * G2_STATE_DIM if state is None else list(state)
        return dispatch(
            "predict",
            {
                "request_id": f"r{step}",
                "history": [{"step": step, "state": s, "images": images, "timestamp_ns": step + 1}],
            },
        )

    # Standby (no goal, hold_without_goal=True): policy returns non-zero base velocity, HoldLane overrides to 0
    conn.action = [0.0] * 29 + [0.4, 0.0, 0.2]
    conn.sent.clear()
    predict(10)
    sent_types = [m["type"] for m in conn.sent]
    assert sent_types == ["reset", "obs", "prediction"]
    assert conn.sent[1]["aux"]["defer_prediction"] is True and "intent" not in conn.sent[1]["aux"]
    # The PREDICTION message carries the HoldLane's zero base velocity, not the policy's 0.4
    pred_actions = np.asarray(conn.sent[2]["actions"], dtype=np.float32)
    assert pred_actions.shape == (15, 32)
    np.testing.assert_allclose(pred_actions[:, 29:32], 0.0, atol=1e-6)
    # control.action on the stream carries the committed chunk
    rec = svc.stream.latest("control.action").value
    assert rec.source == "hold" and rec.actions is not None and rec.actions.shape == (15, G2_LAYOUT.action_dim)

    # Next request carries the deferred prediction rollout back
    out2 = predict(25)
    assert out2 is not None and svc.stream.latest("policy.predicted_state").value.request_step == 10
