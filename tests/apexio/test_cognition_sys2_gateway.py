"""Cognition-Sys2 gateway protocol tests: GatewayDecider, ShadowDecider, lease lifecycle, ledger, and
gateway config."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

import pytest
from conftest import input_event, make_jpeg

from apexio.cognition_sys2.config import CognitionSys2Config
from apexio.cognition_sys2.decider import SYSTEM_PROMPT, Decision
from apexio.cognition_sys2.gateway import (
    TOOL_RULES,
    DecisionAuditLedger,
    GatewayDecider,
    ShadowDecider,
    build_gateway_prompt,
)
from apexio.cognition_sys2.supervisor import CognitionSys2Supervisor
from apexio.stream import Command, Event, ObsImage, TaskRecord
from apexio.wire._websocket import open_connection

TOKEN = "test-token"
SKILLS = {"wipe": "wipe the table", "home": "go home"}


def until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


class GatewayClient:
    """The plugin's side of the protocol, scripted."""

    def __init__(self, port, token=TOKEN, version=1, client_id="test"):
        self.conn = open_connection(f"ws://127.0.0.1:{port}", open_timeout=5)
        self.conn.send(json.dumps({"op": "hello", "version": version, "token": token, "client_id": client_id}))
        self.first = json.loads(self.conn.recv(timeout=5))
        self.ids, self.pushed = 0, []

    def recv(self, op, timeout=5.0):
        for i, msg in enumerate(self.pushed):
            if msg["op"] == op:
                return self.pushed.pop(i)
        deadline = time.monotonic() + timeout
        while True:
            msg = json.loads(self.conn.recv(timeout=max(0.01, deadline - time.monotonic())))
            if msg["op"] == op:
                return msg
            self.pushed.append(msg)

    def call(self, op, **kw):
        self.ids += 1
        self.conn.send(json.dumps({"op": op, "id": self.ids, **kw}))
        reply = self.recv("reply", timeout=15)
        assert reply["id"] == self.ids
        return reply

    def decide(self, wake_id, action, skill="", task="", message="", review_after_s=0):
        return self.call(
            "decide",
            wake_id=wake_id,
            decision={
                "action": action,
                "skill": skill,
                "task": task,
                "message": message,
                "review_after_s": review_after_s,
            },
        )

    def close(self):
        self.conn.close()


def start(env, decider, skills=None):
    skills = SKILLS if skills is None else skills
    env.s.put("obs.image.head", 0, ObsImage("head", make_jpeg(1), (24, 32, 3)))
    session = CognitionSys2Supervisor(env.s, decider, skills)
    (decider.external if isinstance(decider, ShadowDecider) else decider).bind(session).start()
    env.applier.start()
    return session.start()


@pytest.fixture
def body(env, tmp_path):
    gateway = GatewayDecider(
        env.s, token=TOKEN, port=0, decision_timeout_s=10, ledger=DecisionAuditLedger(str(tmp_path))
    )
    session = start(env, gateway)
    yield SimpleNamespace(env=env, gateway=gateway, session=session, port=gateway.port, ledger=tmp_path)
    gateway.close()
    session.close()


def ledger(path):
    with open(os.path.join(path, "ledger.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def says(env):
    return [e.value.text for e in env.s.channel("system.event").slice_steps(0, 1 << 62) if e.value.kind == "say"]


def test_external_cognition_sys2_starts_a_task_and_decide_is_idempotent(body):
    client = GatewayClient(body.port)
    try:
        assert client.first["op"] == "welcome" and client.first["mode"] == "external"
        assert TOOL_RULES in client.first["prompt"] and client.first["status"]["skills"] == SKILLS
        input_event(body.env.s, "clean", utterance="clean the table")
        wake = client.recv("wake")
        assert not wake["redelivery"] and wake["context"]["event"]["kind"] == "user_input"
        assert any(p["type"] == "image_url" for p in wake["pictures"])
        reply = client.decide(wake["wake_id"], "set_goal", "wipe", "clean the table", "starting to wipe the table")
        assert reply["ok"] and reply["result"]["status"] == "applied"
        assert reply["result"]["decision"]["skill"] == "wipe"
        until(lambda: body.env.service.goal.text == "wipe the table")
        until(lambda: body.session.task and body.session.task.status == "active")
        assert body.session.task.text == "clean the table"
        again = client.decide(wake["wake_id"], "complete")
        assert again["ok"] and again["result"]["duplicate"] and again["result"]["status"] == "applied"
        assert [c.value.kind for c in body.env.s.channel("control.command").slice_steps(0, 1 << 62)].count(
            "set_goal"
        ) == 1
        kinds = [line["kind"] for line in ledger(body.ledger)]
        assert kinds[:3] == ["lease", "wake", "decision"]
        assert os.listdir(os.path.join(body.ledger, "wakes", wake["wake_id"]))
    finally:
        client.close()


def test_rejected_and_invalid_decisions_keep_the_wake_open(body):
    client = GatewayClient(body.port)
    try:
        input_event(body.env.s, "clean", utterance="clean")
        wake = client.recv("wake")
        bad = client.decide(wake["wake_id"], "set_goal", "invented", "clean")
        assert not bad["ok"] and bad["error"]["code"] == "rejected" and "unknown skill" in bad["error"]["message"]
        malformed = client.call("decide", wake_id=wake["wake_id"], decision={"action": "teleport"})
        assert malformed["error"]["code"] == "invalid_decision"
        assert client.call("status")["result"]["open_wake_id"] == wake["wake_id"]
        assert client.decide(wake["wake_id"], "set_goal", "wipe", "clean")["result"]["status"] == "applied"
        assert client.decide("nope", "continue")["error"]["code"] == "no_such_wake"
    finally:
        client.close()


@pytest.mark.parametrize("token,version,code", [("wrong", 1, "unauthorized"), (TOKEN, 2, "version")])
def test_hello_is_checked(body, token, version, code):
    client = GatewayClient(body.port, token=token, version=version)
    assert client.first == {"op": "error", "code": code, "message": client.first["message"]}


def test_without_a_token_any_client_gets_the_lease(env):
    gateway = GatewayDecider(env.s, port=0)
    session = start(env, gateway)
    try:
        holder = GatewayClient(gateway.port, token="")
        assert holder.first["op"] == "welcome"
        holder.close()
    finally:
        gateway.close()
        session.close()


def test_one_lease_and_redelivery_to_the_next_holder(body):
    input_event(body.env.s, "clean", utterance="clean")
    until(lambda: body.gateway.open is not None)
    first = GatewayClient(body.port)
    try:
        wake = first.recv("wake")
        assert wake["redelivery"]
        assert GatewayClient(body.port).first["code"] == "busy"
    finally:
        first.close()
    until(lambda: body.gateway.holder is None)
    second = GatewayClient(body.port)
    try:
        again = second.recv("wake")
        assert again["wake_id"] == wake["wake_id"] and again["redelivery"]
        assert second.decide(wake["wake_id"], "reply", message="here")["result"]["status"] == "applied"
    finally:
        second.close()


def test_operator_hold_cancels_the_open_wake(body):
    client = GatewayClient(body.port)
    try:
        input_event(body.env.s, "clean", utterance="clean")
        client.decide(client.recv("wake")["wake_id"], "set_goal", "wipe", "clean")
        until(lambda: body.session.task and body.session.task.status == "active" and body.session.command is None)
        body.env.s.put("system.event", 1, Event("look", "review", 1, payload={"reason": "surprise", "signal": "state"}))
        wake = client.recv("wake")
        body.env.s.put("control.command", 1, Command("op-hold", "operator", "hold"))
        cancelled = client.recv("wake_cancelled")
        assert cancelled == {"op": "wake_cancelled", "wake_id": wake["wake_id"], "reason": "state_changed"}
        assert client.decide(wake["wake_id"], "resume")["error"]["code"] == "no_such_wake"
        assert body.env.service.mux.source == "hold" and body.env.service.mux.issuer == "operator"
    finally:
        client.close()


def test_no_client_times_out_and_the_session_looks_again(env):
    gateway = GatewayDecider(env.s, token=TOKEN, port=0, decision_timeout_s=0.3)
    session = start(env, gateway)
    try:
        input_event(env.s, "clean", utterance="clean")
        until(lambda: session.retry_due)  # set last in the session's failure path
        assert session.errors == 1 and gateway.timeouts == 1 and "Decision failed: DecisionTimeoutError" in says(env)
        assert env.s.latest("control.command") is None
    finally:
        gateway.close()
        session.close()


def test_hold_on_lease_loss(env):
    gateway = GatewayDecider(env.s, token=TOKEN, port=0, on_lease_loss="hold")
    session = start(env, gateway)
    client = GatewayClient(gateway.port)
    try:
        input_event(env.s, "clean", utterance="clean")
        client.decide(client.recv("wake")["wake_id"], "set_goal", "wipe", "clean")
        until(lambda: session.task and session.task.status == "active" and session.command is None)
        assert env.service.mux.source == "policy"
        client.close()
        until(lambda: env.service.mux.source == "hold")
        assert env.service.mux.issuer == "cognition_sys2"
    finally:
        gateway.close()
        session.close()


def test_shadow_cognition_sys2_records_but_never_executes(env, tmp_path):
    external = GatewayDecider(env.s, token=TOKEN, port=0, ledger=DecisionAuditLedger(str(tmp_path)), shadow=True)
    shadow = ShadowDecider(lambda *_: Decision("set_goal", "wipe", "clean"), external)
    session = start(env, shadow)
    client = GatewayClient(external.port)
    try:
        assert client.first["mode"] == "shadow"
        input_event(env.s, "clean", utterance="clean")
        wake = client.recv("wake")
        reply = client.decide(wake["wake_id"], "set_goal", "home", "clean")
        assert reply["result"]["status"] == "shadow"
        until(lambda: env.service.goal.text == "wipe the table")  # the oneshot decision drives
        until(lambda: any(line["kind"] == "oneshot" for line in ledger(tmp_path)))
        lines = {line["kind"]: line for line in ledger(tmp_path)}
        assert lines["oneshot"]["wake_id"] == wake["wake_id"] and lines["oneshot"]["decision"]["skill"] == "wipe"
        assert lines["decision"]["status"] == "shadow" and lines["decision"]["decision"]["skill"] == "home"
        assert [
            c.value.args.get("instruction")
            for c in env.s.channel("control.command").slice_steps(0, 1 << 62)
            if c.value.kind == "set_goal"
        ] == ["wipe the table"]
    finally:
        client.close()
        external.close()
        session.close()


def test_status_observe_and_instruct(body):
    client = GatewayClient(body.port)
    try:
        status = client.call("status")["result"]
        assert status["mode"] == "external" and status["task"] is None and "recent" not in status
        parts = client.call("observe", cams=["head"])["result"]["parts"]
        assert parts[0]["text"].startswith("Camera head") and parts[1]["type"] == "image_url"
        assert client.call("observe", cams=["wrist"])["result"]["parts"] == []
        assert client.call("instruct", text="  ")["error"]["code"] == "invalid_text"
        assert client.call("instruct", text="clear")["error"]["code"] == "invalid_text"
        event_id = client.call("instruct", text="put the cup away")["result"]["event_id"]
        wake = client.recv("wake")
        assert wake["context"]["event"]["kind"] == "user_input"
        assert wake["context"]["event"]["facts"]["utterance"] == "put the cup away"
        assert event_id in [e.value.id for e in body.env.s.channel("system.event").slice_steps(0, 1 << 62)]
    finally:
        client.close()


def test_precheck_matches_what_apply_refuses(env):
    session = CognitionSys2Supervisor(env.s, lambda *_: Decision("reply"), SKILLS)
    try:
        assert session.precheck(Decision("set_goal", "invented"), "review") == "unknown skill: invented"
        assert session.precheck(Decision("complete"), "review") == "action needs a live task"
        assert session.precheck(Decision("set_goal", "wipe"), "review") == "action needs a live task"
        assert session.precheck(Decision("set_goal", "wipe", "clean"), "user_input") is None
        assert session.precheck(Decision("set_goal", ""), "review") is None  # apply turns it into continue
        session.task = TaskRecord("t", "clean")
        assert session.precheck(Decision("complete"), "review") is None
    finally:
        session.close()


def test_prompt_replaces_the_json_output_format():
    assert "\n\nOutput one JSON object" in SYSTEM_PROMPT
    text = build_gateway_prompt("Site: the sink leaks.")
    assert "Output one JSON object" not in text and text.endswith(TOOL_RULES) and "Site: the sink leaks." in text


def test_config_checks_the_mode_and_gateway_settings():
    assert CognitionSys2Config.from_dict({}).mode == "oneshot"
    for bad in (
        {"mode": "dsh"},
        {"mind": "external"},
        {"gateway": {"on_lease_loss": "stop"}},
        {"gateway": {"decision_timeout_s": 0}},
        {"gateway": "bad"},
    ):
        with pytest.raises(ValueError):
            CognitionSys2Config.from_dict(bad)
