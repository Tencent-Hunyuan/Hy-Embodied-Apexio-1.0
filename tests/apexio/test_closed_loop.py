"""The G2 profile in closed loop without a robot: ``apexio control`` and ``apexio hub`` as real processes, a scripted
policy server, and a simulated robot (an ideal base and ideal arms at 15 Hz) on the wire port. Commands go in through
the hub as the cognition_sys2's do.

What a unit test of one lane cannot show: a skill's start pose is reached through the processes and the profile
together (the 11-09 profile had the base under a subfield that never moved it in the plane, and every unit test passed).

The robot runs both ways a client can drive the base while control prepares a pose: ``velocity`` applies the chunk's
``base_velocity_body`` (control closes the loop), ``pose`` is the robotics G2 client's prepare path (the chunk's last
``base_se2_map`` minus the measured pose, as one velocity over the chunk).
"""

import asyncio
import http.server
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import websockets.sync.server
from conftest import G2_BODY, G2_PROFILE, G2_STATE_DIM, control_and_hub, free_port, hub_stream, pack_f16

from apexio.control.config import ControlConfig
from apexio.stream import Command
from apexio.wire.array_codec import packb, unpackb
from apexio.wire.policy import handshake_payload
from apexio.wire.robot.client import WebSocketClientTransport
from apexio.wire.robot.schema import ControlRequest, ObservationFrame

CFG = ControlConfig.from_profile(str(G2_PROFILE))
LAYOUT = CFG.layout
BASE, VEL = LAYOUT.state_offsets["base_se2_map"], LAYOUT.state_offsets["base_velocity_body"]
FPS, EVERY = 15, 5  # control steps per second; the robot asks for a chunk every EVERY steps
IMAGES = {c.name: np.zeros((8, 8, 3), np.uint8) for c in LAYOUT.cameras}


class Policy:
    """A policy server whose every action row commands a base velocity and nothing else: ``self.vx`` forward, or what
    ``self.drive(base pose)`` returns."""

    def __init__(self, drive=None):
        self.vx, self.drive, self.port = 0.0, drive, free_port()
        self.server = websockets.sync.server.serve(
            self._handle, "127.0.0.1", self.port, compression=None, max_size=None
        )
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _handle(self, conn):
        pong = handshake_payload(
            capabilities=["progress"], action_dim=32, state_dim=G2_STATE_DIM, **G2_BODY, image_size=(8, 8)
        )
        for raw in conn:
            msg = unpackb(raw)
            if msg["type"] == "obs":
                velocity = self.drive(msg["state"][BASE]) if self.drive else (self.vx, 0.0, 0.0)
                row = [0.0] * 29 + [float(v) for v in velocity]
                aux = {"tag": msg["aux"]["tag"], "progress": 0.5, "state": pack_f16(np.zeros(G2_STATE_DIM)),
                       "field_ids": [0], "vision_realized": pack_f16(np.ones((1, 4)))}  # fmt: skip
                conn.send(packb({"type": "action", "actions": [row] * msg["count"], "aux": aux}))
            else:
                conn.send(packb({"type": "pong", **pong} if msg["type"] == "ping" else {"type": "reset_ack"}))


class Robot:
    """An ideal G2 on the wire port: each step applies the action planned for it and measures the result."""

    def __init__(self, port, mode, state=None):
        self.client = WebSocketClientTransport(host="127.0.0.1", port=port, connect_timeout_s=10)
        self.client.metadata()
        self.mode, self.step, self.source, self.plan = mode, 0, "", {}
        self.state = np.zeros(G2_STATE_DIM) if state is None else np.array(state, float)
        self.state[BASE] = [0.6, 0.5, 0.4]  # away from every skill pose
        self.t = time.time_ns()

    @property
    def base(self):
        return self.state[BASE].copy()

    def _request(self):
        frame = ObservationFrame(step=self.step, state=tuple(self.state.tolist()), images=IMAGES, timestamp_ns=self.t)
        chunk = self.client.predict(ControlRequest(request_id=f"r{self.step}", history=(frame,))).chunk
        self.source = str(chunk.metadata.get("source") or "policy")
        rows = [np.asarray(a["fields"]["base_velocity_body"], float) for a in chunk.actions]
        if self.source == "prepare" and self.mode == "pose":
            delta = np.asarray(chunk.actions[-1]["fields"]["base_se2_map"], float) - self.state[BASE]
            c, s = math.cos(self.state[BASE][2]), math.sin(self.state[BASE][2])
            body = [c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1], math.remainder(delta[2], math.tau)]
            rows = [np.asarray(body) * FPS / len(chunk.actions)] * len(chunk.actions)
        for k, v in enumerate(rows):
            self.plan[chunk.start_step + k] = v

    def run(self, steps=EVERY, until=None, limit=FPS * 120):
        """``steps`` control steps, or until the lane that answers is ``until`` (seen at a request). 2 ms a step, ~30 x
        real time: control's applier looks at the measured state on its own clock."""
        for _ in range(limit if until else steps):
            if self.step % EVERY == 0:
                self._request()
                if self.source == until:
                    return
            time.sleep(0.002)
            v, pose = self.plan.get(self.step, np.zeros(3)), self.state[BASE]
            c, s = math.cos(pose[2]), math.sin(pose[2])
            pose[:2] += np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]]) / FPS
            pose[2] = math.remainder(pose[2] + v[2] / FPS, math.tau)
            self.state[VEL] = v
            self.step, self.t = self.step + 1, self.t + 10**9 // FPS
        assert not until, f"lane {until} not reached within {limit} steps (base {self.base}, lane {self.source})"


def _off(pose, target):
    """(distance m, |yaw error| rad) of a base pose to a target."""
    return math.hypot(pose[0] - target[0], pose[1] - target[1]), abs(math.remainder(pose[2] - target[2], math.tau))


@pytest.mark.parametrize("mode", ["velocity", "pose"])
def test_g2_skill_from_start_pose_to_end_pose(tmp_path, mode):
    policy = Policy()
    hub = robot = None
    try:
        with control_and_hub(policy.port, tmp_path) as ports:
            robot = Robot(ports.wire, mode)
            hub = hub_stream(
                ports.hub, ["control.report", "control.lane", "control.goal", "control.action", "obs.state"]
            )
            reports, seen = hub.channel("control.report").cursor("start"), []

            def send(cmd_id, kind, **args):
                hub.rpc(
                    "put",
                    ch="control.command",
                    step=robot.step,
                    value=Command(cmd_id, "cognition_sys2", kind, args, ttl_s=5),
                )

            def reported(cmd_id):
                """The statuses reported for a command, once the last of them is final."""
                deadline = time.monotonic() + 5
                while True:
                    seen.extend(r.value for r in reports.poll())
                    mine = [r for r in seen if r.cmd_id == cmd_id]
                    if mine and mine[-1].status != "preparing":
                        return [r.status for r in mine], mine[-1].detail
                    assert time.monotonic() < deadline, f"no final report for {cmd_id}: {mine}"
                    time.sleep(0.02)

            robot.run(2 * EVERY)
            assert robot.source == "hold" and np.allclose(
                robot.base, [0.6, 0.5, 0.4]
            )  # no goal: the policy is not played

            # --- start: control drives the base to the skill's start pose, then the policy takes over
            skill = CFG.skills["navigate_to_sink"]
            start, end = (skill[k]["fields"]["base_se2_map"]["target"] for k in ("start_pose", "end_pose"))
            policy.vx = 0.2
            send("go", "set_goal", instruction=skill["instruction"], skill_id="navigate_to_sink")
            robot.run(until="prepare")
            robot.run(until="policy")
            distance, yaw = _off(robot.base, start)
            assert distance <= 0.05 + 0.2 * EVERY / FPS and yaw <= 0.05, (distance, yaw)  # + the policy's first chunk
            assert reported("go") == (["preparing", "ok"], "initial pose reached; skill started")
            assert hub.latest("control.goal").value.text == skill["instruction"]

            # --- the policy drives: 0.2 m/s forward for 2 s; a wild command is clipped to the profile's limit
            before = robot.base
            robot.run(2 * FPS)
            assert robot.source == "policy" and 0.3 < np.linalg.norm(robot.base[:2] - before[:2]) < 0.5
            policy.vx = 2.0
            robot.run(2 * EVERY)
            assert robot.state[VEL][0] == pytest.approx(LAYOUT.limits["base_velocity_body"][0])

            # --- hold: the base stands
            send("stop", "hold")
            robot.run(until="hold")
            robot.run(EVERY)
            stood = robot.base
            robot.run(FPS)
            assert robot.source == "hold" and np.allclose(robot.base, stood) and not robot.state[VEL].any()
            assert reported("stop") == (["ok"], "")

            # --- finish: control drives to the skill's end pose and holds there
            send("end", "finish", skill_id="navigate_to_sink")
            robot.run(until="prepare")
            robot.run(until="hold")
            distance, yaw = _off(robot.base, end)
            assert distance <= 0.05 and yaw <= 0.05, (distance, yaw)
            assert reported("end") == (["preparing", "ok"], "end pose reached")
            robot.run(FPS)
            assert robot.source == "hold" and _off(robot.base, end)[0] <= 0.05
    finally:
        for c in (hub, robot and robot.client):
            if c:
                c.close()
        policy.server.shutdown()
    assert list((tmp_path / "rec").rglob("control.report*"))  # the hub recorded the run


def _to(target):
    """A stand-in for a navigation skill: turn to the target and drive, then turn to its yaw."""

    def drive(pose):
        dx, dy = target[0] - pose[0], target[1] - pose[1]
        far = math.hypot(dx, dy) > 0.15
        error = math.remainder((math.atan2(dy, dx) if far else target[2]) - pose[2], math.tau)
        return (0.3 * max(0.0, math.cos(error)) if far else 0.0, 0.0, float(np.clip(1.5 * error, -0.5, 0.5)))

    return drive


class Model:
    """An OpenAI-compatible chat endpoint that answers the cognition_sys2's calls by rule: the operator's instruction
    starts the navigation, the arrival ends the task. ``wakes``: the reason of every call."""

    def __init__(self):
        model, self.wakes = self, []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):  # noqa: N802
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                event = json.loads(request["messages"][-1]["content"][0]["text"])["event"]
                reason = event["facts"].get("reason") or event["kind"]
                model.wakes.append(reason)
                decision = {
                    "user_input": {"action": "set_goal", "skill": "navigate_to_sink", "task": "go to the sink"},
                    "arrived": {"action": "complete", "message": "arrived"},
                }.get(reason, {"action": "continue"})
                message = {"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)}
                body = json.dumps({
                    "id": "c", "object": "chat.featuresletion", "created": 0, "model": request["model"],
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }).encode()  # fmt: skip
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_an_instruction_runs_a_skill_through_every_process(tmp_path):
    """control, hub, trigger, cognition-sys2 and console as processes: the operator types an instruction into the
    console, the cognition_sys2's model picks the skill, control prepares it, the policy drives, the measured arrival
    ends it at the skill's end pose, and the model completes the task."""
    from websockets.asyncio.client import connect

    skill = CFG.skills["navigate_to_sink"]
    end = skill["end_pose"]["fields"]["base_se2_map"]["target"]
    policy, model = Policy(_to(end)), Model()
    hub = robot = None
    try:
        with control_and_hub(policy.port, tmp_path) as ports:
            robot = Robot(ports.wire, "velocity")
            # the hub first: trigger / cognition-sys2 / console exit when it does not listen yet
            hub = hub_stream(
                ports.hub,
                [
                    "diagnostics.health",
                    "cognition_sys2.task",
                    "control.goal",
                    "system.event",
                    "control.command",
                    "meta.run.*",
                ],
            )
            console_port = free_port()
            ports.run("trigger")
            ports.run(
                "cognition-sys2",
                "cognition_sys2.model=fake",
                f"cognition_sys2.base_url={model.url}",
                "cognition_sys2.reasoning_effort=",
                APEXIO_COGNITION_SYS2_API_KEY="k",
            )
            ports.run("console", f"console.port={console_port}", "console.speech.tts_enabled=false")

            def wait(what, cond, timeout=20):
                deadline = time.monotonic() + timeout
                while not cond():
                    assert time.monotonic() < deadline, f"timed out: {what}"
                    robot.run(EVERY)  # the robot keeps asking, as a real one does

            def roles():
                return {i.value.role for i in hub.channel("diagnostics.health").slice_steps(-1, 2**62)}

            wait("every process reports health", lambda: {"control", "hub", "trigger", "cognition_sys2"} <= roles())

            async def type_instruction():
                async with connect(f"ws://127.0.0.1:{console_port}/ws", max_size=None, proxy=None) as ws:
                    await ws.send(json.dumps({"op": "input", "req": 1, "text": "go to the sink"}))
                    while True:
                        reply = json.loads(await asyncio.wait_for(ws.recv(), 10))
                        if reply.get("op") == "reply":
                            return reply["result"]

            wait("the console is up", lambda: _listening(console_port))
            runs = ("control", "hub", "trigger", "cognition_sys2", "console")
            wait("every process says what it runs", lambda: all(hub.latest(f"meta.run.{r}") for r in runs))
            assert (
                asyncio.run(type_instruction())["via"] == "system.event"
            )  # the profile routes operator text to the cognition_sys2

            robot.run(until="prepare")  # the model chose the skill: control restores its start pose
            robot.run(until="policy")

            def goal():
                return getattr(hub.latest("control.goal"), "value", None)

            wait("the goal is the skill's", lambda: goal() is not None and goal().text == skill["instruction"])
            robot.run(until="prepare")  # arrived (measured): the cognition_sys2 ends the skill at its end pose
            robot.run(until="hold")

            def task():
                return hub.latest("cognition_sys2.task")

            wait("the task is completed", lambda: task() is not None and task().value.status == "completed")
            wait("the goal is cleared", lambda: goal().text is None)
            distance, yaw = _off(robot.base, end)
            assert distance <= 0.05 and yaw <= 0.05 and robot.source == "hold", (distance, yaw, robot.source)
            assert model.wakes[0] == "user_input" and "arrived" in model.wakes
            kinds = [i.value.kind for i in hub.channel("control.command").slice_steps(-1, 2**62)]
            assert (
                kinds[0] == "set_goal"
                and "finish" in kinds
                and all(
                    i.value.issuer == "cognition_sys2" for i in hub.channel("control.command").slice_steps(-1, 2**62)
                )
            )
    finally:
        for c in (hub, robot and robot.client):
            if c:
                c.close()
        policy.server.shutdown()
        model.server.shutdown()


def _listening(port):
    import socket

    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


@pytest.mark.skipif(
    not os.environ.get("APEXIO_PERACTION_CHECKPOINT"),
    reason="GPU check: APEXIO_PERACTION_CHECKPOINT=<a G2 checkpoint directory>",
)
def test_gpu_the_real_peraction_drives_through_control(tmp_path):
    """``apexio-peraction serve core`` with a real checkpoint (compiled, as deployed) behind control, hub and trigger: a skill is
    prepared, the model's chunks reach the robot within the request deadline, its predictions reach the trigger, hold
    and the end pose work as with the scripted policy."""
    root = Path(__file__).resolve().parents[2]
    from apexio.stream.store import SessionReader

    port = free_port()
    log = open(tmp_path / "peraction.log", "wb")
    serve = _serve_peraction(root, port, log)
    hub = robot = None
    try:
        _wait_listening(serve, port, tmp_path / "peraction.log")
        measured = next(
            iter(SessionReader(root / "tests/apexio/fixtures/g2_recording").iter("obs.state"))
        ).value.state  # a real G2 state
        with control_and_hub(port, tmp_path, ready_s=600) as ports:
            robot = Robot(ports.wire, "velocity", state=measured)
            robot.state[BASE], robot.state[VEL] = [0.6, 0.5, 0.4], 0.0
            hub = hub_stream(
                ports.hub, ["control.report", "control.*", "policy.*", "trigger.signal", "diagnostics.health", "meta.*"]
            )
            ports.run("trigger")
            skill = CFG.skills["navigate_to_sink"]
            end = skill["end_pose"]["fields"]["base_se2_map"]["target"]

            def send(cmd_id, kind, **args):
                hub.rpc(
                    "put",
                    ch="control.command",
                    step=robot.step,
                    value=Command(cmd_id, "cognition_sys2", kind, args, ttl_s=5),
                )

            assert hub.latest("meta.policy_capabilities").value["signals"] == ["progress", "state", "vision"]
            robot.run(2 * EVERY)  # control prepares a skill from a measured state
            assert robot.source == "hold"
            send("go", "set_goal", instruction=skill["instruction"], skill_id="navigate_to_sink")
            robot.run(until="prepare")
            robot.run(until="policy")
            for _ in range(4 * FPS // EVERY):  # 4 s of the model driving, at the robot's own pace
                robot.run(EVERY)
                time.sleep(EVERY / FPS)
            assert robot.source == "policy"
            latency, control = _check_the_model_drove(hub)
            waited, failures = _check_hold_while_stopped(serve, robot, hub)

            send("stop", "hold")
            robot.run(until="hold")
            send("end", "finish", skill_id="navigate_to_sink")
            robot.run(until="prepare")
            robot.run(until="hold")
            distance, yaw = _off(robot.base, end)
            assert distance <= 0.05 and yaw <= 0.05, (distance, yaw)
            assert _health(hub, "trigger")["loop_errors"] == 0
            print(f"\nhold {waited:.1f} s after the server stopped; {failures} requests answered with hold")
            print(
                f"\npolicy latency ms: p50 {latency[len(latency) // 2]:.0f} max {latency[-1]:.0f} over {len(latency)} "
                "requests; "
                f"clipped {control['actions_clipped']}"
            )
    finally:
        for c in (hub, robot and robot.client):
            if c:
                c.close()
        serve.terminate()
        serve.wait(30)
        log.close()


def _serve_peraction(root: Path, port: int, log) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "apexio_peraction.cli",
            "serve",
            "core",
            "--checkpoint-dir",
            os.environ["APEXIO_PERACTION_CHECKPOINT"],
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--num-denoise-steps",
            "10",
        ],  # as the G2 runs start it
        stdout=log,
        stderr=subprocess.STDOUT,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(root / "packages/apexio-peraction"), os.environ["PYTHONPATH"]]),
        },
    )


def _wait_listening(serve: subprocess.Popen, port: int, log_path: Path) -> None:
    deadline = time.monotonic() + 300
    while not _listening(port):
        assert serve.poll() is None, log_path.read_text()[-3000:]
        assert time.monotonic() < deadline, "apexio-peraction serve core did not come up"
        time.sleep(1)


def _health(hub, role):
    recs = [i.value for i in hub.channel("diagnostics.health").slice_steps(-1, 2**62) if i.value.role == role]
    return recs[-1].counters if recs else None


def _check_the_model_drove(hub) -> tuple:
    """The model's chunks while it drove: in time, with predictions for the trigger, within the base's limits;
    returns (sorted latencies, control's health counters)."""
    outputs = [i.value for i in hub.channel("policy.output").slice_steps(-1, 2**62) if i.value.goal_id]
    latency = sorted(o.latency_ms for o in outputs)
    assert len(outputs) >= 8 and latency[len(latency) // 2] < 500 and latency[-1] < 3000, latency
    assert all(o.progress is not None and o.realized_state is not None for o in outputs)
    assert (
        hub.latest("policy.predicted_state") is not None and hub.latest("policy.vision") is not None
    )  # the world rollout
    signals = [i.value for i in hub.channel("trigger.signal").slice_steps(-1, 2**62)]
    assert any("state_error" in f for f in signals) and any("vision_error" in f for f in signals)
    limit = np.asarray(LAYOUT.limits["base_velocity_body"])
    sent = [a["raw_action"][29:32] for o in outputs for a in o.chunk["chunk"]["actions"]]
    assert (np.abs(sent) <= limit + 1e-6).all()
    control = _health(hub, "control")
    assert control["policy_failures"] == 0 and control["mux_fallbacks"] == 0, control
    return latency, control


def _check_hold_while_stopped(serve: subprocess.Popen, robot, hub) -> tuple:
    """The policy server stops answering (SIGSTOP): hold within the request deadline; it comes back: the policy
    again. Returns (seconds to hold, requests answered with hold)."""
    serve.send_signal(signal.SIGSTOP)
    t0 = time.monotonic()
    robot.run(until="hold")
    waited = time.monotonic() - t0
    assert waited < CFG.policy.request_timeout_s + 2, waited
    stood = robot.base
    robot.run(FPS)
    assert robot.source == "hold" and np.allclose(robot.base, stood)
    serve.send_signal(signal.SIGCONT)
    robot.run(until="policy", limit=FPS * 30)
    failures = _health(hub, "control")["policy_failures"]
    assert failures >= 1 and hub.latest("control.lane").value.source == "policy"  # the lane was never changed
    return waited, failures
