"""``minimal_loop``: the loop against a scripted control with latency, and through ``PolicyTransport`` against a
scripted policy server: python -m pytest tests/examples"""

import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "clients"))

import minimal_loop as m
import numpy as np
import websockets.sync.server

from apexio.wire.array_codec import packb, unpackb
from apexio.wire.policy import handshake_payload

HORIZON = 10


class Control:
    """A chunk starts at the request's last step; its action ``i`` carries the step it is meant for."""

    def __init__(self, latency_s: float) -> None:
        self.latency_s, self.requests = latency_s, []

    def metadata(self):
        return NS(expected_control_fps=100.0, policy_action_horizon=HORIZON)

    def predict(self, request):
        self.requests.append(request)
        time.sleep(self.latency_s)
        s = request.history[-1].step
        return NS(
            chunk=NS(start_step=s, actions=[{"raw_action": [s + i], "fields": {"x": [s + i]}} for i in range(HORIZON)])
        )


class Robot:
    """Its state is its step; a policy server that adds ``i`` to it marks action ``i`` with the step it is meant for."""

    def __init__(self) -> None:
        self.reads, self.step, self.applied = 0, 0, []

    def read(self):
        self.reads += 1
        if self.reads % 7 == 0:  # no fresh observation this period
            return None
        self.step += 1
        return [float(self.step)], {"head": np.zeros((12, 16, 3), np.uint8)}, time.time_ns()

    def apply(self, fields: dict) -> None:
        self.applied.append((self.step, fields))


def test_executes_the_action_meant_for_each_step_and_reports_it():
    robot, control = Robot(), Control(latency_s=0.035)  # 3.5 steps at 100 Hz
    m.run(robot, control, steps=60)
    assert robot.step == 60
    applied = {step: f["x"][0] for step, f in robot.applied}
    assert all(step == x for step, x in applied.items())  # stale actions skipped, none run late
    assert len(applied) >= 50
    starts = [r.history[-1].step for r in control.requests]
    assert max(np.diff(starts)) <= HORIZON - 4  # asked again while the current chunk still ran
    reported = {}
    for r in control.requests:
        steps = [f.step for f in r.history]
        assert steps == sorted(set(steps))
        assert r.history[-1].images and r.history[-1].executed_action is None
        for f in r.history[:-1]:
            assert not f.images
            reported[f.step] = f.executed_action
    assert all(reported[s] == (float(x),) for s, x in applied.items() if s in reported)
    assert set(range(1, starts[-1])) <= set(reported)  # every step before the last request reached control


def test_policy_transport_speaks_the_policy_protocol():
    seen = []

    def handler(conn):
        for raw in conn:
            msg = unpackb(raw)
            seen.append(msg)
            if msg["type"] == "ping":
                pong = handshake_payload(
                    capabilities=[],
                    action_dim=3,
                    state_dim=1,
                    action_fields=[("arm", 2), ("gripper", 1)],
                    cameras=["head_camera"],
                    image_size=(6, 8),
                    control_fps=100.0,
                )
                conn.send(packb({"type": "pong", **pong}))
            elif msg["type"] == "reset":
                conn.send(packb({"type": "reset_ack"}))
            else:
                s = msg["state"][0]
                conn.send(packb({"type": "action", "actions": [[s + i, 0.0, 1.0] for i in range(msg["count"])]}))

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = websockets.sync.server.serve(handler, "127.0.0.1", port, compression=None, max_size=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        transport = m.PolicyTransport(f"127.0.0.1:{port}", "pick up the cup", chunk=HORIZON)
        assert transport.metadata().cameras == ("head",)
        robot = Robot()
        m.run(robot, transport, steps=30)
        transport.close()
    finally:
        server.shutdown()
    assert [s["type"] for s in seen].count("reset") == 1 and seen[1]["type"] == "reset"
    obs = [s for s in seen if s["type"] == "obs"]
    assert all(o["instruction"] == "pick up the cup" and o["count"] == HORIZON for o in obs)
    assert all(set(o["images"]) == {"head_camera"} and o["images"]["head_camera"].shape == (6, 8, 3) for o in obs)
    assert len(robot.applied) >= 25
    for step, fields in robot.applied:
        assert fields["arm"][0] == step and fields["arm"].shape == (2,) and fields["gripper"].tolist() == [1.0]


def test_without_arguments_it_prints_how_to_run_it():
    import subprocess

    script = Path(m.__file__)
    shown = subprocess.run([sys.executable, str(script), "-h"], capture_output=True, text=True, timeout=60)
    assert shown.returncode == 0 and "minimal_loop.py control CONTROL_HOST:9000" in shown.stdout
    assert subprocess.run([sys.executable, str(script)], capture_output=True, timeout=60).returncode == 2
