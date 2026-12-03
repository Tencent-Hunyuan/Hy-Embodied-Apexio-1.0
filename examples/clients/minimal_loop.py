"""A minimal adapter: a robot client of your own, connected to ``apexio control`` (Robot Protocol v2) or ``apexio-peraction serve core``.

For a robot that already has a client (it reads its sensors and drives its actuators at the control rate). Fill in
``Robot.read`` / ``Robot.apply`` with your client's calls, then:

    python examples/clients/minimal_loop.py control CONTROL_HOST:9000 "the training instruction"   # the whole loop
    python examples/clients/minimal_loop.py policy POLICY_HOST:8848 "the training instruction"     # actions only

One loop for both (docs/protocols/robot.md): it numbers the steps, sends every step since the last request as
``history`` with the action applied at it, executes ``chunk.actions[step - chunk.start_step]`` (skipping the actions
whose step passed while the reply was on the way) and asks for the next chunk while the current one still covers the
request latency.
"""

from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from apexio.wire.policy import PolicyClient, fit_image
from apexio.wire.robot.client import WebSocketClientTransport
from apexio.wire.robot.schema import ControlRequest, GoalSpec, ObservationFrame


class Robot:
    """Your client. Order and units: with ``control``, the profile's ``control.layout`` (grippers in robot units:
    control converts them); with ``policy``, the training data's (grippers in the data's 0 .. 1)."""

    def read(self):
        """``(state, images, stamp_ns)``: the state vector in the server's order, ``{camera: HxWx3 uint8 RGB}`` for the
        metadata's ``cameras``, the capture time in ns. ``None`` without a fresh observation: nothing is sent or applied
        for that period, so the driver must hold on its own (and zero a base's velocity)."""
        raise NotImplementedError

    def apply(self, fields: dict) -> None:
        """One step's action, ``{field: values}`` in the server's action fields."""
        raise NotImplementedError


class PolicyTransport:
    """``apexio-peraction serve core`` behind the two calls ``run`` makes: ``reset`` once, one ``obs`` per request. The policy
    protocol has no ``start_step``: a chunk starts at the step of the observation it was planned on."""

    def __init__(self, url: str, instruction: str, chunk: int = 15) -> None:
        self.client, self.prompt, self.chunk = PolicyClient(url), instruction, chunk
        pong = self.client.handshake()
        layout = pong["layout"]
        self.fields = layout.get("action_fields") or [("action", layout["action_dim"])]
        self.size = pong.get("image_size")
        self.md = SimpleNamespace(
            expected_control_fps=float(pong.get("control_fps") or 15.0),
            policy_action_horizon=chunk,
            cameras=tuple(c.removesuffix("_camera") for c in pong["cameras"]),
            state_schema=tuple(name for name, _ in layout.get("state_fields", ())),
        )
        self.client.send({"type": "reset"})  # a new episode: Cognition-Sys1 reads its first frame

    def metadata(self):
        return self.md

    def predict(self, request):
        frame = request.history[-1]
        images = {f"{k}_camera": fit_image(v, *self.size) if self.size else v for k, v in frame.images.items()}
        obs = {
            "type": "obs",
            "instruction": self.prompt,
            "count": self.chunk,
            "state": list(frame.state),
            "images": images,
        }
        names, cuts = [n for n, _ in self.fields], np.cumsum([int(d) for _, d in self.fields])[:-1]
        actions = [
            {"raw_action": row, "fields": dict(zip(names, np.split(np.asarray(row, np.float32), cuts)))}
            for row in self.client.send(obs)["actions"]
        ]
        return SimpleNamespace(chunk=SimpleNamespace(start_step=frame.step, actions=actions))

    def close(self) -> None:
        self.client.close()


# Not here: camera sync, limits, e-stop, dropping a chunk planned before a stall. The Runner in
# examples/clients/ros/client.py has them; port its pieces when the robot needs them.
def run(robot, client, replan: int | None = None, steps: int | None = None, timeout_s: float = 5.0) -> None:
    md = client.metadata()
    period, replan = 1.0 / md.expected_control_fps, replan or max(1, md.policy_action_horizon // 2)
    pool = ThreadPoolExecutor(1)
    step, frames, chunk, pending, latency = 0, [], None, None, 0.0
    try:
        while steps is None or step < steps:
            t0 = time.monotonic()
            obs = robot.read()
            if obs is None:
                time.sleep(period)
                continue
            step += 1
            state, images, stamp_ns = obs
            frame = {"step": step, "state": tuple(map(float, state)), "timestamp_ns": int(stamp_ns)}
            lead = math.ceil(latency / period) + 1  # the steps a reply takes to arrive, plus one
            # pylint cannot tell that the value is not None here
            if pending is None and (chunk is None or step - chunk[0] >= min(replan, len(chunk[1]) - lead)):
                history = [ObservationFrame(images={}, **f) for f in frames]
                history.append(ObservationFrame(images=images, executed_action=None, **frame))
                request = ControlRequest(request_id=f"r{step}", history=tuple(history))
                pending, frames = (time.monotonic(), pool.submit(client.predict, request)), []
            i = None if chunk is None else step - chunk[0]
            # pylint cannot tell that the value is not None here
            if pending is not None and (pending[1].done() or i is None or i >= len(chunk[1])):
                sent, future = pending
                reply, pending = future.result(timeout=timeout_s), None  # nothing left to run: the driver holds
                if chunk is not None:  # the first reply includes the server's warm-up
                    latency = time.monotonic() - sent
                chunk = reply.chunk.start_step, reply.chunk.actions
                i = step - chunk[0]
            frame["executed_action"] = None
            if i is not None and 0 <= i < len(chunk[1]):
                robot.apply(chunk[1][i]["fields"])
                frame["executed_action"] = tuple(float(x) for x in chunk[1][i]["raw_action"])
            frames.append(frame)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def main(protocol: str, url: str, instruction: str = "") -> None:
    if protocol == "policy":
        client = PolicyTransport(url, instruction)
    elif protocol == "control":
        host, port = url.rsplit(":", 1)
        client = WebSocketClientTransport(host=host, port=int(port), connect_timeout_s=60)
        if instruction:  # or from the console
            client.set_goal("minimal", GoalSpec(language=instruction))
    else:
        sys.exit(f"protocol must be control or policy, got {protocol!r}")
    md = client.metadata()
    print(
        f"{protocol} at {url}: state {list(md.state_schema)}, cameras {list(md.cameras)}, "
        f"{md.policy_action_horizon} actions per chunk at {md.expected_control_fps:g} Hz"
    )
    try:
        run(Robot(), client)
    finally:
        client.close()


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
    main(*sys.argv[1:4])
