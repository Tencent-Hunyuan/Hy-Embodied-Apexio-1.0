"""Backend transports for the ROS example client: Robot Protocol v2 (``control``), Policy Protocol v3 (``policy``), and ``hold``."""

from __future__ import annotations

import logging
import time

import messages
import numpy as np
from config import ClientHaltError, server_info

log = logging.getLogger("apexio.ros")


class ControlBackend:
    """``apexio control`` over Robot Protocol v2: ``predict`` with the steps since the last request, chunks with
    ``start_step``."""

    def __init__(self, url: str, instruction: str = "") -> None:
        from apexio.wire.robot.client import WebSocketClientTransport
        from apexio.wire.robot.schema import ControlRequest, GoalSpec, ObservationFrame

        self._frame, self._request, self._goal = ObservationFrame, ControlRequest, GoalSpec
        host, port = url.rsplit(":", 1)
        self.client = WebSocketClientTransport(host=host, port=int(port), connect_timeout_s=60)
        md = self.client.metadata()
        self.state_fields = tuple(md.state_schema)
        self.state_dims: dict = {}  # Robot Protocol v2 names the state fields only; control checks dims
        self.action_dims = {a["name"]: int(a["end"]) - int(a["start"]) for a in md.action_schema}
        self.cameras = tuple(md.cameras)
        self.chunk = int(md.policy_action_horizon)
        self.rate_hz = float(md.expected_control_fps)
        self.timing: dict | None = None  # the latest request's fit and send, as PolicyBackend's
        log.info(
            "control at %s: embodiment %s, state %s, actions %s, cameras %s, %d actions per chunk at %.1f Hz",
            url,
            md.embodiment,
            list(self.state_fields),
            self.action_dims,
            list(self.cameras),
            self.chunk,
            self.rate_hz,
        )
        if instruction:
            self.client.set_goal("ros-client", GoalSpec(language=instruction))

    def set_task(self, text: str) -> None:
        # clear first: control starts a new policy episode only when the goal changes, and a trial repeats its text
        self.client.clear_goal("ros-client", reason="new task")
        self.client.set_goal("ros-client", self._goal(language=text))

    def request(self, step: int, images: dict, history: list) -> tuple:
        frames = [
            self._frame(
                step=f["step"],
                state=tuple(float(x) for x in f["state"]),
                timestamp_ns=f["timestamp_ns"],
                images=images if f["step"] == step else {},
                executed_action=None if f["executed"] is None else tuple(float(x) for x in f["executed"]),
            )
            for f in history
        ]
        sending = time.perf_counter()
        reply = self.client.predict(self._request(request_id=f"ros-{step}", history=tuple(frames)))
        # control fits the images itself, inside `send`
        self.timing = {"fit_ms": 0.0, "send_ms": round((time.perf_counter() - sending) * 1e3, 2)}
        actions = [
            (
                np.asarray(a["raw_action"], dtype=np.float32),
                {k: np.asarray(v, dtype=np.float32) for k, v in a["fields"].items()},
            )
            for a in reply.chunk.actions
        ]
        return int(reply.chunk.start_step), actions

    def close(self) -> None:
        self.client.close()


class PolicyBackend:
    """A policy server over the policy protocol: ``reset`` once, one ``obs`` per request, the chunk starts at its
    step."""

    def __init__(self, url: str, instruction: str, chunk: int) -> None:
        from apexio.wire.policy import PolicyClient, fit_image

        self._fit = fit_image
        self.client = PolicyClient(url)
        pong = self.client.handshake()
        layout = pong["layout"]
        if "state_fields" not in layout or "action_fields" not in layout or "cameras" not in pong:
            raise ClientHaltError(
                f"policy server at {url} reports no state_fields / action_fields / cameras; this client maps "
                "topics by field name"
            )
        self.state_fields = tuple(n for n, _ in layout["state_fields"])
        self.state_dims = {n: int(d) for n, d in layout["state_fields"]}
        self.action_dims = {n: int(d) for n, d in layout["action_fields"]}
        self.cameras = tuple(c.removesuffix("_camera") for c in pong["cameras"])
        self.image_size = pong.get("image_size")
        self.chunk = int(chunk)
        self.rate_hz = float(pong.get("control_fps") or 0.0)
        self.instruction = instruction
        self.timing: dict | None = None  # the stages of the latest request, see `request`
        log.info(
            "policy server at %s: %s, state %s, actions %s, cameras %s",
            url,
            pong.get("embodiment"),
            self.state_dims,
            self.action_dims,
            list(self.cameras),
        )
        self.client.send({"type": "reset"})
        self._reset = False
        self.ready = bool(instruction)  # no instruction: wait for a task from --interact

    def set_task(self, text: str) -> None:
        self.instruction, self._reset, self.ready = text, True, True  # the next request opens a new episode

    def request(self, step: int, images: dict, history: list) -> tuple:
        if self._reset:
            self.client.send({"type": "reset"})
            self._reset = False
        fitting = time.perf_counter()
        if self.image_size:
            images = {k: self._fit(v, *self.image_size) for k, v in images.items()}
        sending = time.perf_counter()
        reply = self.client.send(
            {
                "type": "obs",
                "instruction": self.instruction,
                "count": self.chunk,
                "state": [float(x) for x in history[-1]["state"]],
                "images": {f"{k}_camera": v for k, v in images.items()},
            }
        )
        # This request's own stages, for the record (one request at a time: the runner reads it after the reply).
        # `server` is the reply's per-stage timing, there when the server runs with APEXIO_PERACTION_TIMING=1.
        self.timing = {
            "fit_ms": round((sending - fitting) * 1e3, 2),
            "send_ms": round((time.perf_counter() - sending) * 1e3, 2),
            **({"server": reply["timing"]} if "timing" in reply else {}),
        }
        actions = []
        for row in reply["actions"]:
            raw, fields, start = np.asarray(row, dtype=np.float32), {}, 0
            for name, dim in self.action_dims.items():
                fields[name] = raw[start : start + dim]
                start += dim
            actions.append((raw, fields))
        return step, actions

    def close(self) -> None:
        self.client.close()


class HoldBackend:
    """``--hold``: no server. Every action field takes its same-named state field (a twist: zero), so publishing it
    should leave the robot where it is: the command topics and the driver are tested before a model drives them."""

    def __init__(self, cfg: dict) -> None:
        missing = [n for n, s in cfg["action"].items() if s["type"] not in messages.TWISTS and n not in cfg["state"]]
        if missing:
            raise ClientHaltError(f"--hold needs a same-named state field for every action field but twists: {missing}")
        self.state_fields, self.state_dims, self.cameras = tuple(cfg["state"]), {}, tuple(cfg["cameras"])
        self.action_dims = {n: None for n in cfg["action"]}
        self._twist = {n for n, s in cfg["action"].items() if s["type"] in messages.TWISTS}
        self.chunk, self.rate_hz = 1, 0.0
        log.warning("--hold: publishing the measured state as the command; the robot must not move")

    def request(  # the signature of the other clients
        self, step: int, images: dict, history: list
    ) -> tuple:
        now = history[-1]["fields"]
        fields = {n: np.zeros(3, np.float32) if n in self._twist else now[n] for n in self.action_dims}
        return step, [(np.concatenate(list(fields.values())), fields)]

    def set_task(self, text: str) -> None:
        pass

    def close(self) -> None:
        pass


def build_backend(cfg: dict, hold: bool = False):
    if hold:
        return HoldBackend(cfg)
    if cfg["backend"] == "control":
        backend = ControlBackend(cfg["server"], cfg["instruction"])
    else:
        backend = PolicyBackend(cfg["server"], cfg["instruction"], int(cfg.get("chunk") or 15))
    backend.info = server_info(cfg)
    return backend
