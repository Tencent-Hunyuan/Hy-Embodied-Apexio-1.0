"""Operator input -> ``system.event`` / ``control.command`` on the stream (the console's only write path).

The routing rule is shared with control via ``apexio.routing.TaskRouter``:

* ``passthrough`` -- operator text is taken as the goal directly: ``Command(set_goal, issuer=operator)``;
* ``event``       -- operator text is emitted as ``Event(user_input)`` for Cognition-Sys2.

``null`` / ``none`` / empty strings always route to ``Command(clear_goal)``.
"""

from __future__ import annotations

import uuid

from apexio.console.asr import validate_audio
from apexio.routing import TaskRouter
from apexio.stream.types import Command, Event, TaskRecord


class OperatorBridge:
    MARKS = ("enter", "leave")
    TRIGGER_KEYS = ("state_threshold", "vision_threshold", "observe_vision_margin")
    CONTROL = ("hold", "release", "estop", "estop_release")

    def __init__(self, stream, *, task_mode: str = "passthrough", issuer: str = "operator") -> None:
        self.stream = stream
        self.issuer = issuer
        self._router = TaskRouter(task_mode=task_mode, issuer=issuer)

    def _step(self) -> int:
        try:
            return int(self.stream.head_step() or 0)
        except Exception:
            return 0

    def submit(self, text: str | None) -> dict:
        step = self._step()
        r = self._router.submit(self.stream, text, step)
        out = {"via": r.via, "kind": r.kind, "step": step, "id": r.item.id}
        if isinstance(r.item, Event):
            out["text"] = r.item.text
        elif r.kind == "set_goal":
            out["text"] = r.item.args["instruction"]
        return out

    def submit_audio(self, audio_b64: str, mime: str) -> dict:
        """Send operator speech directly to Cognition-Sys2 without ASR (requires task_mode=event)."""
        if self._router.task_mode != "event":
            raise ValueError("audio input needs task_mode=event")
        mime = validate_audio(audio_b64, mime)
        step = self._step()
        ev = Event(
            id=uuid.uuid4().hex,
            kind="user_input",
            step=step,
            severity=1,
            payload={"utterance": "", "audio": audio_b64, "mime": mime},
            text="[user_input] Operator spoke: see the attached audio",
        )
        self.stream.put("system.event", step, ev)
        return {"via": "system.event", "kind": "user_input", "step": step, "id": ev.id, "audio": True}

    def presence(self, mark: str) -> dict:
        """Operator presence marker (enter / leave) written to ``system.event``."""
        if mark not in self.MARKS:
            raise ValueError(f"unknown mark {mark!r}")
        step = self._step()
        ev = Event(
            id=uuid.uuid4().hex,
            kind="presence",
            step=step,
            severity=0,
            payload={"mark": mark, "issuer": self.issuer},
            text="Operator mark: a person entered" if mark == "enter" else "Operator mark: a person left",
        )
        self.stream.put("system.event", step, ev)
        return {"via": "system.event", "kind": "presence", "mark": mark, "step": step, "id": ev.id}

    def task(self, action: str) -> dict:
        if action not in ("resume", "pause", "cancel"):
            raise ValueError("unknown task action")
        item = self.stream.latest("cognition_sys2.task")
        if item is None or not isinstance(item.value, TaskRecord):
            raise ValueError("no mission")
        step = self._step()
        ev = Event(
            id=uuid.uuid4().hex,
            kind="user_input",
            step=step,
            payload={"task_action": action, "task_id": item.value.id, "issuer": self.issuer},
            text=f"operator requests task {action}",
        )
        self.stream.put("system.event", step, ev)
        return {"via": "system.event", "kind": "user_input", "task_action": action, "step": step}

    def trigger_config(self, cfg: dict) -> dict:
        """Live calibration of trigger thresholds written to ``meta.trigger_config``."""
        new = {}
        for k, v in dict(cfg).items():
            if k not in self.TRIGGER_KEYS:
                raise ValueError(f"unknown trigger setting {k!r}")
            x = float(v)
            if not 0 < x < float("inf"):
                raise ValueError(f"{k} must be a positive number")
            new[k] = x
        item = self.stream.latest("meta.trigger_config")
        merged = {**(item.value if item is not None else {}), **new}
        self.stream.put("meta.trigger_config", self._step(), merged)
        return merged

    def control(self, kind: str) -> dict:
        """Control commands (hold / release / estop / estop_release), issuer=operator."""
        if kind not in self.CONTROL:
            raise ValueError(f"unknown control {kind!r}")
        step = self._step()
        cmd = Command(
            id=uuid.uuid4().hex, issuer=self.issuer, kind=kind, args={"reason": "console"}, based_on_step=step
        )
        self.stream.put("control.command", step, cmd)
        return {"via": "control.command", "kind": kind, "step": step, "cmd_id": cmd.id}
