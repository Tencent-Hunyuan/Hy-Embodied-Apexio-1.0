"""Trigger Router (mode-based routing): where operator / platform task text goes.

* ``passthrough`` (Cognition-Sys2 off): single-step instruction -> ``Command(set_goal, issuer)`` straight to PerAction /
  Cognition-Sys1;
* ``event`` (Cognition-Sys2 on): long-horizon cognitive input -> ``Event(user_input)`` for Cognition-Sys2;
* an empty string / ``null`` / ``none`` etc. are always interpreted as "clear the goal" -> ``Command(clear_goal)``
  (the same in both modes).

It lives at the foundation layer (``apexio.routing``), so console, control and gateway can share it without importing
each other. ``route`` builds the decision without writing to the stream; ``submit`` builds and writes it to
``control.command`` / ``system.event``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from apexio.stream.types import Command, Event

__all__ = ["CLEAR_WORDS", "RouteDecision", "TASK_MODES", "TaskRouter", "is_clear"]

TASK_MODES = ("passthrough", "event")
CLEAR_WORDS = frozenset({"", "null", "none", "nil", "clear"})


def is_clear(text: str | None) -> bool:
    return ("" if text is None else str(text)).strip().strip("\"'`").lower() in CLEAR_WORDS


@dataclass(frozen=True)
class RouteDecision:
    via: str  # "control.command" | "system.event"
    item: Command | Event

    @property
    def kind(self) -> str:
        return self.item.kind


class TaskRouter:
    def __init__(self, *, task_mode: str = "passthrough", issuer: str = "operator") -> None:
        if task_mode not in TASK_MODES:
            raise ValueError(f"task_mode must be one of {TASK_MODES}, got {task_mode!r}")
        self.task_mode = task_mode
        self.issuer = issuer

    def route(self, text: str | None, step: int, *, source: str = "") -> RouteDecision:
        raw = "" if text is None else str(text)
        reason = source or self.issuer
        if is_clear(raw):
            return RouteDecision(
                "control.command",
                Command(
                    id=uuid.uuid4().hex,
                    issuer=self.issuer,
                    kind="clear_goal",
                    args={"reason": reason},
                    based_on_step=step,
                ),
            )
        if self.task_mode == "event":
            payload = {"utterance": raw}
            if source:
                payload["source"] = source
            return RouteDecision(
                "system.event",
                Event(
                    id=uuid.uuid4().hex,
                    kind="user_input",
                    step=step,
                    severity=1,
                    payload=payload,
                    text=f'[user_input] Operator says: "{raw}"',
                ),
            )
        return RouteDecision(
            "control.command",
            Command(
                id=uuid.uuid4().hex,
                issuer=self.issuer,
                kind="set_goal",
                args={"instruction": raw, "reason": reason},
                based_on_step=step,
            ),
        )

    def submit(self, stream, text: str | None, step: int, *, source: str = "") -> RouteDecision:
        decision = self.route(text, step, source=source)
        stream.put(decision.via, step, decision.item)
        return decision
