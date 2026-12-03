"""LaneMux: answers "what does the robot get for this request, and from which lane".

* ``select(source, issuer, reason)``: switches the lane and writes one ``LaneRecord`` to the ``control.lane`` channel;
  with ``authority``, a lower-priority issuer cannot override a non-default lane set by a higher-priority issuer
  (e.g. cognition_sys2 cannot release the operator's hold);
* ``sample_with_source(step)``: takes the chunk from the current lane; when there is none it falls back
  (policy -> hold), unregistered lanes are skipped, and it is an error only when none of them has one;
* a fallback affects only this response and does not change ``source``; ``fallbacks`` counts them for
  troubleshooting;
* a lane can be ``register``-ed after construction.

When hold and prepare lack a valid measurement, there is no fallback to the policy action.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from apexio.errors import ControlError
from apexio.stream import LaneRecord, Stream

__all__ = ["ControlLane", "LaneMux", "MuxDeniedError"]

DEFAULT = "policy"


@runtime_checkable
class ControlLane(Protocol):
    """Action source registered on ``LaneMux`` (``HoldLane``, ``PolicyLane``, ``PrepareLane``)."""

    name: str

    def sample(self, step: int) -> dict | None: ...


class MuxDeniedError(ControlError):
    """select was refused (unknown lane / insufficient priority)."""


class LaneMux:
    def __init__(self, stream: Stream, lanes: Mapping[str, ControlLane], *, authority: Any | None = None) -> None:
        if DEFAULT not in lanes:
            raise ValueError(f"default lane {DEFAULT!r} not registered")
        self.stream = stream
        self.lanes: dict[str, ControlLane] = dict(lanes)
        self.authority = authority
        self.source = DEFAULT
        self.issuer, self.reason = "init", "default"
        self.fallbacks = 0
        self._lock = threading.Lock()
        self.current = LaneRecord(source=self.source, issuer=self.issuer, reason=self.reason)
        self.stream.put("control.lane", self._step(), self.current)

    def _step(self) -> int:
        try:
            return int(self.stream.head_step() or 0)
        except Exception:
            return 0

    def register(self, lane: ControlLane) -> None:
        with self._lock:
            self.lanes[lane.name] = lane

    def select(self, source: str, *, issuer: str, reason: str = "", cmd_id: str = "") -> LaneRecord:
        with self._lock:
            if source not in self.lanes:
                raise MuxDeniedError(f"unknown lane {source!r}")
            if (
                self.authority is not None
                and self.source != DEFAULT
                and issuer != self.issuer
                and self.authority.outranks(self.issuer, issuer)
            ):
                raise MuxDeniedError(f"lane {self.source!r} was set by {self.issuer!r}; {issuer!r} is lower priority")
            self.source, self.issuer, self.reason = source, issuer, reason
            self.current = LaneRecord(source=source, issuer=issuer, reason=reason, cmd_id=cmd_id)
            self.stream.put("control.lane", self._step(), self.current)
            return self.current

    def sample_with_source(self, step: int) -> tuple[dict, str, str]:
        selected = self.source
        chunk = self.lanes[selected].sample(step)
        if chunk is not None:
            return chunk, selected, selected
        order = () if selected == "hold" else (("hold",) if selected == "prepare" else (DEFAULT, "hold"))
        for name in order:
            if name == selected or name not in self.lanes:
                continue
            chunk = self.lanes[name].sample(step)
            if chunk is not None:
                self.fallbacks += 1
                return chunk, name, selected
        raise RuntimeError(f"mux lane {selected!r} has no chunk for step {step}")
