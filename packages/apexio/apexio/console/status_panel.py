"""``LiveStatusPanel``: the live state in the sidebar (cameras, task, lane, policy output, telemetry, channel stats).

The timeline of the main view lives in :mod:`apexio.console.timeline_view`; single-step diagnosis uses
``apexio inspect timeline|trace|why``. The panel is read-only; writes go through :mod:`apexio.console.operator_bridge`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class LiveStatusPanel:
    def __init__(self, stream, *, task_mode: str = "passthrough", source: str = "") -> None:
        self.stream = stream
        self.task_mode = task_mode
        self.source = source

    def session(self) -> dict:
        return {"source": self.source, "task_mode": self.task_mode, "head_step": self.stream.head_step()}

    def live_snapshot(self) -> dict:
        task, lane, action = (self.stream.latest(c) for c in ("cognition_sys2.task", "control.lane", "control.action"))
        cb, tele = self.stream.latest("policy.output"), self.stream.latest("diagnostics.telemetry")
        return {
            "cameras": self.cameras(),
            "policy": {
                "present": cb is not None,
                "step": None if cb is None else cb.step,
                "vision_error": self._last_signal("vision_error"),
                "state_error": self._last_signal("state_error"),
            },
            "diagnostics": {
                "telemetry": None
                if tele is None
                else {"values": {str(k): float(x) for k, x in dict(tele.value.values).items()}}
            },
            "control": {
                "task": None
                if task is None
                else {
                    "text": task.value.text,
                    "status": task.value.status,
                    "phase": task.value.phase,
                    "reason": task.value.reason,
                },
                "lane": None
                if lane is None
                else {"source": lane.value.source, "issuer": lane.value.issuer, "reason": lane.value.reason},
                "action": None
                if action is None
                else {
                    "source": action.value.source,
                    "selected": action.value.selected,
                    "start_step": action.value.start_step,
                },
            },
            "trigger_config": None if (cfg := self.stream.latest("meta.trigger_config")) is None else cfg.value,
            "channels": self._channels(),
        }

    def cameras(self) -> list[str]:
        return [n[len("obs.image.") :] for n in self.stream.match("obs.image.*")]

    def frame_bytes(self, camera: str) -> bytes | None:
        it = self.stream.latest(f"obs.image.{camera}")
        return None if it is None else getattr(it.value, "jpeg", None)

    def _last_signal(self, key: str) -> float | None:
        if not self.stream.has("trigger.signal"):
            return None
        for it in reversed(self.stream.channel("trigger.signal").slice_steps(-(1 << 62), 1 << 62)[-64:]):
            if isinstance(it.value, Mapping) and key in it.value:
                return float(it.value[key])
        return None

    def _channels(self) -> list:
        rows: list[Any] = self.stream.stats()
        for row in rows:
            try:
                row["readers"] = self.stream.channel(row["name"]).cursors_info()
            except Exception:
                row["readers"] = []
        return rows
