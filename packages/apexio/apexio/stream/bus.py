"""``Stream``: channel registry + default retention policy.

Retention policy:
* dense real-time channels (obs.* / policy.* / control.action): only the most recent ``realtime_window_s`` is kept
  (15 s by default);
* sparse channels (cognition_sys2.task / control.goal / control.lane / system.event / control.command /
  control.report): the most recent 256 items;
* long-term archiving is left to the Recorder, which writes to disk; it is not kept in the stream.
"""

from __future__ import annotations

import fnmatch
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from apexio.stream.channel import Channel

REALTIME_WINDOW_S = 15.0
SPARSE_MAX_ITEMS = 256
DENSE_MAX_ITEMS = 4096


@dataclass(frozen=True)
class ChannelSpec:
    """``name`` may contain wildcards (e.g. ``obs.image.*``)."""

    name: str
    dense: bool = True
    max_items: int | None = None
    max_age_s: float | None = None  # None: dense uses realtime_window_s, sparse does not evict by time
    ordered: bool = True  # False: multiple writers, steps may interleave, a step going backwards is no session reset


# the comments read: value type: meaning (writer)
DEFAULT_SPECS: tuple[ChannelSpec, ...] = (
    ChannelSpec("obs.state"),  # ObsState: the head frame of each request (control)
    ChannelSpec("obs.frame"),  # ObsFrame: every frame reported by the client, step by step (control)
    ChannelSpec("obs.image.*"),  # ObsImage: JPEG (control)
    ChannelSpec("diagnostics.telemetry"),  # Telemetry (control)
    ChannelSpec("policy.output"),  # PolicyOutput (control)
    ChannelSpec(
        "policy.predicted_state", ordered=False
    ),  # PolicyOutput (predicted_state only): sent afterwards by the delayed Stage 2 rollout (control)
    ChannelSpec("policy.vision"),  # VisionFeature (control)
    ChannelSpec("control.action"),  # ActionRecord: summary of what mux returns to the robot each time (control)
    ChannelSpec("cognition_sys2.task", dense=False, ordered=False),  # TaskRecord: long-term task state (cognition_sys2)
    ChannelSpec("control.goal", dense=False),  # GoalRecord (control)
    ChannelSpec("control.lane", dense=False),  # LaneRecord (control)
    # metadata: meta.session / meta.skills.* / meta.run.*; remote peers subscribe to it as a seed, so they get it even
    # when they start later than control
    ChannelSpec("meta.*", dense=False, max_items=8),  # dict (control)
    # the channels below have multiple writers / take step from their own contexts, interleaved steps are normal:
    # ordered=False
    ChannelSpec("system.event", dense=False, ordered=False),  # Event (trigger / control / cognition_sys2 / console)
    ChannelSpec("control.command", dense=False, ordered=False),  # Command (cognition_sys2 / console)
    ChannelSpec("control.report", dense=False, ordered=False),  # Report (control)
    # diagnostics: trace has the same rate as obs.* (one per request), so it is kept by the real-time window
    # (15 s ≈ 220 items @15Hz); long-term archiving is left to the Recorder, which writes to disk, see
    # docs/reference/diagnostics.md.
    ChannelSpec("diagnostics.trace", ordered=False),  # TraceRecord (control / trigger / cognition_sys2 / console)
    ChannelSpec(
        "trigger.signal", ordered=False
    ),  # dict: continuous signals derived by trigger (state_error / vision_error), written below the threshold too
    ChannelSpec(
        "trigger.surprise", dense=False, ordered=False
    ),  # dict: the moments at which trigger produces a surprise candidate (before gating / cooldown)
    ChannelSpec(
        "diagnostics.health", ordered=False
    ),  # HealthRecord: 1 Hz health counters of each process (control / trigger / cognition_sys2)
)


class Stream:
    def __init__(
        self,
        specs: Iterable[ChannelSpec] = DEFAULT_SPECS,
        *,
        realtime_window_s: float | None = REALTIME_WINDOW_S,
    ) -> None:
        self.realtime_window_s = realtime_window_s
        self._specs = tuple(specs)
        self._channels: dict[str, Channel] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ channels
    def spec_for(self, name: str) -> ChannelSpec:
        for spec in self._specs:
            if spec.name == name or fnmatch.fnmatchcase(name, spec.name):
                return spec
        return ChannelSpec(name)  # an unregistered channel is treated as dense real-time

    def channel(self, name: str) -> Channel:
        c = self._channels.get(name)
        if c is not None:
            return c
        with self._lock:
            c = self._channels.get(name)
            if c is None:
                spec = self.spec_for(name)
                if spec.dense:
                    age = spec.max_age_s if spec.max_age_s is not None else self.realtime_window_s
                    items = spec.max_items or DENSE_MAX_ITEMS
                else:
                    age = spec.max_age_s
                    items = spec.max_items or SPARSE_MAX_ITEMS
                c = Channel(name, max_age_s=age, max_items=items, ordered=spec.ordered)
                self._channels[name] = c
            return c

    def channels(self) -> list[str]:
        return sorted(self._channels)

    def has(self, name: str) -> bool:
        return name in self._channels

    def match(self, pattern: str) -> list[str]:
        return [n for n in self.channels() if fnmatch.fnmatchcase(n, pattern)]

    # ------------------------------------------------------------------ convenience
    def put(self, name: str, step: int, value: Any, *, timestamp_ns: int | None = None) -> int:
        return self.channel(name).put(step, value, timestamp_ns=timestamp_ns)

    def latest(self, name: str):
        return self.channel(name).latest() if name in self._channels else None

    def head_step(self) -> int | None:
        return self.channel("obs.state").newest_step()  # obs.state is the authoritative source of step

    def reset_session(self) -> None:
        """Reset real-time data together; state snapshots and event history survive."""
        for name in self.channels():
            if self.spec_for(name).dense:
                self.channel(name).reset()

    def stats(self) -> list[dict]:
        return [self._channels[n].stats() for n in self.channels()]
