"""Data contracts on the stream: the only interface between the five runtime components.

All of them are torch-free frozen dataclasses (arrays use numpy). When adding a type, register it in
``REGISTRY`` at the same time; ``serialization`` relies on it to restore values across processes / from disk.

``SCHEMA_VERSION`` is ``(major, minor)``. Adding a channel, a type or a field with a default bumps minor; renaming or
removing one bumps major. Live peers must agree on major (the hub sends ``SCHEMA_VERSION`` in its ``sub`` reply); a
recording stores major as ``format`` in ``session.json`` and is read only by a reader of the same major. Major 3
standardised channel namespaces (``system.event``, ``control.command``, ``control.report``,
``policy.predicted_state``, ``meta.skills.*``) and dataclass field names (``timestamp_ns``, ``StateSequence``,
``ActionRecord``, ``features``); major 4 names who changed a goal or lane ``issuer`` (as ``Command.issuer``), a camera
``camera`` and ``ActionRecord.num_actions``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SCHEMA_VERSION = (4, 0)

__all__ = [
    "ActionRecord",
    "Command",
    "Event",
    "GoalRecord",
    "HealthRecord",
    "Item",
    "LaneRecord",
    "ObsFrame",
    "ObsImage",
    "ObsState",
    "PolicyOutput",
    "REGISTRY",
    "Report",
    "SCHEMA_VERSION",
    "Span",
    "StateSequence",
    "TaskRecord",
    "Telemetry",
    "TraceRecord",
    "VisionFeature",
]


@dataclass(frozen=True, slots=True)
class Item:
    """One record in a channel. ``seq`` is the absolute sequence number, monotonically increasing within the channel
    (cursors locate by it)."""

    seq: int
    step: int
    timestamp_ns: int
    value: Any


# --------------------------------------------------------------------------- #
# Observations (written by control)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ObsState:
    state: np.ndarray  # [D] raw robot state
    source: str = "policy"  # who produced the action of this step: policy | prepare | hold
    client_timestamp_ns: int | None = None  # client control clock timestamp; Item.timestamp_ns is control wall clock


@dataclass(frozen=True, slots=True)
class ObsFrame:
    """**One frame** reported by the client in a request's history (a Robot Protocol v2
    ``apexio.wire.robot.ObservationFrame``, without its images), recorded as is; control does not fill in, modify or
    guess.

    Write rules (the ``obs.frame`` channel, see ``control.frames.FrameLog``):

    * one item is written the first time each step appears in a request (``revision=0``);
    * when ``client_timestamp_ns`` / ``state`` / ``executed`` of the same step changed in a later request (e.g. the
      client replaced the latest frame) and it is still the latest recorded step, another item ``revision=k`` is
      written; a change to an earlier step is not written back, it is only counted in ``frame_conflicts`` of that
      request's trace.
    * ``Item.timestamp_ns`` = the wall clock at which control received that request (history fully parsed);
      ``Item.step`` = the client's step.
    """

    client_timestamp_ns: int  # timestamp of the client control clock (the client's original value)
    state: np.ndarray  # [D] the client's original value
    executed: np.ndarray | None = None  # the executed_action reported by the client; not reported = None
    cameras: tuple = ()  # which cameras' images this frame came with
    request_id: str = ""  # the request that first carried it (or carried this revision)
    request_step: int = 0  # the head step of that request
    revision: int = 0


@dataclass(frozen=True, slots=True)
class ObsImage:
    camera: str
    jpeg: bytes
    shape: tuple = ()


@dataclass(frozen=True, slots=True)
class Telemetry:
    values: Mapping[str, float] = field(default_factory=dict)  # for now only the control GIL watchdog writes gil_lag_*


# --------------------------------------------------------------------------- #
# Policy output (written by control's policy driver)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class StateSequence:
    """Step-indexed state vectors (used for both predicted future states and realized history states)."""

    target_steps: tuple  # [K] the steps each row belongs to
    values: np.ndarray  # [K, D]


@dataclass(frozen=True, slots=True)
class PolicyOutput:
    request_step: int  # the latest step of the history used to produce this output
    goal_id: str | None
    goal_epoch: int
    chunk: Any = None  # action chunk in wire layout (dict: start_step / actions), not interpreted by the stream layer
    progress: float | None = None
    predicted_state: StateSequence | None = None
    # the normalized state of each history frame (target_steps=frame step), against which predicted_state is checked
    realized_state: StateSequence | None = None
    latency_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class VisionFeature:
    """Compressed DINO features. ``realized``: the current frame; ``pred``: the prediction for ``target_step``."""

    kind: str  # "realized" | "pred"
    camera: str
    step: int  # the step at which this feature was produced
    target_step: int  # equals step when realized
    features: np.ndarray  # [N, C] (fp16 recommended)
    field_ids: np.ndarray  # [N] patch layout ids, comparable only when both sides match


# --------------------------------------------------------------------------- #
# State records (written by control)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class GoalRecord:
    epoch: int
    goal_id: str | None
    text: str | None  # None = default behavior
    issuer: str = ""
    cmd_id: str = ""  # the command that caused this change; empty for a client RPC


@dataclass(frozen=True, slots=True)
class LaneRecord:
    source: str  # policy | prepare | hold
    issuer: str = ""
    reason: str = ""
    # the command that caused this switch; for an automatic switch (lease / timeout / session reset) its command or
    # empty
    cmd_id: str = ""


@dataclass(frozen=True, slots=True)
class ActionRecord:
    """Summary of what mux returns to the robot each time (``control.action``): which lane's chunk the robot got at
    this step, together with the committed wire action matrix ``actions`` (``[H, wire_action_dim]``, float32) so
    downstream consumers (such as Stage 2 consequence prediction) can read the exact committed chunk from the stream.

    ``source`` is the lane that actually answered; ``selected`` is the lane mux had selected at that moment; the two
    differing = a fallback happened.
    """

    source: str
    selected: str
    start_step: int
    num_actions: int
    goal_epoch: int | None = None
    actions: np.ndarray | None = None


# --------------------------------------------------------------------------- #
# Events / commands / reports
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Event:
    id: str
    kind: str  # review / user_input / say / presence (operator-present marker)
    step: int
    severity: int = 0  # 0 info … 3 safety
    payload: Mapping[str, Any] = field(default_factory=dict)
    text: str = ""


@dataclass(frozen=True, slots=True)
class Command:
    id: str
    issuer: str  # cognition_sys2 | operator
    kind: str  # set_goal / clear_goal / hold / release / finish / estop / estop_release
    args: Mapping[str, Any] = field(default_factory=dict)
    based_on_step: int | None = None
    ttl_s: float | None = None


@dataclass(frozen=True, slots=True)
class Report:
    cmd_id: str
    status: str  # preparing (nonterminal) | ok | rejected
    detail: str = ""
    timeout_s: float | None = None  # remaining execution wait for a nonterminal preparing report


# --------------------------------------------------------------------------- #
# Diagnostics: one processing pass (trace) and one stage within it (span)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Span:
    stage: str
    step: int
    t0_ns: int
    t1_ns: int
    status: str = "ok"  # ok | error | timeout | skip
    parent: str = ""  # parent stage (nested span)
    detail: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return (self.t1_ns - self.t0_ns) / 1e6


@dataclass(frozen=True, slots=True)
class TraceRecord:
    trace_id: str
    kind: str  # infer | predict | event | command | …
    step: int
    t0_ns: int
    t1_ns: int
    spans: tuple = ()
    status: str = "ok"
    detail: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return (self.t1_ns - self.t0_ns) / 1e6

    def span(self, stage: str) -> Span | None:
        for s in self.spans:
            if s.stage == stage:
                return s
        return None

    def by_stage(self) -> dict:
        return {s.stage: s for s in self.spans}


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """Cognition-Sys2-owned mission snapshot; a cleared subgoal never completes a mission."""

    id: str
    text: str
    status: str = "active"  # active | paused | completed | cancelled | failed
    phase: str = "planning"  # planning | preparing | executing | waiting | observing | done
    goal_id: str | None = None
    step: int = 0
    reason: str = ""


@dataclass(frozen=True, slots=True)
class HealthRecord:
    """Health counters of one process (``diagnostics.health``). ``counters`` holds only quantities that do not grow in
    normal operation; growth means an anomaly."""

    role: str  # control | trigger | cognition_sys2 | …
    started_ns: int  # process start time; changed = it restarted, the counters start again from 0
    counters: Mapping[str, int] = field(default_factory=dict)


REGISTRY: dict[str, type] = {
    cls.__name__: cls
    for cls in (
        ObsState,
        ObsFrame,
        ObsImage,
        Telemetry,
        StateSequence,
        PolicyOutput,
        VisionFeature,
        GoalRecord,
        LaneRecord,
        ActionRecord,
        Event,
        Command,
        Report,
        Span,
        TraceRecord,
        TaskRecord,
        HealthRecord,
    )
}
