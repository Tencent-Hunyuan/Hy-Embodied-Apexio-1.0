"""Wire-format schema for Robot Protocol v2.

This is the **only** wire-format contract between server and client. All
fields are immutable dataclasses; serialization is via msgpack on top of
``apexio.wire.robot.codec``.

``ActionChunk`` lives here because it appears inside ``ControlResponse``
payloads. Consuming chunks is the robot client's concern (``docs/protocols/robot.md``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

PROTOCOL_VERSION = "v2"


# ====================================================================== #
# Goal / Observation
# ====================================================================== #


@dataclass(frozen=True, slots=True)
class GoalSpec:
    """Goal description for the runtime goal latch.

    Exactly one of ``language`` or ``target_state`` should be set
    in v2; the other remains ``None``.
    """

    language: str | None = None
    target_state: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class EventSpec:
    """An operator event from the robot client (``inject_event``); control routes it to Cognition-Sys2.

    ``images``: the current frame per camera (uint8 HWC, in the server metadata's camera order).
    ``internal_state``: robot telemetry scalars (JSON-serialisable). ``direct_goal``: the utterance is an explicit
    task, not just an event.
    """

    utterance: str
    images: tuple = ()
    internal_state: Mapping[str, Any] | None = None
    direct_goal: bool = False


@dataclass(frozen=True, slots=True)
class EventAck:
    """Cognition-Sys2's acknowledgement of its response to an event (the benefit for reconciliation: what
    Cognition-Sys2 said vs what PerAction does)."""

    has_action: bool
    response_text: str
    goal_latched: bool


@dataclass(frozen=True, slots=True)
class ObservationFrame:
    """One native-control-step observation captured by the deployment client."""

    step: int
    state: tuple[float, ...]
    images: Mapping[str, np.ndarray]  # camera_name -> uint8 HWC
    timestamp_ns: int = 0
    executed_action: tuple[float, ...] | None = None  # raw wire action applied at this step


# ====================================================================== #
# Action chunk (server output / client consumption)
# ====================================================================== #


@dataclass(slots=True)
class ActionChunk:
    """A contiguous block of canonical actions returned by the server."""

    actions: list[dict[str, Any]]
    start_step: int
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def end_step(self) -> int:
        return int(self.start_step) + len(self.actions)


# ====================================================================== #
# RPC payloads
# ====================================================================== #


@dataclass(frozen=True, slots=True)
class ControlRequest:
    """Stateless inference request.

    The server sees the *complete* history window.  Goal control is a
    separate runtime latch updated through ``set_goal`` / ``clear_goal`` RPCs;
    the continuous robot loop keeps calling ``predict`` whether or not a goal
    is active.
    """

    request_id: str
    history: tuple[ObservationFrame, ...]
    deadline_ms: int | None = None


@dataclass(frozen=True, slots=True)
class ControlResponse:
    """Stateless inference response."""

    request_id: str
    chunk: ActionChunk
    server_timing: Mapping[str, float] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    partial: bool = False  # True iff deadline-triggered fallback


@dataclass(frozen=True, slots=True)
class ServerMetadata:
    """Frozen deploy contract advertised by the server on connect."""

    protocol_version: str = PROTOCOL_VERSION
    capabilities: tuple[str, ...] = ()
    model_kind: str = ""
    embodiment: str = ""
    cameras: tuple[str, ...] = ()
    state_schema: tuple[str, ...] = ()
    action_dim: int = 0
    action_schema: tuple[Mapping[str, Any], ...] = ()
    control_mode: str = ""
    obs_stride: int = 1
    # Number of vision observation endpoints the model actually encodes, spaced
    # ``obs_stride`` apart and anchored at the latest frame.  Lets the client
    # ship images only for the frames the model consumes (offsets
    # ``{k*obs_stride : k < num_history_groups}``) instead of every image-rate
    # frame.  ``0`` means unknown → client keeps all image-rate frames.
    num_history_groups: int = 0
    history_length: int = 0
    policy_action_horizon: int = 0
    expected_control_fps: float = 0.0
    params_hash: str = ""
    transform_hash: str = ""
    artifact_hash: str = ""
    # Wire image transport contract advertised by the server on connect.
    #   ``wire_image_format``  : "raw" (default) ships uncompressed uint8
    #       ndarrays straight through msgpack — the right choice for local /
    #       fast-intranet links where JPEG encode/decode is pure CPU waste.
    #       "jpeg" re-enables the recursive JPEG codec for genuinely
    #       bandwidth-constrained remote links.
    #   ``camera_image_sizes`` : camera NAME -> target square size.  Lets the
    #       client resize each frame once at capture time to the exact model
    #       input resolution, so the server's per-frame resize becomes a no-op
    #       and the wire payload shrinks to the model input footprint.
    wire_image_format: str = "raw"
    camera_image_sizes: Mapping[str, int] = field(default_factory=dict)


# ====================================================================== #
# Diagnostics-side payload (server → client)
# ====================================================================== #


@dataclass(frozen=True, slots=True)
class SafetyEvent:
    """One SafetyEnvelope rule violation; surfaces in ControlResponse.diagnostics["safety"]."""

    field: str
    rule: str  # e.g. "joint_limits", "max_delta_per_step"
    action_index: int  # index into chunk
    raw_value: float
    clipped_value: float


# ====================================================================== #
# Wire (msgpack-friendly dict) helpers
# ====================================================================== #


def goal_to_wire(goal: GoalSpec) -> dict[str, Any]:
    return {
        "language": goal.language,
        "target_state": list(goal.target_state) if goal.target_state is not None else None,
    }


def goal_from_wire(payload: Mapping[str, Any]) -> GoalSpec:
    target = payload.get("target_state")
    return GoalSpec(
        language=payload.get("language"),
        target_state=tuple(float(v) for v in target) if target is not None else None,
    )


def event_to_wire(event: EventSpec) -> dict[str, Any]:
    return {
        "utterance": str(event.utterance),
        "images": list(event.images),
        "internal_state": event.internal_state,
        "direct_goal": bool(event.direct_goal),
    }


def event_from_wire(payload: Mapping[str, Any]) -> EventSpec:
    return EventSpec(
        utterance=str(payload.get("utterance") or ""),
        images=tuple(payload.get("images") or ()),
        internal_state=payload.get("internal_state"),
        direct_goal=bool(payload.get("direct_goal", False)),
    )


def event_ack_to_wire(ack: EventAck) -> dict[str, Any]:
    return {
        "has_action": bool(ack.has_action),
        "response_text": str(ack.response_text),
        "goal_latched": bool(ack.goal_latched),
    }


def event_ack_from_wire(payload: Mapping[str, Any]) -> EventAck:
    return EventAck(
        has_action=bool(payload.get("has_action")),
        response_text=str(payload.get("response_text") or ""),
        goal_latched=bool(payload.get("goal_latched")),
    )


def frame_to_wire(frame: ObservationFrame) -> dict[str, Any]:
    out: dict[str, Any] = {
        "step": int(frame.step),
        "state": list(frame.state),
        "images": dict(frame.images),
        "timestamp_ns": int(frame.timestamp_ns),
    }
    if frame.executed_action is not None:
        out["executed_action"] = list(frame.executed_action)
    return out


def frame_from_wire(payload: Mapping[str, Any]) -> ObservationFrame:
    executed = payload.get("executed_action")
    return ObservationFrame(
        step=int(payload["step"]),
        state=tuple(float(v) for v in payload["state"]),
        images={str(k): np.asarray(v) for k, v in (payload.get("images") or {}).items()},
        timestamp_ns=int(payload.get("timestamp_ns", 0)),
        executed_action=tuple(float(v) for v in executed) if executed is not None else None,
    )


def request_to_wire(request: ControlRequest) -> dict[str, Any]:
    return {
        "request_id": str(request.request_id),
        "history": [frame_to_wire(f) for f in request.history],
        "deadline_ms": request.deadline_ms,
    }


def request_from_wire(payload: Mapping[str, Any]) -> ControlRequest:
    return ControlRequest(
        request_id=str(payload["request_id"]),
        history=tuple(frame_from_wire(f) for f in payload.get("history", [])),
        deadline_ms=payload.get("deadline_ms"),
    )


def response_to_wire(response: ControlResponse) -> dict[str, Any]:
    return {
        "request_id": str(response.request_id),
        "chunk": {
            "actions": list(response.chunk.actions),
            "start_step": int(response.chunk.start_step),
            "diagnostics": dict(response.chunk.diagnostics),
            "metadata": dict(response.chunk.metadata),
        },
        "server_timing": dict(response.server_timing),
        "diagnostics": dict(response.diagnostics),
        "partial": bool(response.partial),
    }


def response_from_wire(payload: Mapping[str, Any]) -> ControlResponse:
    chunk_payload = payload.get("chunk") or {}
    return ControlResponse(
        request_id=str(payload["request_id"]),
        chunk=ActionChunk(
            actions=list(chunk_payload.get("actions", [])),
            start_step=int(chunk_payload.get("start_step", 0)),
            diagnostics=dict(chunk_payload.get("diagnostics") or {}),
            metadata=dict(chunk_payload.get("metadata") or {}),
        ),
        server_timing=dict(payload.get("server_timing") or {}),
        diagnostics=dict(payload.get("diagnostics") or {}),
        partial=bool(payload.get("partial", False)),
    )


def metadata_to_wire(metadata: ServerMetadata) -> dict[str, Any]:
    return {
        "protocol_version": metadata.protocol_version,
        "capabilities": list(metadata.capabilities),
        "model_kind": metadata.model_kind,
        "embodiment": metadata.embodiment,
        "cameras": list(metadata.cameras),
        "state_schema": list(metadata.state_schema),
        "action_dim": int(metadata.action_dim),
        "action_schema": [dict(field) for field in metadata.action_schema],
        "control_mode": metadata.control_mode,
        "obs_stride": int(metadata.obs_stride),
        "num_history_groups": int(metadata.num_history_groups),
        "history_length": int(metadata.history_length),
        "policy_action_horizon": int(metadata.policy_action_horizon),
        "expected_control_fps": float(metadata.expected_control_fps),
        "params_hash": metadata.params_hash,
        "transform_hash": metadata.transform_hash,
        "artifact_hash": metadata.artifact_hash,
        "wire_image_format": metadata.wire_image_format,
        "camera_image_sizes": {str(k): int(v) for k, v in metadata.camera_image_sizes.items()},
    }


def metadata_from_wire(payload: Mapping[str, Any]) -> ServerMetadata:
    return ServerMetadata(
        protocol_version=str(payload.get("protocol_version", PROTOCOL_VERSION)),
        capabilities=tuple(payload.get("capabilities") or ()),
        model_kind=str(payload.get("model_kind", "")),
        embodiment=str(payload.get("embodiment", "")),
        cameras=tuple(payload.get("cameras") or ()),
        state_schema=tuple(payload.get("state_schema") or ()),
        action_dim=int(payload.get("action_dim", 0)),
        action_schema=tuple(dict(field) for field in (payload.get("action_schema") or ())),
        control_mode=str(payload.get("control_mode", "")),
        obs_stride=int(payload.get("obs_stride", 1)),
        num_history_groups=int(payload.get("num_history_groups", 0)),
        history_length=int(payload.get("history_length", 0)),
        policy_action_horizon=int(payload.get("policy_action_horizon", 0)),
        expected_control_fps=float(payload.get("expected_control_fps", 0.0)),
        params_hash=str(payload.get("params_hash", "")),
        transform_hash=str(payload.get("transform_hash", "")),
        artifact_hash=str(payload.get("artifact_hash", "")),
        wire_image_format=str(payload.get("wire_image_format", "raw")),
        camera_image_sizes={str(k): int(v) for k, v in (payload.get("camera_image_sizes") or {}).items()},
    )
