"""Transport protocol for Robot Protocol v2.

The implementation lives next to this module:

* ``WebSocketServerTransport`` / ``WebSocketClientTransport`` — the production
  control path over WebSocket (msgpack frames).

A transport is fully decoupled from any particular policy instance; the
server-side transport receives a callable in ``serve(handler)`` and only
worries about wire format + dispatch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from apexio.wire.robot.schema import (
    ControlRequest,
    ControlResponse,
    EventAck,
    EventSpec,
    GoalSpec,
    ServerMetadata,
)

# A server-side dispatch handler. ``ServerTransport.serve`` calls this for
# each inbound RPC. Returning ``None`` for unknown ``op`` lets the transport
# emit a structured "unsupported op" response.
ServerHandler = Callable[[str, dict[str, Any]], Any]


@runtime_checkable
class ClientTransport(Protocol):
    """Client-side transport for a single server connection."""

    def metadata(self) -> ServerMetadata: ...

    def predict(self, request: ControlRequest) -> ControlResponse: ...

    def set_goal(self, goal_id: str, goal: GoalSpec) -> None: ...

    def clear_goal(self, goal_id: str | None = None, reason: str = "manual") -> None: ...

    def inject_event(self, event: EventSpec) -> EventAck: ...

    def close(self) -> None: ...


@runtime_checkable
class ServerTransport(Protocol):
    """Server-side transport. ``serve`` blocks the calling thread."""

    def serve(self, handler: ServerHandler, *, metadata: ServerMetadata) -> None: ...

    def close(self) -> None: ...


# Capability strings advertised in ``ServerMetadata.capabilities``.
CAP_PREDICT = "predict"
CAP_SET_GOAL = "set_goal"
CAP_CLEAR_GOAL = "clear_goal"
CAP_INJECT_EVENT = "inject_event"

# Wire-format op codes. These are the only strings the dispatcher
# recognises; anything else => structured error.
OP_PREDICT = "predict"
OP_SET_GOAL = "set_goal"
OP_CLEAR_GOAL = "clear_goal"
OP_PING = "ping"
OP_INJECT_EVENT = "inject_event"
