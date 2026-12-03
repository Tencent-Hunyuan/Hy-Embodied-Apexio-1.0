"""Exception hierarchy for the ``apexio`` runtime package."""

from __future__ import annotations

__all__ = [
    "ApexioError",
    "ControlError",
    "GatewayError",
    "StreamConnectionError",
    "StreamError",
    "StreamFormatError",
    "StreamRPCError",
    "WireConnectionError",
    "WireError",
    "WireProtocolError",
]


class ApexioError(Exception):
    """Base exception for errors raised by the ``apexio`` runtime."""


class WireError(ApexioError):
    """Robot or policy wire protocol error."""


class WireProtocolError(WireError, RuntimeError):
    """Malformed or rejected wire protocol message."""


class WireConnectionError(WireError, ConnectionError):
    """Wire connection handshake or transport failure."""


class StreamError(ApexioError):
    """Stream bus, serialization, or recording error."""


class StreamConnectionError(StreamError, ConnectionError):
    """Stream hub connection loss or handshake failure."""


class StreamRPCError(StreamError, RuntimeError):
    """Stream hub RPC error reply."""


class StreamFormatError(StreamError, ValueError):
    """Incompatible stream recording or wire schema version."""


class ControlError(ApexioError):
    """Control loop, lane multiplexer, or remote policy driver error."""


class GatewayError(ApexioError):
    """Cognition-Sys2 gateway lifecycle or decision error."""
