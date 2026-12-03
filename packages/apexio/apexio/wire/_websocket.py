"""A long-lived synchronous WebSocket client connection, opened the same way on every supported websockets release."""

from __future__ import annotations

import inspect
from typing import Any

__all__ = ["open_connection"]


def open_connection(uri: str, **kwargs: Any) -> Any:
    """``websockets.sync.client.connect(uri, **kwargs)``: a connection its caller keeps and closes with ``close()``.

    websockets 17.1 deprecates ``connect()`` outside a ``with`` block unless ``legacy=True``, a flag earlier releases
    do not accept."""
    from websockets.sync.client import connect

    if "legacy" in inspect.signature(connect).parameters:
        kwargs["legacy"] = True
    return connect(uri, **kwargs)
