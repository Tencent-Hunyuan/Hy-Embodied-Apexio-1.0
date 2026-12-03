"""Synchronous policy-protocol WebSocket client and HTTP ``/info`` reader."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from apexio.errors import WireConnectionError, WireProtocolError
from apexio.wire import array_codec
from apexio.wire._websocket import open_connection
from apexio.wire.policy.protocol import INFO_PATH, MSG_ERROR, MSG_PING, MSG_PONG


class PolicyClient:
    """Synchronous policy-protocol client over one WebSocket."""

    def __init__(self, url: str, *, open_timeout: float = 30.0) -> None:
        host, sep, port = str(url).removeprefix("ws://").rpartition(":")
        if not sep or not host or not port.isdigit():
            raise ValueError(f"policy url must be host:port, got {url!r}")
        # compression=None: permessage-deflate on the MB-sized frames and aux replies cost ~150 ms per request;
        # close_timeout: closing on a hung server must not hold the caller for websockets' default 10 s
        self._conn = open_connection(
            f"ws://{host}:{port}",
            max_size=64 * 1024 * 1024,
            open_timeout=open_timeout,
            ping_interval=None,
            compression=None,
            close_timeout=1.0,
            proxy=None,  # robot-side links are direct; the process's HTTP(S)_PROXY is for its other calls
        )

    def send(self, payload: dict, timeout: float | None = None) -> dict:
        """One request, one reply. ``timeout`` (s, None: none) raises ``TimeoutError``; the late reply then still
        comes on this connection, so close it."""
        self._conn.send(array_codec.packb(payload))
        # binary frames only: a str fails to unpack
        reply = array_codec.unpackb(self._conn.recv(timeout))
        if not isinstance(reply, dict):
            raise WireProtocolError(f"policy server sent an unknown message: {reply!r}")
        if reply.get("type") == MSG_ERROR:
            raise WireProtocolError(f"policy server {reply.get('code')}: {reply.get('message')}")
        return reply

    def handshake(self, timeout: float | None = None) -> dict:
        reply = self.send({"type": MSG_PING}, timeout)
        if reply.get("type") != MSG_PONG:
            raise WireConnectionError(f"policy server answered ping with {reply.get('type')!r}")
        return reply

    def close(self) -> None:
        self._conn.close()


def fetch_info(url: str, *, timeout: float = 5.0) -> dict | None:
    """``GET http://host:port/info`` of a policy server (``url`` as for ``PolicyClient``): its JSON description of
    what it serves (``docs/protocols/policy.md``, "Server info"). It takes no client slot, so it answers while another
    client is being served. None when the server has no such endpoint (it answers the plain HTTP request with an
    error)."""
    host, sep, port = str(url).removeprefix("ws://").removeprefix("http://").rpartition(":")
    if not sep or not host or not port.isdigit():
        raise ValueError(f"policy url must be host:port, got {url!r}")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # direct, as PolicyClient
    try:
        with opener.open(f"http://{host}:{port}{INFO_PATH}", timeout=timeout) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError:
        return None
