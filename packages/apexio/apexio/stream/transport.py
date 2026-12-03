"""WebSocket transport: lets other processes read and write the same stream.

* :class:`StreamServer` lives in the process that holds the ``Stream`` (apexio.control by default);
* :class:`RemoteStream` is the client: after subscribing to ``patterns`` it maintains a local **mirror Stream**
  whose read interface has the same shape as the in-process ``Stream``; writes and RPC go over the connection. After a
  disconnect it reconnects with backoff and re-seeds ``control.goal`` / ``control.lane`` / ``cognition_sys2.task`` /
  ``meta.*``.
* The server has one send thread per connection. Slow sending only makes that connection's cursor fall behind (a
  ``gap`` is sent); it puts no back-pressure on the stream.
* Remote writes are restricted by the ``writable`` whitelist (by default ``system.event`` / ``control.command`` /
  ``cognition_sys2.task`` / ``diagnostics.trace`` / ``trigger.signal`` / ``trigger.surprise`` / ``diagnostics.health`` /
  ``meta.trigger_config`` / ``meta.run.*`` / ``ext.*``); remote writes always use the hub wall clock as
  ``timestamp_ns``, and for ``step: -1`` the hub fills in the current head step.
  With ``tokens`` a connection reads and writes only after a ``sub`` that presents one of them (anything else is
  answered ``unauthorized``; a ``sub`` with a wrong token also closes the connection), and a ``control.command`` needs
  a token that lists its issuer.

All messages are msgpack (see ``serialization``); ``max_size=None`` to accommodate a whole JPEG frame.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import itertools
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve as ws_serve

from apexio.errors import StreamConnectionError, StreamRPCError
from apexio.stream import serialization
from apexio.stream.bus import DEFAULT_SPECS, REALTIME_WINDOW_S, Stream
from apexio.stream.types import (
    SCHEMA_VERSION,
    Command,
    Event,
    GoalRecord,
    HealthRecord,
    LaneRecord,
    Report,
    TaskRecord,
    TraceRecord,
)
from apexio.wire._websocket import open_connection

logger = logging.getLogger(__name__)

LOOPBACK = ("127.0.0.1", "localhost", "::1")
UNAUTHORIZED = "unauthorized"  # how a reply's error starts when hub.tokens refuses the connection
DEFAULT_WRITABLE = (
    "system.event",
    "control.command",
    "cognition_sys2.task",
    "diagnostics.trace",
    "trigger.signal",
    "trigger.surprise",
    "diagnostics.health",
    "meta.trigger_config",
    "meta.run.*",
    "ext.*",
)  # meta.run.<role>: each process's run record (publish_run); ext.<plugin>.*: external plugins and devices
# the state channels that are seeded when since=now (only the latest item is sent)
_SEED = ("control.goal", "control.lane", "cognition_sys2.task", "meta.*")
_EXPECT = {
    "control.command": Command,
    "system.event": Event,
    "diagnostics.trace": TraceRecord,
    "control.report": Report,
    "control.goal": GoalRecord,
    "control.lane": LaneRecord,
    "cognition_sys2.task": TaskRecord,
    "diagnostics.health": HealthRecord,
}


class StreamServer:
    def __init__(
        self,
        stream: Stream | RemoteStream,  # the hub serves its mirror of control's stream
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        writable: Sequence[str] = DEFAULT_WRITABLE,
        tokens: dict | None = None,
    ) -> None:
        if host not in LOOPBACK and not tokens:  # a development network is trusted; tokens are opt-in
            logger.warning("stream hub on %r without tokens: every host that reaches it can command the robot", host)
        self.stream = stream
        self.host = host
        self._port = port
        self.writable = tuple(writable)
        self.tokens = None if tokens is None else {str(k): tuple(v) for k, v in tokens.items()}
        if self.tokens is not None and "" in self.tokens:
            raise ValueError("an empty stream token would let every connection in")
        self.rejected_puts = 0
        self.skipped_items = 0
        self.bad_messages = 0
        self.n_connections = 0
        self._server: Any = None
        self._thread: threading.Thread | None = None
        self._nlock = threading.Lock()
        self._conns: set = set()

    @property
    def port(self) -> int:
        return self._port

    def start(self) -> StreamServer:
        self._server = ws_serve(self._handler, self.host, self._port, max_size=None, compression=None)
        self._port = self._server.socket.getsockname()[1]
        self._thread = threading.Thread(target=self._server.serve_forever, name="apexio-stream-server", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is None:
            return
        # The listener closes before the connections: a client dropped below reconnects at once and must not get
        # back into this server.
        self._server.shutdown()
        for conn in list(self._conns):
            try:
                conn.close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._thread is None or not self._thread.is_alive():
            for name in ("shutdown_watcher", "shutdown_notifier"):
                fd = getattr(self._server, name, None)
                if isinstance(fd, int):
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self._server = None
            self._thread = None

    def _handler(self, conn) -> None:  # noqa: ANN001
        send_lock = threading.Lock()
        stop = threading.Event()
        state: dict[str, Any] = {
            "patterns": [],
            "since": "start",
            "cursors": {},
            "initial": set(),
            "issuers": self._issuers(None),
            "authorized": self.tokens is None,
        }

        def send(obj: dict) -> None:
            data = serialization.packb(obj)
            with send_lock:
                conn.send(data)

        def attach() -> None:
            for name in self.stream.channels():
                if name in state["cursors"]:
                    continue
                if any(fnmatch.fnmatchcase(name, p) for p in state["patterns"]):
                    since = state["since"] if name in state["initial"] else "start"
                    state["cursors"][name] = self.stream.channel(name).cursor(since, name=f"ws:{name}")

        def pump() -> None:
            try:
                while not stop.is_set():
                    attach()
                    sent = 0
                    for name, cur in sorted(state["cursors"].items(), key=lambda pair: pair[0] != "meta.session"):
                        items = cur.poll(256)
                        if cur.gap:
                            cur.gap = False
                            send({"op": "gap", "ch": name})
                        for it in items:
                            try:
                                data = serialization.packb(
                                    {
                                        "op": "item",
                                        "ch": name,
                                        "step": it.step,
                                        "timestamp_ns": it.timestamp_ns,
                                        "value": it.value,
                                    }
                                )
                            except (TypeError, ValueError) as exc:
                                self.skipped_items += 1
                                logger.warning("ws: skip unserializable item %s@%s: %s", name, it.step, exc)
                                send({"op": "gap", "ch": name})
                                continue
                            with send_lock:
                                conn.send(data)
                        sent += len(items)
                    if sent == 0:
                        stop.wait(0.003)
            except ConnectionClosed:
                pass
            except Exception:  # pragma: no cover
                logger.exception("ws pump failed")

        pump_thread = threading.Thread(target=pump, name="apexio-ws-pump", daemon=True)
        with self._nlock:
            self.n_connections += 1
            self._conns.add(conn)
        try:
            for raw in conn:
                try:
                    msg = serialization.unpackb(raw)
                except Exception:
                    self.bad_messages += 1
                    continue
                if not isinstance(msg, dict):
                    self.bad_messages += 1
                    continue
                op = msg.get("op")
                rid = msg.get("id")
                try:
                    if not state["authorized"] and (
                        op != "sub" or str(msg.get("token") or "") not in (self.tokens or {})
                    ):
                        if self._refuse(conn, op, rid, send):
                            break
                        continue
                    if op == "sub":
                        self._subscribe(msg, rid, state, attach, send, pump_thread)
                    elif op == "put":
                        err = self._put(msg, state["issuers"])
                        if rid is not None:
                            send({"op": "reply", "id": rid, "ok": err is None, "error": err, "result": None})
                    else:
                        send(self._rpc(op, msg, rid))
                except Exception as exc:
                    self.bad_messages += 1
                    if rid is not None:
                        send({"op": "reply", "id": rid, "ok": False, "error": str(exc)})
        except ConnectionClosed:
            pass
        finally:
            stop.set()
            if pump_thread.is_alive():
                pump_thread.join(timeout=1.0)
            with self._nlock:
                self.n_connections -= 1
                self._conns.discard(conn)

    def _refuse(self, conn, op, rid, send) -> bool:
        self.rejected_puts += op == "put"
        if op == "sub" or rid is not None:
            send(
                {
                    "op": "reply",
                    "id": rid,
                    "ok": False,
                    "error": f"{UNAUTHORIZED}: this hub takes a sub with one of hub.tokens first",
                }
            )
        if op == "sub":
            logger.warning("ws sub from %s refused: no valid token", conn.remote_address)
            return True
        return False

    def _subscribe(self, msg, rid, state, attach, send, pump_thread) -> None:
        state["authorized"] = True
        state["patterns"] = list(msg.get("patterns") or ["*"])
        state["since"] = msg.get("since", "start")
        state["initial"] = set(self.stream.channels())
        state["issuers"] = self._issuers(msg.get("token"))
        attach()
        self._seed(send, state)
        if not pump_thread.is_alive():
            pump_thread.start()
        send(
            {
                "op": "reply",
                "id": rid,
                "ok": True,
                "result": {"channels": self.stream.channels(), "schema": list(SCHEMA_VERSION)},
            }
        )

    def _issuers(self, token: str | None) -> tuple | None:
        if self.tokens is None:
            return None
        return tuple(self.tokens.get(str(token or ""), ()))

    def _seed(self, send: Callable, state: dict) -> None:
        if state["since"] != "now":
            return
        for name in self.stream.channels():
            if not any(fnmatch.fnmatchcase(name, pattern) for pattern in _SEED):
                continue
            if not any(fnmatch.fnmatchcase(name, p) for p in state["patterns"]):
                continue
            if not self.stream.has(name):
                continue
            it = self.stream.latest(name)
            if it is not None:
                send(
                    {
                        "op": "item",
                        "ch": name,
                        "step": it.step,
                        "timestamp_ns": it.timestamp_ns,
                        "value": it.value,
                        "seed": True,
                    }
                )

    def _put(self, msg: dict, issuers: tuple | None) -> str | None:
        ch = str(msg.get("ch") or "")
        try:
            step = int(msg["step"])
        except (KeyError, TypeError, ValueError):
            self.bad_messages += 1
            step = None
        value = msg.get("value")
        expect = _EXPECT.get(ch)
        if expect is not None and not isinstance(value, expect):
            self.rejected_puts += 1
            return f"{ch} expects {expect.__name__}"
        if step is None:
            self.rejected_puts += 1
            return "step must be an int"
        if step == -1:  # external devices do not know the robot's control step
            step = int(self.stream.head_step() or 0)
            if isinstance(value, Event) and value.step == -1:
                value = dataclasses.replace(value, step=step)
        if not any(fnmatch.fnmatchcase(ch, p) for p in self.writable):
            self.rejected_puts += 1
            logger.warning("ws put to %r rejected (not writable)", ch)
            return f"{ch} is not writable"
        if issuers is not None and isinstance(value, Command) and value.issuer not in issuers:
            self.rejected_puts += 1
            return f"issuer {value.issuer!r} is not permitted"
        self.stream.put(ch, step, value)
        return None

    def _rpc(self, op: Any, _msg: dict, rid: Any) -> dict:
        try:
            s = self.stream
            if op == "stats":
                result = {
                    "channels": s.stats(),
                    "cursors": {n: s.channel(n).cursors_info() for n in s.channels()},
                }
            else:
                return {"op": "reply", "id": rid, "ok": False, "error": f"unknown op {op!r}"}
            return {"op": "reply", "id": rid, "ok": True, "result": result}
        except Exception as exc:  # pragma: no cover
            return {"op": "reply", "id": rid, "ok": False, "error": repr(exc)}


class RemoteStream:
    """Local mirror of a remote stream + writes / RPC. Reconnects automatically after a disconnect (with
    ``reconnect=False`` a disconnect closes it)."""

    def __init__(
        self,
        url: str,
        *,
        subscribe: Iterable[str] = ("*",),
        since: str = "start",
        token: str | None = None,
        reconnect: bool = True,
        max_backoff_s: float = 2.0,
        realtime_window_s: float | None = REALTIME_WINDOW_S,
        connect_timeout_s: float = 5.0,
        rpc_timeout_s: float = 5.0,
    ) -> None:
        self.url = url
        self.mirror = Stream(DEFAULT_SPECS, realtime_window_s=realtime_window_s)
        self.rpc_timeout_s = rpc_timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.max_backoff_s = max_backoff_s
        self.reconnect = reconnect
        self.token = token if token is not None else os.environ.get("APEXIO_STREAM_TOKEN")
        self._patterns = list(subscribe)
        self._since = since
        self.gaps: dict[str, int] = {}
        self.reconnects = self.bad_messages = 0
        self.seed_dups = 0
        self._conn: Any = None
        self._send_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._pending: dict = {}
        self._user_closed = threading.Event()
        self._rx_stop = threading.Event()
        self._connected = threading.Event()
        self._rx: threading.Thread | None = None
        self._re_th: threading.Thread | None = None
        self._connect_first()

    # ------------------------------------------------------------------ state
    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    @property
    def closed(self) -> bool:
        return self._user_closed.is_set() or (not self.reconnect and not self.connected)

    def close(self) -> None:
        self._user_closed.set()
        self.reconnect = False
        self._drop(join_rx=True)

    # ------------------------------------------------------------------ same shape as Stream
    def __getattr__(self, name: str) -> Any:
        if name in ("mirror", "_conn"):
            raise AttributeError(name)
        return getattr(self.mirror, name)

    def put(self, name: str, step: int, value: Any) -> None:
        if not self.connected:
            raise StreamConnectionError("stream hub is not connected")
        self._send({"op": "put", "ch": name, "step": int(step), "value": value})

    def rpc(self, op: str, **kw: Any) -> Any:
        if not self.connected and op != "sub":
            raise StreamConnectionError("stream hub is not connected")
        rid = next(self._ids)
        ev = threading.Event()
        slot: dict = {"ev": ev}
        self._pending[rid] = slot
        try:
            self._send({"op": op, "id": rid, **kw})
            if not ev.wait(self.rpc_timeout_s):
                raise TimeoutError(f"rpc {op!r} timed out")
        finally:
            self._pending.pop(rid, None)
        reply = slot.get("reply") or {"ok": False, "error": "connection closed"}
        if not reply.get("ok"):
            raise StreamRPCError(reply.get("error", "rpc failed"))
        return reply.get("result")

    def remote_stats(self) -> dict:
        return self.rpc("stats")

    # ------------------------------------------------------------------ connection
    def _connect_first(self) -> None:
        deadline = time.monotonic() + self.connect_timeout_s
        while True:
            try:
                self._connect()
                return
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)

    def _connect(self) -> None:
        if self._user_closed.is_set():
            raise StreamConnectionError("stream client is closed")
        conn = open_connection(self.url, max_size=None, open_timeout=self.connect_timeout_s, proxy=None)
        if self._user_closed.is_set():
            conn.close()
            raise StreamConnectionError("stream client closed while connecting")
        self._conn = conn
        self._rx_stop.clear()
        self._connected.set()
        self._rx = threading.Thread(target=self._rx_loop, name="apexio-ws-rx", daemon=True)
        self._rx.start()
        try:
            result = self.rpc("sub", patterns=self._patterns, since=self._since, token=self.token)
        except RuntimeError as exc:
            if UNAUTHORIZED not in str(exc):
                raise
            self.reconnect = False
            self._drop(join_rx=False)
            raise StreamConnectionError(f"stream hub {self.url}: {exc} (APEXIO_STREAM_TOKEN)") from None
        schema = result.get("schema") if isinstance(result, dict) else None
        if not schema or int(schema[0]) != SCHEMA_VERSION[0]:
            self.reconnect = False
            self._drop(join_rx=False)
            raise StreamConnectionError(
                f"stream hub {self.url} speaks schema {schema}, this client {list(SCHEMA_VERSION)}"
            )
        self._since = "now"

    def _drop(self, *, join_rx: bool) -> None:
        self._connected.clear()
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self._rx_stop.set()
        if join_rx and self._rx is not None and self._rx is not threading.current_thread():
            self._rx.join(timeout=1.0)
        for slot in list(self._pending.values()):
            slot.setdefault("reply", {"ok": False, "error": "connection closed"})
            slot["ev"].set()

    def _schedule_reconnect(self) -> None:
        if self._user_closed.is_set() or not self.reconnect:
            return
        if self._re_th is not None and self._re_th.is_alive():
            return
        self._re_th = threading.Thread(target=self._reconnect_loop, name="apexio-ws-reconnect", daemon=True)
        self._re_th.start()

    def _reconnect_loop(self) -> None:
        delay = 0.05
        while not self._user_closed.is_set():
            try:
                self._connect()
            except Exception:
                if self._user_closed.is_set() or not self.reconnect:
                    return
                time.sleep(min(delay, self.max_backoff_s))
                delay = min(self.max_backoff_s, delay * 2)
                continue
            self.reconnects += 1
            for name in self.mirror.channels():
                self.mirror.channel(name).mark_gap()
            logger.warning("stream hub %s reconnected (#%d); mirror readers marked gap", self.url, self.reconnects)
            return

    def _rx_loop(self) -> None:
        conn = self._conn
        try:
            for raw in conn:
                if self._rx_stop.is_set():
                    break
                try:
                    msg = serialization.unpackb(raw)
                except Exception:
                    msg = None
                if not isinstance(msg, dict):
                    self.bad_messages += 1
                    logger.warning("undecodable message from stream hub dropped")
                    continue
                op = msg.get("op")
                if op == "item":
                    try:
                        self._mirror_item(msg)
                    except (TypeError, ValueError, KeyError):
                        logger.exception("invalid stream item")
                elif op == "reply":
                    slot = self._pending.get(msg.get("id"))
                    if slot is not None:
                        slot["reply"] = msg
                        slot["ev"].set()
                elif op == "gap":
                    self.gaps[msg["ch"]] = self.gaps.get(msg["ch"], 0) + 1
                    self.mirror.channel(msg["ch"]).mark_gap()
        except ConnectionClosed:
            pass
        finally:
            if self._conn is conn:
                self._connected.clear()
                self._conn = None
                for slot in list(self._pending.values()):
                    slot.setdefault("reply", {"ok": False, "error": "connection closed"})
                    slot["ev"].set()
                self._schedule_reconnect()

    def _mirror_item(self, msg: dict) -> None:
        ch, step, value = msg["ch"], int(msg["step"]), msg["value"]
        ts = msg.get("timestamp_ns")
        cur = self.mirror.channel(ch)
        last = cur.latest()
        if msg.get("seed") and last is not None and last.step == step and last.timestamp_ns == ts:
            self.seed_dups += 1
            return
        if ch == "meta.session":
            previous = self.mirror.latest(ch)
            if previous is not None and previous.value != value:
                self.mirror.reset_session()
        self.mirror.put(ch, step, value, timestamp_ns=ts)

    def _send(self, obj: dict) -> None:
        data = serialization.packb(obj)
        with self._send_lock:
            conn = self._conn
            if conn is None or not self.connected:
                raise StreamConnectionError("stream hub is not connected")
            conn.send(data)
