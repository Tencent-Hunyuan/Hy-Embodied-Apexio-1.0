"""WebSocket server transport for Robot Protocol v2.

The transport owns wire-format only:

* Frame is msgpack with ``apexio.wire.robot.codec`` extension for ndarrays.
* Each inbound message has shape ``{"op": str, "request_id": str, "payload": dict}``.
* Each outbound response has shape ``{"op": str, "request_id": str,
  "status": "ok" | "error", "data" | "error": ...}``.
* On connect the server proactively sends ``ServerMetadata`` so the client
  can run hash-checks before issuing the first RPC.

Dispatch is a static table — no string if/else in the request path.  A
handler returning a non-mapping is wrapped into ``{"data": value}``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import Any

import websockets.asyncio.server
import websockets.frames

from apexio.wire.robot import codec
from apexio.wire.robot.image_compression import decompress_images_from_wire
from apexio.wire.robot.protocol import (
    OP_CLEAR_GOAL,
    OP_INJECT_EVENT,
    OP_PING,
    OP_PREDICT,
    OP_SET_GOAL,
    ServerHandler,
)
from apexio.wire.robot.schema import (
    PROTOCOL_VERSION,
    ServerMetadata,
    metadata_to_wire,
)

logger = logging.getLogger(__name__)


# Default thread-pool size for parallel JPEG decode on incoming RPCs.
# Capped at the number of physical cores available, which is ample
# headroom for a multi-frame history (H × N_cam ≈ 16×2..7 = 32..112
# JPEG buffers per RPC).  Override via the ``decode_workers`` kwarg.
def _default_decode_workers() -> int:
    cpu = os.cpu_count() or 4
    return max(2, min(cpu, 8))


class WebSocketServerTransport:
    """Hosts a Robot Protocol v2 server over WebSocket."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 9000,
        idle_timeout_s: float = -1.0,
        status_interval_s: float = 30.0,
        decode_workers: int | None = None,
        max_message_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self._host = host
        self._port = int(port)
        self._idle_timeout_s = float(idle_timeout_s)
        self._status_interval_s = max(1.0, float(status_interval_s))
        self._max_message_bytes = int(max_message_bytes)
        if self._max_message_bytes <= 0:
            raise ValueError(f"max_message_bytes must be positive, got {max_message_bytes}")
        self._started_at = time.time()
        self._last_active = self._started_at
        self._active_connections = 0
        self._request_count = 0
        self._handler: ServerHandler | None = None
        self._metadata_wire: dict[str, Any] = {}
        self._handler_executor: ThreadPoolExecutor | None = None
        # Parallel JPEG decode pool — shared across all connections.
        # Created lazily on first use so import time stays cheap and we
        # never spin up threads in unit-test fixtures that never serve.
        self._decode_pool_size = int(decode_workers) if decode_workers is not None else _default_decode_workers()
        self._decode_pool: ThreadPoolExecutor | None = None
        # Whether inbound payloads carry JPEG-encoded image fields that must be
        # decoded.  Set from ``ServerMetadata.wire_image_format`` in ``serve()``;
        # "raw" links skip the decode tree-walk entirely.
        self._decode_images = False
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def _get_decode_pool(self) -> ThreadPoolExecutor:
        if self._decode_pool is None:
            self._decode_pool = ThreadPoolExecutor(
                max_workers=self._decode_pool_size,
                thread_name_prefix="ws-jpeg-decode",
            )
        return self._decode_pool

    # ------------------------------------------------------------------ #
    # Server-side
    # ------------------------------------------------------------------ #

    def serve(self, handler: ServerHandler, *, metadata: ServerMetadata) -> None:
        if metadata.protocol_version != PROTOCOL_VERSION:
            raise ValueError(
                f"Server metadata protocol_version={metadata.protocol_version!r} "
                f"does not match transport version {PROTOCOL_VERSION!r}"
            )
        self._handler = handler
        self._metadata_wire = metadata_to_wire(metadata)
        self._decode_images = str(getattr(metadata, "wire_image_format", "raw")) == "jpeg"
        asyncio.run(self._run())

    def close(self) -> None:  # pragma: no cover — handled by asyncio shutdown
        if self._decode_pool is not None:
            self._decode_pool.shutdown(wait=False, cancel_futures=True)
            self._decode_pool = None
        if self._handler_executor is not None:
            self._handler_executor.shutdown(wait=False, cancel_futures=True)
            self._handler_executor = None

    def _get_handler_executor(self) -> ThreadPoolExecutor:
        if self._handler_executor is None:
            self._handler_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="ws-handler",
            )
        return self._handler_executor

    async def _run(self) -> None:
        async with websockets.asyncio.server.serve(
            self._handle_connection,
            self._host,
            self._port,
            compression=None,
            max_size=self._max_message_bytes,
        ) as server:
            self._started_at = time.time()
            self._last_active = self._started_at
            logger.info(
                "Websocket server listening on ws://%s:%d; waiting for clients",
                self._host,
                self._port,
            )
            heartbeat = asyncio.create_task(self._status_heartbeat())
            try:
                if self._idle_timeout_s > 0:
                    await self._idle_watchdog(server)
                else:
                    await server.serve_forever()
            finally:
                heartbeat.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat
                logger.info("Websocket server stopped")

    async def _status_heartbeat(self) -> None:
        while True:
            await asyncio.sleep(self._status_interval_s)
            now = time.time()
            logger.info(
                "Control status: uptime=%.0fs active_connections=%d requests=%d idle=%.0fs bind=%s:%d",
                now - self._started_at,
                self._active_connections,
                self._request_count,
                now - self._last_active,
                self._host,
                self._port,
            )

    async def _idle_watchdog(self, server: Any) -> None:
        while True:
            await asyncio.sleep(5)
            if time.time() - self._last_active > self._idle_timeout_s:
                logger.info(
                    "Idle timeout %.1fs reached, shutting down WebSocketServerTransport.",
                    self._idle_timeout_s,
                )
                server.close()
                await server.wait_closed()
                break

    async def _handle_connection(self, websocket: websockets.asyncio.server.ServerConnection) -> None:
        if self._handler is None:
            raise RuntimeError("WebSocketServerTransport.serve() must run before connections")
        remote = websocket.remote_address
        self._active_connections += 1
        self._last_active = time.time()
        logger.info(
            "Connection from %s opened; active_connections=%d",
            remote,
            self._active_connections,
        )
        packer = codec.Packer()
        decode_pool = self._get_decode_pool() if self._decode_images else None
        handler_executor = self._get_handler_executor()
        try:
            # Send server metadata on connect.  Hash-check happens client-side.
            await websocket.send(packer.pack(self._metadata_wire))

            while True:
                try:
                    raw = await websocket.recv()
                    t_recv_done = time.perf_counter()
                    self._last_active = time.time()
                    req_bytes = len(raw) if isinstance(raw, (bytes, bytearray)) else 0
                    msg = codec.unpackb(raw)
                    t_unpack_done = time.perf_counter()
                    if self._decode_images:
                        msg = decompress_images_from_wire(msg, executor=decode_pool)
                    t_decode_done = time.perf_counter()
                    loop = asyncio.get_running_loop()
                    response = await loop.run_in_executor(handler_executor, self._dispatch, msg)
                    t_dispatch_done = time.perf_counter()
                    # Inject transport-phase timings (known before packing) into the
                    # response so the client can subtract them from net+ovh.
                    self._inject_transport_timing(
                        response,
                        {
                            "wire_unpack": (t_unpack_done - t_recv_done),
                            "wire_decode": (t_decode_done - t_unpack_done),
                            "wire_dispatch": (t_dispatch_done - t_decode_done),
                        },
                    )
                    packed = packer.pack(response)
                    t_pack_done = time.perf_counter()
                    await websocket.send(packed)
                    t_send_done = time.perf_counter()
                    logger.info(
                        "[server-wire] req_id=%s req=%.1fKB resp=%.1fKB "
                        "unpack=%.2fms decode=%.2fms dispatch=%.2fms pack=%.2fms send=%.2fms",
                        str(msg.get("request_id", "?")) if isinstance(msg, dict) else "?",
                        req_bytes / 1024.0,
                        len(packed) / 1024.0,
                        (t_unpack_done - t_recv_done) * 1000.0,
                        (t_decode_done - t_unpack_done) * 1000.0,
                        (t_dispatch_done - t_decode_done) * 1000.0,
                        (t_pack_done - t_dispatch_done) * 1000.0,
                        (t_send_done - t_pack_done) * 1000.0,
                    )
                except websockets.ConnectionClosed:
                    logger.info("Connection from %s closed", remote)
                    break
                except Exception:
                    logger.exception("Internal server transport error")
                    await websocket.send(traceback.format_exc())
                    await websocket.close(
                        code=websockets.frames.CloseCode.INTERNAL_ERROR,
                        reason="Internal server error.",
                    )
                    raise
        finally:
            self._active_connections = max(0, self._active_connections - 1)
            logger.info(
                "Connection from %s cleaned up; active_connections=%d",
                remote,
                self._active_connections,
            )

    def _dispatch(self, msg: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(msg, dict):
            logger.warning("Rejected non-dict frame: type=%s", type(msg).__name__)
            return self._error("", "?", f"Frame must be a dict, got {type(msg).__name__}")
        op = str(msg.get("op", ""))
        request_id = str(msg.get("request_id", ""))
        payload = msg.get("payload") or {}

        if op == OP_PING:
            return {"op": OP_PING, "request_id": request_id, "status": "ok", "data": {}}

        if op not in _DISPATCH_TABLE:
            logger.warning("Rejected unsupported op=%s request_id=%s", op, request_id)
            return self._error(op, request_id, f"Unsupported op {op!r}")

        self._request_count += 1
        started = time.perf_counter()
        logger.info(
            "RPC start op=%s request_id=%s active_connections=%d total_requests=%d",
            op,
            request_id,
            self._active_connections,
            self._request_count,
        )
        assert self._handler is not None  # serve() sets it before the first connection
        try:
            data = self._handler(op, payload)
        except Exception as e:  # noqa: BLE001 - we surface the message
            logger.exception("handler op=%s request_id=%s failed", op, request_id)
            return self._error(op, request_id, str(e))

        latency_ms = (time.perf_counter() - started) * 1000.0
        logger.info("RPC ok op=%s request_id=%s latency_ms=%.1f", op, request_id, latency_ms)
        if not isinstance(data, dict):
            data = {"value": data}
        return {"op": op, "request_id": request_id, "status": "ok", "data": data}

    @staticmethod
    def _inject_transport_timing(response: Any, phases: dict[str, float]) -> None:
        """Merge transport-phase seconds into ``data.server_timing`` in place.

        Best-effort: only mutates well-formed predict responses that already
        carry a ``server_timing`` mapping so the client can attribute the
        net+ovh gap to server-side (de)serialization vs. actual network time.
        """
        if not isinstance(response, dict):
            return
        data = response.get("data")
        if not isinstance(data, dict):
            return
        timing = data.get("server_timing")
        if not isinstance(timing, dict):
            timing = {}
            data["server_timing"] = timing
        timing.update(phases)

    @staticmethod
    def _error(op: str, request_id: str, message: str) -> dict[str, Any]:
        return {
            "op": op,
            "request_id": request_id,
            "status": "error",
            "error": {"message": message},
        }


# Static dispatch whitelist; transport does not interpret payloads.
_DISPATCH_TABLE = {
    OP_CLEAR_GOAL,
    OP_INJECT_EVENT,
    OP_PREDICT,
    OP_SET_GOAL,
}
