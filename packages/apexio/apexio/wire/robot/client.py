"""WebSocket client transport for Robot Protocol v2.

Connects to ``WebSocketServerTransport``, performs the on-connect
metadata read, and exposes ``predict`` / ``set_goal`` / ``clear_goal`` /
``inject_event`` RPCs. Transport only: what a robot loop does with the
chunks (execute ``actions[step - start_step]``, report ``executed_action``,
replan before a chunk runs out) is in ``docs/protocols/robot.md``, with a minimal
loop in ``examples/clients/minimal_loop.py`` and a complete one in
``examples/clients/ros/client.py``.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from apexio.errors import WireProtocolError
from apexio.wire._websocket import open_connection
from apexio.wire.robot import codec
from apexio.wire.robot.image_compression import compress_images_for_wire
from apexio.wire.robot.protocol import (
    OP_CLEAR_GOAL,
    OP_INJECT_EVENT,
    OP_PREDICT,
    OP_SET_GOAL,
)
from apexio.wire.robot.schema import (
    ControlRequest,
    ControlResponse,
    EventAck,
    EventSpec,
    GoalSpec,
    ServerMetadata,
    event_ack_from_wire,
    event_to_wire,
    goal_to_wire,
    metadata_from_wire,
    request_to_wire,
    response_from_wire,
)

logger = logging.getLogger(__name__)


def _wire_timing_enabled() -> bool:
    """Per-request ``[client-wire]`` timing log is opt-in (it is very chatty).

    Enable with ``APEXIO_WIRE_TIMING=1`` (also accepts true/yes/on).
    """
    return os.environ.get("APEXIO_WIRE_TIMING", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class WebSocketClientTransport:
    """Client side of the Robot Protocol v2 WebSocket transport."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = 9000,
        connect_timeout_s: float = 300.0,
        ping_interval_s: int = 20,
        ping_timeout_s: int = 20,
    ) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = codec.Packer()
        self._ws, self._metadata = self._wait_for_server(
            timeout_s=connect_timeout_s,
            ping_interval_s=ping_interval_s,
            ping_timeout_s=ping_timeout_s,
        )

    def metadata(self) -> ServerMetadata:
        return self._metadata

    def predict(self, request: ControlRequest) -> ControlResponse:
        timing: dict[str, Any] = {}
        t0 = time.perf_counter()
        payload = request_to_wire(request)
        timing["build_wire_ms"] = (time.perf_counter() - t0) * 1000.0
        msg = {
            "op": OP_PREDICT,
            "request_id": str(request.request_id),
            "payload": payload,
        }
        response_payload = self._call(msg, timing=timing)
        response = response_from_wire(response_payload)
        self._log_predict_timing(request.request_id, timing, response)
        return response

    def set_goal(self, goal_id: str, goal: GoalSpec) -> None:
        msg = {
            "op": OP_SET_GOAL,
            "request_id": str(goal_id),
            "payload": {"goal_id": str(goal_id), "goal": goal_to_wire(goal)},
        }
        self._call(msg)

    def clear_goal(self, goal_id: str | None = None, reason: str = "manual") -> None:
        request_id = str(goal_id) if goal_id is not None else "clear_goal"
        msg = {
            "op": OP_CLEAR_GOAL,
            "request_id": request_id,
            "payload": {"goal_id": goal_id, "reason": str(reason)},
        }
        self._call(msg)

    def inject_event(self, event: EventSpec) -> EventAck:
        msg = {
            "op": OP_INJECT_EVENT,
            "request_id": f"event-{time.time_ns()}",
            "payload": event_to_wire(event),
        }
        response = self._call(msg)
        return event_ack_from_wire(response or {})

    def close(self) -> None:
        try:
            self._ws.close()
        except Exception:
            logger.debug("WebSocketClientTransport.close() raised; ignoring", exc_info=True)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    @staticmethod
    def _log_predict_timing(request_id: str, timing: dict[str, Any], response: ControlResponse) -> None:
        if not _wire_timing_enabled():
            return
        server = getattr(response, "server_timing", None) or {}
        server_total_ms = float(server.get("total") or 0.0) * 1000.0
        # Server-side transport phases injected by WebSocketServerTransport.
        # These live OUTSIDE the handler "total", so historically they were
        # lumped into net+ovh.  Break them out to isolate true network time.
        srv_unpack_ms = float(server.get("wire_unpack") or 0.0) * 1000.0
        srv_decode_ms = float(server.get("wire_decode") or 0.0) * 1000.0
        srv_dispatch_ms = float(server.get("wire_dispatch") or 0.0) * 1000.0
        wire_rt_ms = float(timing.get("wire_roundtrip_ms", 0.0))
        send_ms = float(timing.get("send_ms", 0.0))
        recv_ms = float(timing.get("recv_ms", 0.0))
        net_ovh_ms = wire_rt_ms - server_total_ms
        # srv_dispatch already CONTAINS the handler "total" (it wraps the whole
        # dispatch incl. inference), so pure network = wire_rt minus everything
        # the server can account for: unpack + decode + dispatch.  Whatever is
        # left is real network transfer + server pack/send + executor handoff.
        pure_net_ms = wire_rt_ms - srv_unpack_ms - srv_decode_ms - srv_dispatch_ms
        jpeg = f" jpeg={timing['jpeg_ms']:.2f}ms" if "jpeg_ms" in timing else ""
        logger.info(
            "[client-wire] req=%s build_wire=%.2fms pack=%.2fms%s "
            "wire_rt=%.2fms (send=%.2fms recv=%.2fms) "
            "server=%.2fms net+ovh=%.2fms "
            "[srv_unpack=%.2fms srv_decode=%.2fms srv_dispatch=%.2fms pure_net=%.2fms] "
            "unpack=%.2fms req=%.1fKB resp=%.1fKB",
            request_id,
            float(timing.get("build_wire_ms", 0.0)),
            float(timing.get("pack_ms", 0.0)),
            jpeg,
            wire_rt_ms,
            send_ms,
            recv_ms,
            server_total_ms,
            net_ovh_ms,
            srv_unpack_ms,
            srv_decode_ms,
            srv_dispatch_ms,
            pure_net_ms,
            float(timing.get("unpack_ms", 0.0)),
            float(timing.get("req_bytes", 0)) / 1024.0,
            float(timing.get("resp_bytes", 0)) / 1024.0,
        )

    def _call(self, msg: dict[str, Any], *, timing: dict[str, Any] | None = None) -> dict[str, Any]:
        t = timing if timing is not None else {}
        # Only JPEG-compress when the server advertised a bandwidth-constrained
        # link.  Default "raw" ships uint8 ndarrays straight through msgpack,
        # so the client spends zero CPU on JPEG encode (local / fast intranet).
        if self._metadata.wire_image_format == "jpeg":
            t0 = time.perf_counter()
            msg = compress_images_for_wire(msg)
            t["jpeg_ms"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        packed = self._packer.pack(msg)
        t["pack_ms"] = (time.perf_counter() - t0) * 1000.0
        t["req_bytes"] = len(packed)
        t0 = time.perf_counter()
        self._ws.send(packed)
        t_after_send = time.perf_counter()
        raw = self._ws.recv()
        t_after_recv = time.perf_counter()
        t["send_ms"] = (t_after_send - t0) * 1000.0
        t["recv_ms"] = (t_after_recv - t_after_send) * 1000.0
        t["wire_roundtrip_ms"] = (t_after_recv - t0) * 1000.0
        t["resp_bytes"] = len(raw) if isinstance(raw, (bytes, bytearray)) else 0
        if isinstance(raw, str):
            raise WireProtocolError(f"Server transport error:\n{raw}")
        t0 = time.perf_counter()
        envelope = codec.unpackb(raw)
        t["unpack_ms"] = (time.perf_counter() - t0) * 1000.0
        if not isinstance(envelope, dict):
            raise WireProtocolError(f"Malformed server response: {type(envelope).__name__}")
        if envelope.get("status") != "ok":
            err = envelope.get("error") or {}
            raise WireProtocolError(
                f"Server returned error op={envelope.get('op')!r} "
                f"request_id={envelope.get('request_id')!r}: {err.get('message')}"
            )
        return envelope.get("data") or {}

    def _wait_for_server(
        self,
        *,
        timeout_s: float,
        ping_interval_s: int,
        ping_timeout_s: int,
    ) -> tuple[Any, ServerMetadata]:
        logger.info("Waiting for server at %s ...", self._uri)
        start_time = time.time()
        while True:
            if time.time() - start_time > timeout_s:
                raise TimeoutError(f"Failed to connect to server at {self._uri} within {timeout_s}s")
            try:
                conn = open_connection(
                    self._uri,
                    compression=None,
                    max_size=None,
                    open_timeout=150,
                    ping_interval=ping_interval_s,
                    ping_timeout=ping_timeout_s,
                    proxy=None,  # robot-side links are direct; the process's HTTP(S)_PROXY is for its other calls
                )
                metadata_payload = codec.unpackb(conn.recv())
                logger.info("Connected to server at %s", self._uri)
                return conn, metadata_from_wire(metadata_payload)
            except ConnectionRefusedError:
                logger.info("Still waiting for server %s ...", self._uri)
                time.sleep(2)
