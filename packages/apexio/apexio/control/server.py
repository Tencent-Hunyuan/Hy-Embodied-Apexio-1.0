"""Control server runtime: Robot Protocol v2 server, RPC dispatcher, HTTP health sidecar, and GIL watchdog."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from apexio.control.applier import CommandApplier
from apexio.control.authority import Authority
from apexio.control.config import TRANSPORT_KEYS, ControlConfig
from apexio.control.pipeline import ControlPipeline
from apexio.stream.bus import Stream
from apexio.stream.diagnostics import HealthReporter, build_tracer
from apexio.stream.transport import DEFAULT_WRITABLE, StreamServer
from apexio.stream.types import Telemetry
from apexio.wire.robot.protocol import (
    OP_CLEAR_GOAL,
    OP_INJECT_EVENT,
    OP_PREDICT,
    OP_SET_GOAL,
    ServerHandler,
)
from apexio.wire.robot.schema import (
    ServerMetadata,
    event_ack_to_wire,
    event_from_wire,
    goal_from_wire,
    request_from_wire,
    response_to_wire,
)
from apexio.wire.robot.server import WebSocketServerTransport

logger = logging.getLogger(__name__)


class GILWatchdog:
    """Sleeps periodically and measures wake-up lateness to detect GIL contention in the control process."""

    def __init__(self, stream=None, *, warn_ms: float = 10.0, report_s: float = 1.0) -> None:
        self.stream = stream
        self.warn_ms = warn_ms
        self.report_s = report_s
        self.warnings = 0
        self.last: dict = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> GILWatchdog:
        self._thread = threading.Thread(target=self._run, name="apexio-gil-watchdog", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        lates: list[float] = []
        t_report = time.monotonic() + self.report_s
        while not self._stop.is_set():
            t0 = time.monotonic()
            time.sleep(0.005)
            lates.append(max(0.0, time.monotonic() - t0 - 0.005))
            if time.monotonic() >= t_report:
                lates.sort()
                p99 = lates[min(len(lates) - 1, int(len(lates) * 0.99))] * 1e3
                mx = lates[-1] * 1e3
                self.last = {"gil_lag_p99_ms": p99, "gil_lag_max_ms": mx, "gil_lag_n": float(len(lates))}
                if p99 > self.warn_ms:
                    self.warnings += 1
                    logger.warning(
                        "GIL contention in control process: wake lag p99=%.2fms max=%.2fms (move compute-heavy threads "
                        "into their own process)",
                        p99,
                        mx,
                    )
                if self.stream is not None:
                    step = self.stream.head_step()
                    self.stream.put(
                        "diagnostics.telemetry", 0 if step is None else int(step), Telemetry(values=dict(self.last))
                    )
                lates = []
                t_report = time.monotonic() + self.report_s


class LifecycleState:
    """Lifecycle flags shared between the main thread and the HTTP health sidecar."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live, self._ready = True, False

    def set_ready(self, value: bool = True) -> None:
        with self._lock:
            self._ready = bool(value)

    def set_live(self, value: bool) -> None:
        with self._lock:
            self._live = bool(value)

    def is_live(self) -> bool:
        with self._lock:
            return self._live

    def is_ready(self) -> bool:
        with self._lock:
            return self._ready


class HealthSidecar:
    """HTTP sidecar serving ``GET /livez``, ``GET /readyz``, and optional ``GET /info``."""

    def __init__(
        self,
        state: LifecycleState,
        *,
        host: str,
        port: int,
        info: Callable[[], dict] | None = None,
    ) -> None:
        self.state = state
        self.host = host
        self.port = int(port)
        self.info = info
        self._server: HTTPServer | None = None

    def start(self) -> HealthSidecar:
        state, info = self.state, self.info

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                kind = "text/plain; charset=utf-8"
                if self.path == "/livez":
                    status, body = (200, b"ok") if state.is_live() else (503, b"down")
                elif self.path == "/readyz":
                    status, body = (200, b"ready") if state.is_ready() else (503, b"warmup")
                elif self.path == "/info" and info is not None:
                    try:
                        status, body = 200, json.dumps(info(), ensure_ascii=False, default=str).encode()
                        kind = "application/json; charset=utf-8"
                    except Exception as e:  # noqa: BLE001
                        logger.exception("GET /info failed")
                        status, body = 500, f"{type(e).__name__}: {e}".encode()
                else:
                    status, body = 404, b"not_found"
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = HTTPServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        threading.Thread(target=self._server.serve_forever, name="health-sidecar", daemon=True).start()
        logger.info("health sidecar on http://%s:%d", self.host, self.port)
        return self

    def shutdown(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class ControlRPCDispatcher:
    """Pure RPC op dispatcher translating Robot Protocol v2 ops onto a policy driver."""

    def __init__(self, policy: Any) -> None:
        self.policy = policy

    def handle(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        if op == OP_PREDICT:
            return response_to_wire(self.policy.predict([request_from_wire(payload)])[0])
        if op == OP_SET_GOAL:
            goal_id = str(payload.get("goal_id", ""))
            self.policy.set_goal(goal_id, goal_from_wire(payload.get("goal") or {}))
            return {"goal_set": True, "goal_id": goal_id}
        if op == OP_CLEAR_GOAL:
            cleared = payload.get("goal_id")
            cleared = str(cleared) if cleared is not None else None
            reason = str(payload.get("reason") or "manual")
            self.policy.clear_goal(goal_id=cleared, reason=reason)
            return {"goal_cleared": True, "goal_id": cleared, "reason": reason}
        if op == OP_INJECT_EVENT:
            return event_ack_to_wire(self.policy.inject_event(event_from_wire(payload)))
        raise ValueError(f"ControlRPCDispatcher received unsupported op {op!r}")


class ControlServer:
    """Top-level Robot Protocol v2 control server: WebSocket transport, ``ControlPipeline``, loopback stream,
    ``CommandApplier``, diagnostics, and optional HTTP health sidecar."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 9000,
        stream_port: int = 0,
        realtime_window_s: float = 15.0,
        gil_watchdog: bool = True,
        stream: Stream | None = None,
        authority: Authority | None = None,
        task_mode: str = "passthrough",
        start_poses: dict | None = None,
        state_fields: Any | None = None,
        hold_without_goal: bool = False,
        active_parts: dict | None = None,
        end_poses: dict | None = None,
        base_pose: str = "",
        on_action_committed: Any | None = None,
        **ws_kwargs: Any,
    ) -> None:
        self.state_fields = state_fields
        self.stream = stream or Stream(realtime_window_s=realtime_window_s)
        self.tracer = build_tracer(self.stream)
        self.authority = authority or Authority.load()
        self.pipeline = ControlPipeline(
            self.stream,
            tracer=self.tracer,
            authority=self.authority,
            task_mode=task_mode,
            start_poses=start_poses,
            hold_without_goal=hold_without_goal,
            active_parts=active_parts,
            end_poses=end_poses,
            base_pose=base_pose,
            on_action_committed=on_action_committed,
        )
        self._ws = WebSocketServerTransport(host=host, port=port, **ws_kwargs)
        self._stream_port, self._gil_watchdog = int(stream_port), gil_watchdog
        self.lifecycle = LifecycleState()
        self._health_sidecar: HealthSidecar | None = None
        self.upstream: StreamServer | None = None
        self.watchdog: GILWatchdog | None = None
        self.applier: CommandApplier | None = None
        self.health: HealthReporter | None = None

    @classmethod
    def from_config(cls, cfg: ControlConfig, *, stream=None, on_action_committed=None) -> ControlServer:
        layout = cfg.layout
        kw = {k: cfg.transport[k] for k in TRANSPORT_KEYS if k in cfg.transport}
        server = cls(
            host=cfg.host,
            port=cfg.port,
            authority=Authority.load(cfg.authority or None),
            stream_port=cfg.stream_port,
            task_mode=cfg.task_mode,
            start_poses=cfg.start_poses,
            hold_without_goal=cfg.hold_without_goal,
            active_parts=cfg.active_parts,
            end_poses=cfg.end_poses,
            stream=stream,
            state_fields=layout.state_fields if layout else None,
            base_pose=layout.base_pose if layout else "",
            on_action_committed=on_action_committed,
            **kw,
        )
        server.stream.put("meta.skills.instructions", 0, cfg.skill_instructions)
        server.stream.put("meta.skills.descriptions", 0, cfg.skill_descriptions)
        server.stream.put("meta.skills.done_images", 0, {k: Path(p).read_bytes() for k, p in cfg.done_images.items()})
        if cfg.skill_arrivals and not (layout and layout.has_base):
            raise ValueError("arrival needs a mobile base (control.layout.base)")
        base = layout.state_offsets[layout.base_pose] if layout and layout.has_base else None
        server.stream.put(
            "meta.skills.arrivals",
            0,
            {k: {**v, "slice": [base.start, base.stop]} for k, v in cfg.skill_arrivals.items()} if base else {},
        )
        return server

    def serve(self, handler: ServerHandler, *, metadata: ServerMetadata) -> None:
        self.pipeline.configure(metadata, state_fields=self.state_fields)
        self.upstream = StreamServer(self.stream, "127.0.0.1", self._stream_port, writable=DEFAULT_WRITABLE).start()
        logger.info("control stream (for apexio hub): ws://127.0.0.1:%d", self.upstream.port)
        if self._gil_watchdog:
            self.watchdog = GILWatchdog(self.stream).start()
        self.applier = CommandApplier(self.pipeline, authority=self.authority).start()
        self.health = HealthReporter(self.stream, "control").add(self.health_counters).start()
        try:
            self._ws.serve(self.pipeline.wrap_transport_handler(handler), metadata=metadata)
        finally:
            self.close()

    def serve_forever(
        self,
        policy: Any,
        *,
        health_host: str = "127.0.0.1",
        health_port: int | None = None,
        info: Callable[[], dict] | None = None,
    ) -> None:
        """Warm up ``policy``, start optional HTTP health sidecar, and serve Robot Protocol v2 requests."""
        dispatcher = ControlRPCDispatcher(policy)
        if health_port is not None and int(health_port) > 0:
            self._health_sidecar = HealthSidecar(
                self.lifecycle, host=health_host, port=int(health_port), info=info
            ).start()
        try:
            logger.info("warming up policy %s", type(policy).__name__)
            policy.warmup()
            self.lifecycle.set_ready(True)
            logger.info("policy ready; control")
            self.serve(dispatcher.handle, metadata=policy.metadata)
        finally:
            self.lifecycle.set_ready(False)
            self.lifecycle.set_live(False)
            try:
                policy.close()
            finally:
                if self._health_sidecar is not None:
                    self._health_sidecar.shutdown()
                    self._health_sidecar = None
                self.close()

    def health_counters(self) -> dict:
        out = self.pipeline.health()
        st = self.tracer.stats
        out.update(trace_errors=st.errors, spans_dropped=st.dropped)
        if self.upstream is not None:
            out.update(
                upstream_rejected_puts=self.upstream.rejected_puts,
                upstream_skipped_items=self.upstream.skipped_items,
                upstream_bad_messages=self.upstream.bad_messages,
            )
        if self.watchdog is not None:
            out["gil_warnings"] = self.watchdog.warnings
        return out

    def close(self) -> None:
        if self.health is not None:
            self.health.stop()
            self.health = None
        self._ws.close()
        if self.applier is not None:
            self.applier.stop()
            self.applier = None
        if self.watchdog is not None:
            self.watchdog.stop()
            self.watchdog = None
        self.pipeline.close()
        if self.upstream is not None:
            self.upstream.stop()
            self.upstream = None
