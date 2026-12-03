"""Console HTTP + WebSocket server: serves static assets, REST snapshots, and live WS timeline pushes on one port."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import mimetypes
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import serve as ws_serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from apexio.console.asr import ASRClient
from apexio.console.config import ConsoleConfig
from apexio.console.operator_bridge import OperatorBridge
from apexio.console.status_panel import LiveStatusPanel
from apexio.console.timeline_view import StepTimelineView

logger = logging.getLogger(__name__)
CHANNELS = [
    "obs.*",
    "policy.output",
    "control.*",
    "system.event",
    "cognition_sys2.task",
    "trigger.*",
    "diagnostics.trace",
    "diagnostics.telemetry",
    "meta.*",
]

_STATIC = Path(__file__).resolve().parent / "static"


def _json_response(obj: Any, status: int = 200) -> Response:
    body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
    headers = Headers(
        [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
        ]
    )
    return Response(status, "OK" if status == 200 else "Not Found", headers, body)


def _file_response(path: Path) -> Response:
    if not path.is_file():
        return _json_response({"error": "not found", "path": str(path)}, 404)
    body = path.read_bytes()
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    headers = Headers([("Content-Type", ctype), ("Content-Length", str(len(body))), ("Cache-Control", "no-store")])
    return Response(200, "OK", headers, body)


class ConsoleServer:
    def __init__(
        self,
        panel: LiveStatusPanel,
        operator: OperatorBridge,
        *,
        host: str = "127.0.0.1",
        port: int = 8800,
        poll_s: float = 0.1,
        static_dir: Path | None = None,
        view: StepTimelineView | None = None,
        asr_client: ASRClient | None = None,
        voice_audio: bool = False,
        replay: bool = False,
    ) -> None:
        self.replay = replay
        self.panel = panel
        self.operator = operator
        self.view = view or StepTimelineView(panel.stream)
        self.asr_client = asr_client or ASRClient()
        self.host, self.port = host, int(port)
        self.poll_s = float(poll_s)
        self.static = Path(static_dir) if static_dir else _STATIC
        self.clients = 0
        self.voice_audio = voice_audio
        self._tasks: set = set()

    def push_snapshot(self, sent: dict | None = None) -> dict:
        stream = {"stream": self.view.build()} if sent is None else self.view.delta(sent)
        return {"t": time.time_ns(), "session": self.panel.session(), **stream, "live": self.panel.live_snapshot()}

    def process_request(self, _conn, request) -> Response | None:  # noqa: ANN001
        parts = urlsplit(request.path)
        path, query = parts.path, parse_qs(parts.query)
        if path == "/ws":
            return None
        if path in ("/", "/index.html"):
            return _file_response(self.static / "index.html")
        if path.startswith("/static/"):
            name = path[len("/static/") :]
            target = (self.static / name).resolve()
            if not target.is_relative_to(self.static.resolve()):
                return _json_response({"error": "forbidden"}, 404)
            return _file_response(target)
        if path == "/api/snapshot":
            return _json_response(self.push_snapshot())
        if path == "/api/stream":
            return _json_response(self.view.build())
        if path == "/api/step":
            return _json_response(self.view.inspect(int((query.get("step") or ["0"])[0])))
        if path == "/api/meta":
            return _json_response(
                {
                    "mode": "replay" if self.replay else "live",
                    "task_mode": self.panel.task_mode,
                    "head_step": self.panel.stream.head_step(),
                    "source": self.panel.source,
                }
            )
        if path.startswith("/api/frame/"):
            cam = path[len("/api/frame/") :]
            raw = (query.get("step") or [None])[0]
            want = None if raw in (None, "") else int(float(raw))
            it = self.view.frame_at(cam, want)
            if it is None and want is None:
                data = self.panel.frame_bytes(cam)
            else:
                data = getattr(it.value, "jpeg", None) if it is not None else None
            if data is None:
                return _json_response({"error": f"no frame for {cam!r} at or before step {want}"}, 404)
            headers = Headers(
                [
                    ("Content-Type", "image/jpeg"),
                    ("Content-Length", str(len(data))),
                    ("Cache-Control", "no-store"),
                    ("X-Apexio-Step", str(it.step if it is not None else "")),
                ]
            )
            return Response(200, "OK", headers, data)
        if path == "/api/health":
            return _json_response({"ok": True, "clients": self.clients})
        return _json_response({"error": "not found", "path": path}, 404)

    async def _handler(self, conn) -> None:  # noqa: ANN001
        self.clients += 1
        logger.info("console client connected: %s (total=%d)", conn.remote_address, self.clients)
        try:
            await asyncio.gather(self._push(conn), self._recv(conn))
        except ConnectionClosed:
            pass
        finally:
            self.clients = max(0, self.clients - 1)
            logger.info("console client disconnected (total=%d)", self.clients)

    async def _push(self, conn) -> None:  # noqa: ANN001
        sent: dict = {}
        while True:
            try:
                t0 = time.monotonic()
                snap = await asyncio.get_running_loop().run_in_executor(None, self.push_snapshot, sent)
                t1 = time.monotonic()
                await conn.send(json.dumps(snap, ensure_ascii=False, default=str))
                if time.monotonic() - t0 > 0.5:
                    logger.warning(
                        "slow push: snapshot %.2f s, json+send %.2f s, clients %d",
                        t1 - t0,
                        time.monotonic() - t1,
                        self.clients,
                    )
            except ConnectionClosed:
                return
            except Exception:
                logger.exception("snapshot failed")
            await asyncio.sleep(self.poll_s)

    async def _recv(self, conn) -> None:  # noqa: ANN001
        async for raw in conn:
            try:
                msg = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
            op = msg.get("op")
            if op == "asr":
                task = asyncio.create_task(self._asr(conn, msg))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
                continue
            reply: dict
            try:
                if self.replay and op in ("input", "presence", "task", "control", "trigger_config"):
                    reply = {"error": "a recorded session: nothing to send commands to"}
                elif op == "input":
                    reply = self.operator.submit(msg.get("text"))
                elif op == "presence":
                    reply = self.operator.presence(str(msg.get("mark", "")))
                elif op == "task":
                    reply = self.operator.task(str(msg.get("action", "")))
                elif op == "control":
                    reply = self.operator.control(str(msg.get("kind", "")))
                elif op == "trigger_config":
                    reply = self.operator.trigger_config(msg.get("cfg") or {})
                elif op == "step":
                    reply = self.view.inspect(int(msg.get("step", 0)))
                elif op == "ping":
                    reply = {"pong": True}
                elif op == "lag":
                    logger.warning(
                        "browser stall: %s %s ms (msg %s bytes, hidden=%s, step %s)",
                        msg.get("kind"),
                        msg.get("ms"),
                        msg.get("size"),
                        msg.get("hidden"),
                        msg.get("step"),
                    )
                    continue
                else:
                    reply = {"error": f"unknown op {op!r}"}
            except Exception as exc:
                logger.exception("console op %s failed", op)
                reply = {"error": repr(exc)}
            await conn.send(
                json.dumps({"op": "reply", "req": msg.get("req"), "result": reply}, ensure_ascii=False, default=str)
            )

    async def _asr(self, conn, msg: dict) -> None:  # noqa: ANN001
        audio, mime = str(msg.get("audio") or ""), str(msg.get("mime") or "")
        try:
            if self.voice_audio:
                reply: dict = {"sent": self.operator.submit_audio(audio, mime)}
            else:
                reply = await asyncio.get_running_loop().run_in_executor(None, self.asr_client.transcribe, audio, mime)
        except Exception as exc:
            logger.exception("console asr failed")
            reply = {"error": repr(exc)}
        try:
            await conn.send(json.dumps({"op": "reply", "req": msg.get("req"), "result": reply}, ensure_ascii=False))
        except ConnectionClosed:
            pass

    async def serve_async(self, ready: asyncio.Event | None = None, stop: asyncio.Event | None = None) -> None:
        async def watch_loop() -> None:
            while True:
                t = time.monotonic()
                await asyncio.sleep(0.2)
                if time.monotonic() - t > 0.7:
                    logger.warning(
                        "console event loop stalled %.2f s (clients %d)", time.monotonic() - t - 0.2, self.clients
                    )

        watcher = asyncio.create_task(watch_loop())
        self._tasks.add(watcher)
        async with ws_serve(
            self._handler,
            self.host,
            self.port,
            process_request=self.process_request,
            max_size=16 * 2**20,
            compression=None,
        ):
            logger.info(
                "apexio console on http://%s:%d  (stream=%s)", self.host, self.port, self.panel.source or "in-process"
            )
            if ready is not None:
                ready.set()
            if stop is not None:
                await stop.wait()
            else:
                await asyncio.Future()

    def serve(self) -> None:
        asyncio.run(self.serve_async())


def build_server(
    cfg: ConsoleConfig | None = None, *, stream=None, panel: LiveStatusPanel | None = None
) -> ConsoleServer:
    """Assembly: configuration -> (open the stream) -> panel + operator + server."""
    cfg = cfg or ConsoleConfig()
    asr_client = ASRClient(cfg.speech)
    if stream is None:
        stream = _open_stream(cfg)
    if panel is None:
        panel = LiveStatusPanel(stream, task_mode=cfg.task_mode, source=cfg.stream_url or cfg.session_dir)
    if cfg.stream_url and not cfg.session_dir:
        from apexio.stream.diagnostics import publish_run

        publish_run(stream, "console", console=dataclasses.asdict(cfg))
    if cfg.speech.tts_enabled and cfg.stream_url and not cfg.session_dir:
        if not asr_client.api_key():
            logger.info("console tts off: no speech key in $%s", cfg.speech.api_key_env)
        elif not cfg.speech.tts_url or not cfg.speech.tts_model:
            logger.info("console tts off: console.speech.tts_url / tts_model not configured")
        else:
            from apexio.console.tts import TTSSynthesizer

            TTSSynthesizer(stream, cfg.speech).start()
            logger.info(
                "console tts on: cognition_sys2 say -> paplay (PULSE_SINK=%s)", os.environ.get("PULSE_SINK", "default")
            )
    voice_audio = cfg.speech.voice_input == "audio"
    if voice_audio and cfg.task_mode != "event":
        logger.warning("console.speech.voice_input=audio needs console.task_mode=event; falling back to asr")
        voice_audio = False
    logger.info("console voice input: %s", "audio -> cognition_sys2" if voice_audio else "asr -> text")
    return ConsoleServer(
        panel,
        OperatorBridge(stream, task_mode=cfg.task_mode),
        host=cfg.host,
        port=cfg.port,
        poll_s=cfg.poll_s,
        view=StepTimelineView(
            stream, **({"max_steps": 10**8, "max_items": 10**8, "max_images": 10**8} if cfg.session_dir else {})
        ),
        asr_client=asr_client,
        voice_audio=voice_audio,
        replay=bool(cfg.session_dir),
    )


def _open_stream(cfg: ConsoleConfig):
    if cfg.session_dir:
        from apexio.stream.replay import load_session
        from apexio.stream.store import SessionReader

        n = len(SessionReader(cfg.session_dir).sessions())
        logger.info(
            "console reading recorded session %s (client session %d of %d)",
            cfg.session_dir,
            cfg.session_index,
            max(n, 1),
        )
        return load_session(cfg.session_dir, session=cfg.session_index)
    if cfg.stream_url:
        from apexio.stream.transport import RemoteStream

        return RemoteStream(cfg.stream_url, subscribe=CHANNELS)
    raise SystemExit("console needs --stream ws://host:port, a --profile with a control hub, or --session DIR")
