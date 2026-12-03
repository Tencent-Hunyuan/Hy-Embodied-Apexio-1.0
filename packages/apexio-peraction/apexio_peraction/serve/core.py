"""``PerActionServer``: policy protocol v3 server (``apexio.wire.policy``) over one WebSocket connection."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from apexio.wire import array_codec
from apexio.wire.policy import (
    ERR_BUSY,
    ERR_INTERNAL,
    ERR_OBS_VALIDATION,
    ERR_UNKNOWN_TYPE,
    MSG_ACTION,
    MSG_ERROR,
    MSG_OBS,
    MSG_PING,
    MSG_PONG,
    MSG_PREDICTION,
    MSG_PREDICTION_ACK,
    MSG_RESET,
    MSG_RESET_ACK,
    PROTOCOL_VERSION,
    aux_payload,
    handshake_payload,
)
from apexio_peraction.inference.preprocessor import (
    ObservationPreprocessor,
    ObservationValidationError,
    camera_key,
)
from apexio_peraction.serve.config import ServeConfig, ServerBindConfig

logger = logging.getLogger(__name__)
_MAX_ACTION_COUNT = 64
MAX_MESSAGE_BYTES = 32 * 1024 * 1024

__all__ = [
    "MAX_MESSAGE_BYTES",
    "PerActionServer",
    "build_server_from_config",
    "resolve_serve_config",
]


def _action_count(obs: dict) -> int:
    raw = obs.pop("count", 1)
    try:
        count = int(raw)
    except (TypeError, ValueError) as exc:
        raise ObservationValidationError(f"count must be a positive integer, got {raw!r}") from exc
    if count < 1 or count > _MAX_ACTION_COUNT:
        raise ObservationValidationError(f"count must be between 1 and {_MAX_ACTION_COUNT}, got {count}")
    return count


def _as_serve_config(cfg: Any) -> ServeConfig:
    if isinstance(cfg, ServeConfig):
        return cfg
    if cfg is None:
        return ServeConfig()
    # Accept a merged OmegaConf config in tests or legacy callers by extracting known serve keys.
    from apexio_peraction.config import to_plain

    plain = to_plain(cfg)
    if isinstance(plain, dict):
        known = {"checkpoint_dir", "device", "cognition_sys1_url", "server", "inference", "optimization"}
        return ServeConfig.from_dict({k: v for k, v in plain.items() if k in known})
    return ServeConfig()


class PerActionServer:
    """The policy protocol around a :class:`PerActionInferenceEngine`."""

    def __init__(
        self,
        engine,
        cfg: ServeConfig | Any = None,
        readiness_token: str | None = None,
        run_dir: str | None = None,
        checkpoint_file: str | None = None,
        *,
        training_cfg: Any = None,
    ):
        self.engine = engine
        self.serve_cfg: ServeConfig = _as_serve_config(cfg)
        self.training_cfg = training_cfg if training_cfg is not None else cfg
        self.cfg = self.serve_cfg
        self.readiness_token = readiness_token
        self.run_dir, self.checkpoint_file = run_dir, checkpoint_file
        self._info: bytes | None = None
        self._policy: Any = None
        self._observation_preprocessor: Any = None
        self._served = 0
        self._prediction_tag: Any = None
        self._prediction_out: dict[str, Any] | None = None
        self._prediction_awaiting_tag: Any = None
        self._instruction: str | None = None
        self._client: Any = None

    def _ready(self) -> None:
        if self._policy is not None:
            return
        from apexio_peraction.inference.runner import ActionChunkRunner

        horizon = self.serve_cfg.inference.inference_horizon
        self._policy = ActionChunkRunner(engine=self.engine, inference_horizon=horizon)
        self._observation_preprocessor = ObservationPreprocessor.from_model(self.engine.model.cfg)
        pre = self._observation_preprocessor
        logger.info("[obs] every camera center-cropped and resized to %dx%d", pre.img_height, pre.img_width)

    def _capabilities(self) -> list[str]:
        core = self.engine.model
        caps = ["state", "vision_realized", "predicted_state", "vision_prediction"]
        if core.readout.has_progress:
            caps.append("progress")
        return caps + ["vision_intent"]

    def handshake(self) -> dict:
        self._ready()
        core, body = self.engine.model.cfg, self.engine.transform.embodiment
        fps = getattr(getattr(self.training_cfg, "data", None), "target_fps", None)
        pong = handshake_payload(
            capabilities=self._capabilities(),
            action_dim=core.layout.action_dim,
            state_dim=core.layout.state_dim,
            gripper_dims=core.layout.resolved_gripper_dims(),
            state_gripper_dims=body.state_gripper_dims,
            state_fields=[(f.name, f.stop - f.start) for f in body.state],
            action_fields=[(f.name, f.stop - f.start) for f in body.action],
            cameras=[camera_key(name) for name in core.vision.cameras],
            image_size=(self._observation_preprocessor.img_height, self._observation_preprocessor.img_width),
            frame_offsets=core.layout.frame_offsets,
            control_fps=None if fps is None else float(fps),
            embodiment=self.engine.transform.name,
        )
        if self.readiness_token is not None:
            pong["readiness_token"] = self.readiness_token
        return pong

    def http_get(self, path: str) -> tuple[int, str, bytes] | None:
        import json

        from apexio_peraction.data.deploy_info import frame_path
        from apexio_peraction.serve.info import FRAMES_PREFIX, INFO_PATH, build_info

        path = path.split("?", 1)[0]
        if path == INFO_PATH:
            if self._info is None:
                info = build_info(
                    pong=self.handshake(),
                    embodiment=getattr(getattr(self.engine, "transform", None), "embodiment", None),
                    serve_cfg=self.serve_cfg,
                    training_cfg=self.training_cfg,
                    run_dir=self.run_dir,
                    checkpoint_file=self.checkpoint_file,
                )
                self._info = json.dumps(info, ensure_ascii=False).encode()
            return 200, "application/json; charset=utf-8", self._info
        if path.startswith(FRAMES_PREFIX):
            file = frame_path(self.run_dir, path[len(FRAMES_PREFIX) :]) if self.run_dir else None
            if file is None:
                return 404, "text/plain; charset=utf-8", b"no such frame"
            with open(file, "rb") as f:
                return 200, "image/jpeg", f.read()
        return None

    def predict(self, obs: dict) -> dict:
        from apexio_peraction.inference.timing import span

        self._ready()
        instruction = obs.get("instruction") or ""
        if self._instruction is not None and instruction != self._instruction:
            logger.info("instruction changed: new episode")
            self.reset()
        self._instruction = instruction
        count = _action_count(obs)
        aux_req = obs.pop("aux", None)
        prediction = aux_req is not None and bool(aux_req.get("prediction"))
        include_intent = aux_req is not None and bool(aux_req.get("intent"))
        defer_prediction = aux_req is not None and bool(aux_req.get("defer_prediction"))
        started = time.monotonic()
        with span("preprocess"):
            obs = self._observation_preprocessor.preprocess(obs)
        with span("policy"):
            actions, aux = self._policy.predict(
                obs, count, aux=aux_req is not None, with_prediction=prediction, include_intent=include_intent
            )
        latency_ms = round((time.monotonic() - started) * 1000, 2)
        self._served += count
        reply: dict[str, Any] = {
            "action": actions[0].tolist(),
            "step": self._served,
            "latency_ms": latency_ms,
            "actions": [a.tolist() for a in actions],
        }
        if aux_req is not None:
            if aux is not None:
                reply["aux"] = aux_payload(aux, aux_req.get("tag"))
                if prediction and defer_prediction:
                    self._prediction_awaiting_tag = aux_req.get("tag")
                    self._prediction_tag = None
                else:
                    self._prediction_awaiting_tag = None
                    self._prediction_tag = aux_req.get("tag") if prediction else None
            if self._prediction_out is not None:
                reply["aux_prediction"], self._prediction_out = self._prediction_out, None
        return reply

    def run_deferred_prediction(self, committed_actions=None, tag=None) -> None:
        if tag is None:
            tag, self._prediction_tag = self._prediction_tag, None
        else:
            if self._prediction_awaiting_tag is not None and tag != self._prediction_awaiting_tag:
                logger.debug("ignoring prediction tag %r (awaiting %r)", tag, self._prediction_awaiting_tag)
                return
            self._prediction_awaiting_tag = None
            self._prediction_tag = None
        if tag is None:
            return
        started = time.monotonic()
        try:
            actions = None if committed_actions is None else np.asarray(committed_actions, dtype=np.float32)
            out = self.engine.run_deferred_prediction(committed_actions=actions)
        except Exception:
            logger.exception("deferred Stage 2 prediction rollout failed")
            return
        if out is not None:
            self._prediction_out = {
                "tag": tag,
                "state": out["state"].astype(np.float16),
                "vision": out["vision"].astype(np.float16),
                "prediction_ms": round((time.monotonic() - started) * 1000, 2),
            }

    def warmup(self) -> None:
        """Run every compiled pass before the port opens: the first request otherwise carries the Cognition-Sys1 load
        and the CUDA-graph capture (24 s on a BW1000, 83 s on an H20 for ``m``), past a robot client's request timeout.
        Both request paths, control's (Stage 2 deferred) and a plain one (a robot client's), each twice: reduce-overhead
        graphs are recorded per path, on a later call than the first."""
        started = time.monotonic()
        pong = self.handshake()
        h, w = pong["image_size"]
        images = {camera: np.zeros((h, w, 3), dtype=np.uint8) for camera in pong["cameras"]}
        state = [0.0] * pong["layout"]["state_dim"]
        count = self.serve_cfg.inference.inference_horizon or self.engine.model.cfg.layout.action_horizon
        for tag in (0, 1, None, None):
            obs = {"type": MSG_OBS, "images": dict(images), "instruction": "", "state": state, "count": count}
            if tag is None:
                self.predict(obs)
                continue
            self.predict({**obs, "aux": {"tag": tag, "prediction": True, "defer_prediction": True}})
            self.run_deferred_prediction(tag=tag)
        self.reset()
        logger.info("warmed up in %.1f s", time.monotonic() - started)

    def reset(self) -> None:
        if self._policy is not None:
            self._policy.reset()
        self._served = 0
        self._prediction_tag = self._prediction_awaiting_tag = self._prediction_out = None
        self._instruction = None

    def run(self, host: str | None = None, port: int | None = None) -> None:
        try:
            import websockets
        except ImportError:
            raise ImportError("apexio-peraction serve core needs websockets: pip install websockets") from None
        from apexio_peraction.inference import timing

        self._ready()
        bind_host = self.serve_cfg.server.host if host is None else host
        bind_port = self.serve_cfg.server.port if port is None else int(port)
        device = self.engine.model.device
        pack = array_codec.packb

        def error(code: str, message: str) -> bytes:
            return pack({"type": MSG_ERROR, "code": code, "message": message})

        async def answer(websocket, message) -> None:
            if not isinstance(message, (bytes, bytearray)):
                raise ObservationValidationError(f"policy protocol {PROTOCOL_VERSION} takes msgpack binary frames")
            received = time.perf_counter()
            data = array_codec.unpackb(bytes(message))
            unpack_ms = (time.perf_counter() - received) * 1e3
            kind = data.get("type", MSG_OBS)
            if kind == MSG_RESET:
                self.reset()
                await websocket.send(pack({"type": MSG_RESET_ACK}))
            elif kind == MSG_PING:
                await websocket.send(pack({"type": MSG_PONG, **self.handshake()}))
            elif kind == MSG_PREDICTION:
                tag = data.get("tag")
                committed = data.get("actions")
                await websocket.send(pack({"type": MSG_PREDICTION_ACK}))
                if tag is not None:
                    await asyncio.sleep(0)
                    self.run_deferred_prediction(committed_actions=committed, tag=tag)
            elif kind != MSG_OBS:
                await websocket.send(error(ERR_UNKNOWN_TYPE, f"Unknown message type: {kind}"))
            else:
                record = timing.start(device)
                try:
                    reply = self.predict(data)
                finally:
                    stats = timing.finish()
                reply["type"] = MSG_ACTION
                if record is not None and stats is not None:
                    stats["stages_ms"]["unpack"] = round(unpack_ms, 3)
                    stats["payload_bytes"] = len(message)
                    packing = time.perf_counter()
                    pack(reply)
                    stats["stages_ms"]["pack"] = round((time.perf_counter() - packing) * 1e3, 3)
                    stats["server_ms"] = round((time.perf_counter() - received) * 1e3, 3)
                    reply["timing"] = stats
                await websocket.send(pack(reply))
                if self._prediction_tag is not None:
                    await asyncio.sleep(0)
                    self.run_deferred_prediction()

        async def connection(websocket) -> None:
            if self._client is not None:
                logger.warning("refused %s: serving %s", websocket.remote_address, self._client)
                await websocket.send(error(ERR_BUSY, f"this policy server already serves {self._client}"))
                await websocket.close()
                return
            self._client = websocket.remote_address
            logger.info("client connected: %s", self._client)
            try:
                async for message in websocket:
                    try:
                        await answer(websocket, message)
                    except ObservationValidationError as e:
                        logger.info("[obs] refused: %s", e)
                        await websocket.send(error(ERR_OBS_VALIDATION, str(e)))
                    except Exception as e:
                        logger.exception("failed to answer a message")
                        await websocket.send(error(ERR_INTERNAL, str(e)))
            except websockets.exceptions.ConnectionClosed:
                pass
            finally:
                self._client = None
                self.reset()
                logger.info("client disconnected: %s", websocket.remote_address)

        def http(_connection, request):
            from http import HTTPStatus

            from websockets.datastructures import Headers
            from websockets.http11 import Response

            try:
                answer_ = self.http_get(request.path)
            except Exception as e:  # noqa: BLE001
                logger.exception("GET %s failed", request.path)
                answer_ = 500, "text/plain; charset=utf-8", f"{type(e).__name__}: {e}".encode()
            if answer_ is None:
                return None
            status, kind, body = answer_
            headers = Headers([("Content-Type", kind), ("Content-Length", str(len(body))), ("Connection", "close")])
            return Response(status, HTTPStatus(status).phrase, headers, body)

        async def serve() -> None:
            async with websockets.serve(
                connection,
                bind_host,
                bind_port,
                max_size=MAX_MESSAGE_BYTES,
                ping_interval=None,
                process_request=http,
            ):
                logger.info("PerAction server listening on ws://%s:%d", bind_host, bind_port)
                await asyncio.Future()

        asyncio.run(serve())


def build_server_from_config(
    cfg: ServeConfig | Any,
    checkpoint_dir: str,
    device: str | None = None,
    checkpoint_file: str | None = None,
    readiness_token: str | None = None,
) -> PerActionServer:
    import torch

    from apexio_peraction.artifacts import latest_weights
    from apexio_peraction.data.embodiment import EmbodimentTransform
    from apexio_peraction.inference.cognition_sys1_client import CognitionSys1Client
    from apexio_peraction.inference.engine import PerActionInferenceEngine
    from apexio_peraction.inference.loader import load_from_checkpoint_dir, resolve_run_dir

    serve_cfg = _as_serve_config(cfg)
    root = resolve_run_dir(checkpoint_dir)
    transform = EmbodimentTransform.from_checkpoint(str(root))
    sys1_url = serve_cfg.cognition_sys1_url
    bf16 = serve_cfg.optimization.bf16_weights
    training_cfg, model = load_from_checkpoint_dir(
        str(root),
        device=device or serve_cfg.device,
        checkpoint_file=checkpoint_file,
        cognition_sys1_client=CognitionSys1Client(sys1_url) if sys1_url else None,
        param_dtype=torch.bfloat16 if bf16 else None,
        local_files_only=True,
    )
    engine = PerActionInferenceEngine(
        cfg=training_cfg,
        model=model,
        transform=transform,
        inference_cfg=serve_cfg.inference,
        optimization_cfg=serve_cfg.optimization,
    )
    served = checkpoint_file or Path(latest_weights(str(root))).name
    return PerActionServer(
        engine=engine,
        cfg=serve_cfg,
        training_cfg=training_cfg,
        readiness_token=readiness_token,
        run_dir=str(root),
        checkpoint_file=served,
    )


def resolve_serve_config(args) -> tuple[ServeConfig, str]:
    """Load ``configs/serve.yaml`` (or ``--config``), apply CLI dotlist and flags, and return ``(ServeConfig, ckpt)``."""
    serve_cfg = ServeConfig.from_yaml(args.config, overrides=args.overrides or None)
    inf = serve_cfg.inference
    if args.num_denoise_steps is not None:
        if args.num_denoise_steps <= 0:
            raise ValueError(f"--num-denoise-steps must be positive, got {args.num_denoise_steps}")
        inf = replace(inf, num_denoise_steps=int(args.num_denoise_steps))
    if args.inference_horizon is not None:
        if args.inference_horizon <= 0:
            raise ValueError(f"--inference-horizon must be positive, got {args.inference_horizon}")
        inf = replace(inf, inference_horizon=int(args.inference_horizon))
    opt = serve_cfg.optimization
    if args.compile_enabled is not None:
        opt = replace(opt, compile=replace(opt.compile, enabled=bool(args.compile_enabled)))
    server_bind = ServerBindConfig(
        host=args.host or serve_cfg.server.host,
        port=int(args.port) if args.port is not None else serve_cfg.server.port,
    )
    checkpoint_dir = args.checkpoint_dir or serve_cfg.checkpoint_dir
    if not checkpoint_dir:
        raise ValueError("no run directory: pass --checkpoint-dir, or set checkpoint_dir in the serve yaml")
    if args.checkpoint_dir is None:
        logger.info("run directory from the serve yaml: %s", checkpoint_dir)
    resolved = ServeConfig(
        checkpoint_dir=checkpoint_dir,
        device=args.device or serve_cfg.device,
        cognition_sys1_url=args.cognition_sys1_url or serve_cfg.cognition_sys1_url,
        server=server_bind,
        inference=inf,
        optimization=opt,
    )
    return resolved, checkpoint_dir
