"""Standalone Cognition-Sys1 WebSocket server (``apexio-peraction serve cognition-sys1``)."""

from __future__ import annotations

import logging
import os
import threading
import time

import torch

from apexio.wire.array_codec import packb, unpackb
from apexio_peraction.inference.cognition_sys1_client import MAX_BYTES
from apexio_peraction.serve.config import CognitionSys1ServeConfig

logger = logging.getLogger(__name__)

_PREFIX = "peraction.cognition_sys1."

__all__ = ["CognitionSys1Server", "build_server", "load_cognition_sys1"]


def load_cognition_sys1(
    checkpoint_dir: str | os.PathLike[str],
    device: str = "cuda",
    checkpoint_file: str | None = None,
):
    """``(VLMCognitionSys1, num_tokens)`` with only ``peraction.cognition_sys1.*`` weights read from the checkpoint."""
    from omegaconf import OmegaConf
    from safetensors import safe_open

    from apexio_peraction.artifacts import latest_weights
    from apexio_peraction.inference.loader import cast_params, resolve_run_dir
    from apexio_peraction.model import PerActionConfig
    from apexio_peraction.model.checkpoint import check_format, peraction_params
    from apexio_peraction.model.cognition_sys1 import VLMCognitionSys1, use_run_processor

    root = resolve_run_dir(checkpoint_dir)
    cfg = OmegaConf.load(root / "config.yaml")
    use_run_processor(cfg.model, str(root))
    core = PerActionConfig.from_dict(peraction_params(cfg.model))
    if core.cognition_sys1.kind == "umt5":
        raise ValueError("serve cognition-sys1 supports multimodal VLMs only (UMT5 is text-only)")
    path = str(root / checkpoint_file) if checkpoint_file else latest_weights(str(root))
    check_format(path)
    sys1 = VLMCognitionSys1(core.cognition_sys1, core.vision.cameras)
    with safe_open(path, "pt") as f:
        state = {k[len(_PREFIX) :]: f.get_tensor(k) for k in f.keys() if k.startswith(_PREFIX)}
    missing, unexpected = sys1.load_state_dict(state, strict=False)
    missing = [k for k in missing if not (sys1.frozen and k.startswith("backbone."))]
    if missing or unexpected:
        raise RuntimeError(f"Cognition-Sys1 load failed: missing={missing[:10]} unexpected={unexpected[:10]}")
    cast_params(sys1, torch.bfloat16)
    sys1.to(device=device).eval()
    num_tokens = (
        core.cognition_sys1.num_registers
        if core.cognition_sys1.mode == "register"
        else core.cognition_sys1.pool_queries
    )
    logger.info("Cognition-Sys1 loaded from %s on %s (%d tokens x %d)", path, device, num_tokens, sys1.out_dim)
    return sys1, num_tokens


class CognitionSys1Server:
    """Standalone WebSocket server wrapping a :class:`VLMCognitionSys1` encoder for split GPU/host deployments."""

    def __init__(self, cognition_sys1, num_tokens: int, *, host: str = "127.0.0.1", port: int = 8849) -> None:
        self.cognition_sys1 = cognition_sys1
        self.num_tokens = int(num_tokens)
        self.host = str(host)
        self.port = int(port)
        self._gpu_lock = threading.Lock()
        self._ws_server = None

    @classmethod
    def from_config(cls, cfg: CognitionSys1ServeConfig) -> CognitionSys1Server:
        sys1, num_tokens = load_cognition_sys1(
            cfg.checkpoint_dir, device=cfg.device, checkpoint_file=cfg.checkpoint_file
        )
        return cls(sys1, num_tokens, host=cfg.host, port=cfg.port)

    def _build_ws_server(self):
        from websockets.sync.server import serve

        info = {"type": "pong", "num_tokens": self.num_tokens, "out_dim": int(self.cognition_sys1.out_dim)}

        def handler(ws):
            for msg in ws:
                try:
                    req = unpackb(msg)
                    if req.get("type") == "ping":
                        ws.send(packb(info))
                        continue
                    t0 = time.monotonic()
                    instruction = str(req["instruction"])
                    with self._gpu_lock, torch.no_grad():
                        out = self.cognition_sys1(torch.from_numpy(req["images"])[None], [instruction])
                    ws.send(packb({"type": "cognition_sys1", "cognition_sys1": out.float().cpu().numpy()}))
                    logger.info("encoded %s in %.0f ms", tuple(req["images"].shape), (time.monotonic() - t0) * 1000)
                except Exception as e:
                    logger.exception("Cognition-Sys1 request failed")
                    ws.send(packb({"type": "error", "message": str(e)}))

        return serve(handler, self.host, self.port, max_size=MAX_BYTES, ping_interval=None)

    def run(self) -> None:
        ws_server = self._build_ws_server()
        self._ws_server = ws_server
        logger.info("Cognition-Sys1 listening on ws://%s:%d", self.host, self.port)
        ws_server.serve_forever()

    def shutdown(self) -> None:
        if self._ws_server is not None:
            self._ws_server.shutdown()


def build_server(cognition_sys1, num_tokens: int, host: str = "127.0.0.1", port: int = 8849):
    """Unstarted websockets sync server (``.serve_forever()`` / ``.shutdown()``); GPU calls are serialized."""
    return CognitionSys1Server(cognition_sys1, num_tokens, host=host, port=port)._build_ws_server()
