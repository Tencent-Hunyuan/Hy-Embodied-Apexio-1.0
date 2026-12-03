"""PerAction-side synchronous WebSocket client for split Cognition-Sys1 deployment."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import torch

from apexio.wire.array_codec import packb, unpackb

logger = logging.getLogger(__name__)

MAX_BYTES = 32 * 1024 * 1024


class CognitionSys1Client:
    """PerAction-side sync client; reconnects once if the socket dropped between subgoals."""

    def __init__(self, url: str, timeout: float = 120.0, connect_wait_s: float = 900.0) -> None:
        # connect_wait_s: `serve cognition-sys1` loads HY-Embodied-0.5 for ~3 min (BW1000) before it listens
        self.url, self.timeout, self.connect_wait_s = url, timeout, connect_wait_s
        self._ws: Any = None
        self._expect: tuple[int, int] | None = None
        self._lock = threading.Lock()

    def connect(self, num_tokens: int, out_dim: int, wait_s: float | None = None) -> dict:
        """Open the socket and check the server's goal-token shape against what this PerAction core expects. A refused
        connection is retried for ``wait_s`` (default ``connect_wait_s``): both servers are usually started together."""
        from apexio.wire._websocket import open_connection

        self._expect = (num_tokens, out_dim)
        deadline = time.monotonic() + (self.connect_wait_s if wait_s is None else wait_s)
        while True:
            try:
                ws = open_connection(
                    self.url, max_size=MAX_BYTES, ping_interval=None, open_timeout=self.timeout, proxy=None
                )
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise
                logger.info("Cognition-Sys1 server %s is not listening yet: retrying", self.url)
                time.sleep(5.0)
        self._ws = ws
        ws.send(packb({"type": "ping"}))
        raw = ws.recv(timeout=self.timeout)
        if not isinstance(raw, (bytes, bytearray)):
            ws.close()
            self._ws = None
            raise ValueError("Cognition-Sys1 server sent a non-binary pong")
        info = unpackb(bytes(raw))
        if (info["num_tokens"], info["out_dim"]) != self._expect:
            ws.close()
            self._ws = None
            raise ValueError(
                f"Cognition-Sys1 server {self.url} emits [{info['num_tokens']}, {info['out_dim']}] tokens, "
                f"this PerAction core expects {list(self._expect)}"
            )
        logger.info("Cognition-Sys1 server %s ready: %s", self.url, info)
        return info

    def encode(self, images: torch.Tensor, prompts: list[str]) -> torch.Tensor:
        """``images [1, n_cam, 3, H, W]`` uint8 + one instruction -> cached goal tokens ``[1, K, D]`` (CPU)."""
        from websockets.exceptions import ConnectionClosed

        if images.shape[0] != 1 or len(prompts) != 1:
            raise ValueError("CognitionSys1Client serves one subgoal per request")
        req = packb({"type": "encode", "images": images[0].cpu().numpy(), "instruction": str(prompts[0])})
        with self._lock:
            for attempt in (0, 1):
                try:
                    if self._ws is None:
                        if self._expect is None:
                            raise RuntimeError("CognitionSys1Client.connect() must run before encode()")
                        self.connect(*self._expect, wait_s=0.0)
                    assert self._ws is not None
                    self._ws.send(req)
                    reply = self._ws.recv(timeout=self.timeout)
                    break
                except ConnectionClosed:
                    self._ws = None
                    if attempt:
                        raise
        reply = unpackb(reply)
        if reply.get("type") == "error":
            raise RuntimeError(f"Cognition-Sys1 server error: {reply.get('message')}")
        return torch.from_numpy(reply["cognition_sys1"])
