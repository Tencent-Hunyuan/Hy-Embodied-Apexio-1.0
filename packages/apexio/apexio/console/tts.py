"""Cognition-Sys2 utterances (kind=say on ``system.event``) -> cloud TTS -> played by ``paplay`` on the host.

Started only when the console is connected to a live stream (offline replay is not spoken). Utterances are played
serially, one at a time; history replayed on connect, repeated event ids, and old utterances backlogged for longer
than ``_STALE_S`` are skipped.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Callable

from apexio.console.config import SpeechConfig

logger = logging.getLogger(__name__)

_STALE_S = 30.0


class TTSSynthesizer:
    """Streams Cognition-Sys2 ``say`` events to TTS playback (no module-level mutable settings)."""

    def __init__(
        self,
        stream,
        cfg: SpeechConfig | None = None,
        *,
        speaker: Callable[[str], None] | None = None,
    ) -> None:
        self.cfg = cfg or SpeechConfig()
        self.speaker = speaker or self.speak
        self.cursor = stream.channel("system.event").cursor("now")
        self.t0 = time.time_ns()
        self.seen: deque = deque(maxlen=256)
        self._stop = threading.Event()

    def api_key(self) -> str:
        return os.environ.get(self.cfg.api_key_env, "")

    def speak(self, text: str) -> None:
        """Streaming synthesis; 24 kHz s16 mono PCM is written into ``paplay --raw`` as it arrives."""
        key = self.api_key()
        if not key:
            raise RuntimeError(f"speech API key: {self.cfg.api_key_env} not set")
        if not self.cfg.tts_url or not self.cfg.tts_model:
            raise RuntimeError("console.speech.tts_url and console.speech.tts_model must be configured")
        body = {"model": self.cfg.tts_model, "input": {"text": text, "voice": self.cfg.tts_voice}}
        req = urllib.request.Request(
            self.cfg.tts_url,
            data=json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "X-DashScope-SSE": "enable"},
        )
        with (
            urllib.request.urlopen(req, timeout=30) as r,
            subprocess.Popen(
                ["paplay", "--raw", "--rate=24000", "--format=s16le", "--channels=1"], stdin=subprocess.PIPE
            ) as p,
        ):
            assert p.stdin is not None  # stdin=PIPE
            for line in r:
                if line.startswith(b"data:"):
                    audio = json.loads(line[5:]).get("output", {}).get("audio", {})
                    if audio.get("data"):
                        p.stdin.write(base64.b64decode(audio["data"]))
                        p.stdin.flush()
            p.stdin.close()
        if p.returncode:
            raise RuntimeError(f"paplay exited {p.returncode}")

    def start(self) -> TTSSynthesizer:
        threading.Thread(target=self._run, name="console-tts", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            for it in self.cursor.wait(0.5):
                self.handle(it)

    def handle(self, it) -> bool:  # noqa: ANN001
        ev = it.value
        if getattr(ev, "kind", None) != "say" or not getattr(ev, "text", "") or ev.id in self.seen:
            return False
        if it.timestamp_ns < self.t0 or time.time_ns() - it.timestamp_ns > _STALE_S * 1e9:
            return False
        self.seen.append(ev.id)
        try:
            self.speaker(ev.text)
        except Exception:
            logger.exception("tts failed: %s", ev.text)
            return False
        return True
