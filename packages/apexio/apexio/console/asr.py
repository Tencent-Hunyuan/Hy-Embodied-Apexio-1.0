"""Operator speech to text: one audio clip recorded by the browser -> OpenAI-compatible ASR endpoint.

This only transcribes; once the frontend has the result it sends it through the same ``input`` op as the text box.
"""

from __future__ import annotations

import base64
import os

from apexio.console.config import SpeechConfig

_MAX_BYTES = 10 * 1024 * 1024  # ASR limit per call: 10 MB / 3 minutes


def validate_audio(audio_b64: str, mime: str) -> str:
    """Validate uploaded browser audio and return the MIME type without codec parameters."""
    if not audio_b64:
        raise ValueError("empty audio")
    if len(audio_b64) * 3 // 4 > _MAX_BYTES:
        raise ValueError("audio too long (>10MB)")
    mime = str(mime or "audio/webm").split(";", maxsplit=1)[0]
    if not mime.startswith("audio/"):
        raise ValueError(f"bad mime {mime!r}")
    base64.b64decode(audio_b64, validate=True)
    return mime


class ASRClient:
    """Stateful-config ASR client (no module-level mutable settings)."""

    def __init__(self, cfg: SpeechConfig | None = None) -> None:
        self.cfg = cfg or SpeechConfig()

    def api_key(self) -> str:
        return os.environ.get(self.cfg.api_key_env, "")

    def transcribe(self, audio_b64: str, mime: str = "audio/webm", *, client=None) -> dict:
        try:
            mime = validate_audio(audio_b64, mime)
        except ValueError as exc:
            return {"error": str(exc)}
        if client is None:
            key = self.api_key()
            if not key:
                return {"error": f"{self.cfg.api_key_env} not set"}
            if not self.cfg.base_url or not self.cfg.asr_model:
                return {"error": "console.speech.base_url and console.speech.asr_model must be configured"}
            from openai import OpenAI

            client = OpenAI(base_url=self.cfg.base_url, api_key=key, max_retries=0)
        r = client.chat.completions.create(
            model=self.cfg.asr_model,
            timeout=30,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": {"data": f"data:{mime};base64,{audio_b64}"}},
                    ],
                }
            ],
            extra_body={"asr_options": {"enable_itn": True}},
        )
        return {"text": (r.choices[0].message.content or "").strip()}
