"""Console configuration: the ``console:`` section of the deployment profile.

The key of the speech service is read only from the environment variable named by ``speech.api_key_env``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from apexio.profile import reject_unknown

__all__ = ["ConsoleConfig", "SpeechConfig"]


@dataclass(frozen=True)
class SpeechConfig:
    """Operator ASR / TTS settings for the console."""

    tts_enabled: bool = False  # on a live stream, speak Cognition-Sys2's say events through the host's speakers
    voice_input: str = "asr"  # asr = transcribe to text | audio = hand recording straight to Cognition-Sys2
    api_key_env: str = "APEXIO_SPEECH_API_KEY"
    base_url: str = ""  # OpenAI-compatible ASR endpoint
    asr_model: str = ""
    tts_url: str = ""  # SSE streaming TTS endpoint (optional)
    tts_model: str = ""
    tts_voice: str = ""

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> SpeechConfig:
        d = dict(d or {})
        reject_unknown("console.speech", d, (f.name for f in fields(cls)))
        raw = cls(**d)
        return cls(
            tts_enabled=bool(raw.tts_enabled),
            voice_input=str(raw.voice_input),
            api_key_env=str(raw.api_key_env),
            base_url=str(raw.base_url),
            asr_model=str(raw.asr_model),
            tts_url=str(raw.tts_url),
            tts_model=str(raw.tts_model),
            tts_voice=str(raw.tts_voice),
        )


@dataclass(frozen=True)
class ConsoleConfig:
    """All tunables of one console process."""

    stream_url: str = ""
    # the WS has no authentication and can send estop; opening it to the outside must be set explicitly
    host: str = "127.0.0.1"
    port: int = 8800
    poll_s: float = 0.1  # interval of the pushes to the frontend
    task_mode: str = "passthrough"  # passthrough (= straight to set_goal) | event (= system.event user_input)
    session_dir: str = ""  # offline: open a recorded session instead of a stream
    session_index: int = -1  # which one to pick when the recording holds several client sessions (default: the last)
    speech: SpeechConfig = field(default_factory=SpeechConfig)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, base_dir: Path | None = None) -> ConsoleConfig:
        _ = base_dir
        d = dict(d or {})
        reject_unknown("console", d, (f.name for f in fields(cls)))
        raw_speech = d.pop("speech", None)
        if raw_speech is not None and not isinstance(raw_speech, Mapping):
            raise ValueError(f"console.speech must be a mapping, got {raw_speech!r}")
        speech = SpeechConfig.from_dict(raw_speech)
        raw = cls(speech=speech, **d)
        return cls(
            stream_url=str(raw.stream_url),
            host=str(raw.host),
            port=int(raw.port),
            poll_s=float(raw.poll_s),
            task_mode=str(raw.task_mode),
            session_dir=str(raw.session_dir),
            session_index=int(raw.session_index),
            speech=speech,
        )

    @classmethod
    def from_profile(cls, path: str | None = None, overrides: Iterable[str] = ()) -> ConsoleConfig:
        from apexio.profile import load_profile_section

        section, base_dir = load_profile_section(path, "console", overrides)
        return cls.from_dict(section, base_dir=base_dir)
