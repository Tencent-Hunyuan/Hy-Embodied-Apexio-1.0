"""Stream hub configuration: the ``hub:`` section of the deployment profile.

The upstream address is taken from ``control.stream_port`` (``apexio.profile.upstream_url``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from apexio.profile import HUB_PORT, reject_unknown

__all__ = ["HubConfig", "RecordingConfig"]


@dataclass(frozen=True)
class RecordingConfig:
    """Session recording settings for ``StreamHub``."""

    dir: str = ""  # non-empty: record every channel here (``apexio inspect`` / ``console --session``)
    exclude: tuple[str, ...] = ()  # channel patterns not recorded
    features: bool = False  # also record policy.vision* (large)
    image_long_side: int = 384  # recorded images are shrunk to this long side (0 = as streamed)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> RecordingConfig:
        d = dict(d or {})
        reject_unknown("hub.recording", d, (f.name for f in fields(cls)))
        raw = cls(**d)
        return cls(
            dir=str(raw.dir),
            exclude=tuple(raw.exclude),
            features=bool(raw.features),
            image_long_side=int(raw.image_long_side),
        )


@dataclass(frozen=True)
class HubConfig:
    host: str = "127.0.0.1"  # 0.0.0.0 for trigger / cognition_sys2 / console on other machines
    port: int = HUB_PORT
    tokens: dict[str, Any] | None = None  # {token: [command issuers it may write]}; None = commands are not gated
    realtime_window_s: float = 15.0  # the mirror's retention of dense channels
    recording: RecordingConfig = field(default_factory=RecordingConfig)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, base_dir: Path | None = None) -> HubConfig:
        _ = base_dir
        d = dict(d or {})
        reject_unknown("hub", d, (f.name for f in fields(cls)))
        recording = RecordingConfig.from_dict(d.pop("recording", None))
        raw = cls(recording=recording, **d)
        if raw.tokens is not None and not isinstance(raw.tokens, Mapping):
            raise ValueError("hub.tokens must be a map {token: [issuer, ...]}")
        return cls(
            host=str(raw.host),
            port=int(raw.port),
            tokens=None if raw.tokens is None else dict(raw.tokens),
            realtime_window_s=float(raw.realtime_window_s),
            recording=raw.recording,
        )

    @classmethod
    def from_profile(cls, path: str | None = None, overrides: Iterable[str] = ()) -> HubConfig:
        from apexio.profile import load_profile_section

        section, base_dir = load_profile_section(path, "hub", overrides)
        return cls.from_dict(section, base_dir=base_dir)
