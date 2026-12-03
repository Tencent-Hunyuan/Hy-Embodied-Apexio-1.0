"""Trigger configuration: the ``trigger:`` section of the deployment profile.

The default values of the thresholds and the basis of their calibration live in ``apexio.trigger.engine``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from apexio.profile import reject_unknown
from apexio.trigger.engine import OBSERVE_VISION_MARGIN, STATE_THRESHOLD, VISION_THRESHOLD

__all__ = ["GateConfig", "TriggerConfig"]


@dataclass(frozen=True)
class GateConfig:
    """Optional Router visual wake gate (off by default)."""

    enabled: bool = False
    model: str = ""
    base_url: str = ""  # OpenAI-compatible endpoint
    api_key_env: str = "APEXIO_TRIGGER_GATE_API_KEY"
    timeout_s: float = 5.0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> GateConfig:
        d = dict(d or {})
        reject_unknown("trigger.gate", d, (f.name for f in fields(cls)))
        raw = cls(**d)
        if not isinstance(raw.enabled, bool):
            raise ValueError(f"trigger.gate.enabled must be true or false, got {raw.enabled!r}")
        return cls(
            enabled=raw.enabled,
            model=str(raw.model),
            base_url=str(raw.base_url),
            api_key_env=str(raw.api_key_env),
            timeout_s=float(raw.timeout_s),
        )


@dataclass(frozen=True)
class TriggerConfig:
    gate: GateConfig = field(default_factory=GateConfig)
    watch_region: str = ""  # observation: the region the gate watches (natural language); empty = whole view
    state_threshold: float = STATE_THRESHOLD
    vision_threshold: float = VISION_THRESHOLD  # during a sub-task (robot moving)
    observe_vision_margin: float = OBSERVE_VISION_MARGIN  # observation: margin over the recent quiet level
    progress_threshold: float = 0.85  # inf disables completion candidates
    cooldown_s: float = 2.0
    progress_warmup_steps: int = 60  # ignore progress right after a goal starts
    watch_every_s: float = 3.0  # gate check cadence during a sub-task; inf disables
    keyframe_cams: tuple[str, ...] = ("head",)  # cameras whose keyframes an event sends; first is watched by gate

    ENGINE_KEYS = (
        "state_threshold",
        "vision_threshold",
        "observe_vision_margin",
        "progress_threshold",
        "cooldown_s",
        "progress_warmup_steps",
        "watch_every_s",
        "keyframe_cams",
        "watch_region",
    )

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, base_dir: Path | None = None) -> TriggerConfig:
        _ = base_dir
        d = dict(d or {})
        reject_unknown("trigger", d, (f.name for f in fields(cls)))
        raw_gate = d.pop("gate", None)
        if raw_gate is not None and not isinstance(raw_gate, Mapping):
            raise ValueError(f"trigger.gate must be a mapping, got {raw_gate!r}")
        gate = GateConfig.from_dict(raw_gate)
        raw = cls(gate=gate, **d)
        if not isinstance(raw.watch_region, str):
            raise ValueError("trigger.watch_region must be a string")
        return cls(
            gate=raw.gate,
            watch_region=raw.watch_region,
            state_threshold=float(raw.state_threshold),
            vision_threshold=float(raw.vision_threshold),
            observe_vision_margin=float(raw.observe_vision_margin),
            progress_threshold=float(raw.progress_threshold),
            cooldown_s=float(raw.cooldown_s),
            progress_warmup_steps=int(raw.progress_warmup_steps),
            watch_every_s=float(raw.watch_every_s),
            keyframe_cams=tuple(raw.keyframe_cams),
        )

    @classmethod
    def from_profile(cls, path: str | None = None, overrides: Iterable[str] = ()) -> TriggerConfig:
        from apexio.profile import load_profile_section

        section, base_dir = load_profile_section(path, "trigger", overrides)
        return cls.from_dict(section, base_dir=base_dir)

    def engine_kwargs(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.ENGINE_KEYS}
