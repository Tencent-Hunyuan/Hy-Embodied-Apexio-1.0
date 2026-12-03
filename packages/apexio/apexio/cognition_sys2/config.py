"""Cognition-Sys2 configuration: the ``cognition_sys2:`` section of the deployment profile.

Credentials are read only from the environment variables named by ``api_key_env`` / ``gateway.token_env``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from apexio.profile import reject_unknown

__all__ = ["CognitionSys2Config", "GatewayConfig", "MODES"]

MODES = (
    "oneshot",
    "external",
    "shadow",
)  # who decides: the model below, the gateway's client, or both (docs/protocols/cognition_sys2_gateway.md)


@dataclass(frozen=True)
class GatewayConfig:
    """Cognition-Sys2 gateway WebSocket settings (used when ``cognition_sys2.mode`` is ``external`` or ``shadow``)."""

    host: str = "127.0.0.1"
    port: int = 9300
    token_env: str = "APEXIO_COGNITION_SYS2_GATEWAY_TOKEN"
    decision_timeout_s: float = 60.0  # an open wake waits this long for the gateway's client
    on_lease_loss: str = "continue"  # continue | hold: what a running subgoal does when the client's lease ends
    ledger_dir: str = ""  # gateway audit trail (ledger.jsonl + wake frames); empty: none

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> GatewayConfig:
        d = dict(d or {})
        reject_unknown("cognition_sys2.gateway", d, (f.name for f in fields(cls)))
        raw = cls(**d)
        decision_timeout_s = float(raw.decision_timeout_s)
        if raw.on_lease_loss not in ("continue", "hold"):
            raise ValueError(
                f"cognition_sys2.gateway.on_lease_loss must be continue or hold, got {raw.on_lease_loss!r}"
            )
        if decision_timeout_s <= 0:
            raise ValueError("cognition_sys2.gateway.decision_timeout_s must be positive")
        return cls(
            host=str(raw.host),
            port=int(raw.port),
            token_env=str(raw.token_env),
            decision_timeout_s=decision_timeout_s,
            on_lease_loss=str(raw.on_lease_loss),
            ledger_dir=str(raw.ledger_dir),
        )


@dataclass(frozen=True)
class CognitionSys2Config:
    model: str = ""
    base_url: str = ""  # OpenAI-compatible chat endpoint: an API or a self-hosted vLLM
    api_key_env: str = "APEXIO_COGNITION_SYS2_API_KEY"
    reasoning_effort: str = ""  # passed through when set (e.g. low)
    timeout_s: float = 30.0
    period_s: float = 0.0  # > 0: also look every N s, the fixed-rate baseline
    notes: str = ""  # file appended to the system prompt (relative to the profile)
    mode: str = "oneshot"
    gateway: GatewayConfig = field(default_factory=GatewayConfig)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, base_dir: Path | None = None) -> CognitionSys2Config:
        d = dict(d or {})
        reject_unknown("cognition_sys2", d, (f.name for f in fields(cls)))
        raw_gw = d.pop("gateway", None)
        if raw_gw is not None and not isinstance(raw_gw, Mapping):
            raise ValueError(f"cognition_sys2.gateway must be a mapping, got {raw_gw!r}")
        gateway = GatewayConfig.from_dict(raw_gw)
        raw = cls(gateway=gateway, **d)
        if raw.mode not in MODES:
            raise ValueError(f"cognition_sys2.mode must be one of {MODES}, got {raw.mode!r}")
        notes = str(raw.notes)
        if notes and base_dir is not None:
            notes = str(Path(base_dir) / notes)
        if notes and not Path(notes).is_file():
            raise ValueError(f"cognition_sys2.notes is not a file: {notes!r}")
        return cls(
            model=str(raw.model),
            base_url=str(raw.base_url),
            api_key_env=str(raw.api_key_env),
            reasoning_effort=str(raw.reasoning_effort),
            timeout_s=float(raw.timeout_s),
            period_s=float(raw.period_s),
            notes=notes,
            mode=str(raw.mode),
            gateway=gateway,
        )

    @classmethod
    def from_profile(cls, path: str | None = None, overrides: Iterable[str] = ()) -> CognitionSys2Config:
        from apexio.profile import load_profile_section

        section, base_dir = load_profile_section(path, "cognition_sys2", overrides)
        return cls.from_dict(section, base_dir=base_dir)
