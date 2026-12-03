"""Command authority: issuer -> whitelist / priority / whether to skip the "superseded" check.

The configuration is in ``authority.yaml``; the applier and the mux share the same ``Authority``.
Order of the checks (``check_kind``): unknown issuer -> not in the whitelist.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "authority.yaml"


@dataclass(frozen=True)
class IssuerRule:
    priority: int = 0
    commands: frozenset = frozenset()
    bypass_supersede: bool = False


@dataclass(frozen=True)
class Authority:
    issuers: Mapping[str, IssuerRule] = field(default_factory=dict)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_dict(cls, cfg: Mapping) -> Authority:
        issuers = {}
        for name, r in (cfg.get("issuers") or {}).items():
            r = dict(r or {})
            issuers[str(name)] = IssuerRule(
                priority=int(r.get("priority", 0)),
                commands=frozenset(str(c) for c in r.get("commands") or ()),
                bypass_supersede=bool(r.get("bypass_supersede", False)),
            )
        return cls(issuers=issuers)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Authority:
        import yaml

        with open(Path(path) if path else DEFAULT_PATH, encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    # ------------------------------------------------------------------ queries
    def priority(self, issuer: str) -> int:
        r = self.issuers.get(issuer)
        return -1 if r is None else r.priority

    def outranks(self, a: str, b: str) -> bool:
        """The priority of a is strictly higher than that of b."""
        return self.priority(a) > self.priority(b)

    def bypass_supersede(self, issuer: str) -> bool:
        r = self.issuers.get(issuer)
        return bool(r and r.bypass_supersede)

    def check_kind(self, issuer: str, kind: str) -> str | None:
        """Returns None when allowed, otherwise the reason for the refusal."""
        r = self.issuers.get(issuer)
        if r is None:
            return f"unknown issuer {issuer!r}"
        if kind not in r.commands:
            return f"issuer {issuer!r} may not send {kind!r}"
        return None
