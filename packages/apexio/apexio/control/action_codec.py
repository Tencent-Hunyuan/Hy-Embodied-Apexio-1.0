"""Platform action codec (torch-free): builds hold and trajectory chunks from state/action schemas."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from apexio.schema import VELOCITY_KINDS as ZERO_KINDS

__all__ = ["ActionCodec", "ActionStateFieldMap", "state_field"]


@dataclass(frozen=True)
class ActionStateFieldMap:
    name: str
    action: slice
    state: slice
    zero: bool
    kind: str = ""


class ActionCodec:
    def __init__(self, fields: Sequence[ActionStateFieldMap], action_dim: int, state_dim: int, horizon: int) -> None:
        self.fields = tuple(fields)
        self.state_fields = {f.name: f for f in fields}
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.horizon = int(horizon)

    @classmethod
    def from_schemas(
        cls,
        state_fields: Iterable[Any],
        action_schema: Iterable[Mapping[str, Any]],
        horizon: int,
    ) -> ActionCodec:
        zero_kinds = ZERO_KINDS
        state: dict[str, tuple[slice, str | None]] = {}
        off = 0
        for f in state_fields:
            name, dim, kind = state_field(f)
            state[name] = (slice(off, off + dim), kind)
            off += dim
        acts = sorted((dict(a) for a in action_schema), key=lambda a: int(a["start"]))
        if not acts:
            raise ValueError("action_schema is empty")
        if horizon <= 0:
            raise ValueError(f"horizon must be > 0, got {horizon}")
        fields: list[ActionStateFieldMap] = []
        end = 0
        for a in acts:
            name, s, e = str(a["name"]), int(a["start"]), int(a["end"])
            if s != end:
                raise ValueError(f"action_schema not contiguous at {name!r} (start {s}, expected {end})")
            end = e
            if name not in state:
                raise ValueError(f"action field {name!r} has no state field of the same name")
            sl, kind = state[name]
            if sl.stop - sl.start != e - s:
                raise ValueError(f"action field {name!r} dim {e - s} != state dim {sl.stop - sl.start}")
            fields.append(ActionStateFieldMap(name, slice(s, e), sl, (kind or "") in zero_kinds, kind or ""))
        result = cls(fields, end, off, int(horizon))
        result.state_fields.update(
            {
                name: ActionStateFieldMap(name, slice(0, 0), sl, (kind or "") in zero_kinds, kind or "")
                for name, (sl, kind) in state.items()
                if name not in result.state_fields
            }
        )
        return result

    def hold_action(self, state: Any) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        if s.size != self.state_dim:
            raise ValueError(f"state dim {s.size} != expected {self.state_dim}")
        out = np.zeros(self.action_dim, dtype=np.float32)
        for f in self.fields:
            if f.zero:
                continue
            out[f.action] = s[f.state]
        if not np.isfinite(out).all():
            raise ValueError("commanded state contains nonfinite values")
        return out

    def action_dict(self, raw: np.ndarray) -> dict[str, Any]:
        raw = np.asarray(raw, dtype=np.float32).reshape(-1)
        return {"raw_action": raw.tolist(), "fields": {f.name: raw[f.action].tolist() for f in self.fields}}

    def hold_chunk(self, state: Any, start_step: int) -> dict[str, Any]:
        a = self.action_dict(self.hold_action(state))
        return {
            "actions": [a] * self.horizon,
            "start_step": int(start_step),
            "diagnostics": {},
            "metadata": {"source": "hold"},
        }

    def chunk_from_states(self, states: Sequence[np.ndarray], start_step: int, *, source: str) -> dict[str, Any]:
        return {
            "actions": [self.action_dict(self.hold_action(s)) for s in states],
            "start_step": int(start_step),
            "diagnostics": {},
            "metadata": {"source": source},
        }


def state_field(f: Any) -> tuple[str, int, str | None]:
    if isinstance(f, Mapping):
        return str(f["name"]), int(f["dim"]), f.get("kind")
    if isinstance(f, (tuple, list)):
        return str(f[0]), int(f[1]), (f[2] if len(f) > 2 else None)
    return str(f.name), int(f.dim), getattr(f, "kind", None)
