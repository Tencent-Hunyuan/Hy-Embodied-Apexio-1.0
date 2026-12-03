"""PartsLock: keeps inactive robot body parts latched at their goal-start pose while a skill runs."""

from __future__ import annotations

import numpy as np

from apexio.control.action_codec import ActionCodec
from apexio.stream import Stream


class PartsLock:
    """Releases only the action fields of the skill's ``active_part`` (``layout.parts``); locks all others at the pose
    measured when the goal took effect."""

    def __init__(self, stream: Stream, active_parts: dict | None) -> None:
        self.stream = stream
        self.active_parts = {k: frozenset(v) for k, v in (active_parts or {}).items()}
        self._latch: tuple | None = None  # (goal_epoch, state)

    def apply(self, out: dict, codec: ActionCodec, step: int, epoch: int, goal_text: str | None) -> dict:
        active = self.active_parts.get(goal_text)
        if not active:
            return out
        if self._latch is None or self._latch[0] != epoch:
            item = self.stream.channel("obs.state").at(step)
            if item is None or item.step != step:
                raise RuntimeError(f"no measured state to lock inactive parts at step {step}")
            self._latch = (epoch, np.asarray(item.value.state, dtype=np.float32))
        hold = codec.hold_action(self._latch[1])
        frozen = [f for f in codec.fields if f.name not in active]
        chunk = out["chunk"]
        actions = []
        for a in chunk["actions"]:
            raw = np.asarray(a["raw_action"], dtype=np.float32).copy()
            for f in frozen:
                raw[f.action] = hold[f.action]
            actions.append({**a, **codec.action_dict(raw)})
        return {**out, "chunk": {**chunk, "actions": actions}}
