"""Hold lane: repeats the measured pose latched when hold began, with zero velocity fields."""

from __future__ import annotations

import logging

import numpy as np

from apexio.control.action_codec import ActionCodec
from apexio.stream import Stream

logger = logging.getLogger(__name__)


class HoldLane:
    """Repeats the measured pose latched when hold began (``ActionCodec.hold_chunk``), velocity fields are 0."""

    name = "hold"

    def __init__(self, stream: Stream, codec: ActionCodec, follow: tuple = ()) -> None:
        self.stream = stream
        self.codec = codec
        self.follow = frozenset(follow)
        self.latched: np.ndarray | None = None

    def sample(self, step: int) -> dict | None:
        item = self.stream.channel("obs.state").at(step)
        if item is None or item.step != step:
            return None
        state = np.asarray(item.value.state, dtype=np.float32).reshape(-1)
        held = state.copy() if self.latched is None or self.latched.shape != state.shape else self.latched.copy()
        for f in self.codec.fields:
            if f.name in self.follow:
                held[f.state] = state[f.state]
        try:
            chunk = self.codec.hold_chunk(held, step)
        except ValueError:
            logger.exception("hold lane cannot encode state at step %s", step)
            return None
        self.latched = held
        return {"chunk": chunk, "diagnostics": {}, "server_timing": {}, "partial": False}
