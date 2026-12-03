"""``ActionChunkRunner``: what the server calls per observation."""

from __future__ import annotations

from collections import deque

import numpy as np

from apexio_peraction.inference.engine import PerActionInferenceEngine
from apexio_peraction.inference.preprocessor import ObservationValidationError


class ActionChunkRunner:
    """``inference_horizon``: how many actions of each planned chunk are executed (``None``: all of them)."""

    def __init__(self, engine: PerActionInferenceEngine, inference_horizon: int | None = None):
        if inference_horizon is not None and inference_horizon < 1:
            raise ValueError(f"inference_horizon must be at least 1, got {inference_horizon}")
        self.engine = engine
        self.inference_horizon = inference_horizon
        self._pending: deque = deque()

    def predict(
        self,
        obs: dict,
        count: int,
        *,
        aux: bool = False,
        with_prediction: bool = False,
        include_intent: bool = False,
    ) -> tuple[list[np.ndarray], dict | None]:
        actions: list[np.ndarray] = []
        chunk_aux, planned = None, False
        while len(actions) < count:
            if not self._pending:
                if planned:
                    raise ObservationValidationError(
                        f"count {count} is more than one chunk of actions ({len(actions)} given)"
                    )
                chunk_aux = self._plan(obs, aux=aux, with_prediction=with_prediction, include_intent=include_intent)
                planned = True
            actions.append(self._pending.popleft())
        return actions, chunk_aux

    def _plan(self, obs: dict, *, aux: bool, with_prediction: bool, include_intent: bool = False) -> dict | None:
        from apexio_peraction.inference.timing import span

        request = {
            "observation": obs,
            "instruction": obs.get("instruction") or "",
            "proprio": obs.get("state"),
        }
        with span("engine"):
            result = self.engine.generate(
                request, aux=aux, with_prediction=with_prediction, include_intent=include_intent
            )
        chunk = result["actions"]
        if len(chunk) == 0:
            raise RuntimeError("the engine returned a chunk without actions")
        keep = self.inference_horizon or len(chunk)
        if keep > len(chunk):
            raise ValueError(f"inference_horizon {keep} is longer than the chunk ({len(chunk)} actions)")
        self._pending = deque(chunk[:keep])
        return result.get("aux")

    def reset(self) -> None:
        self._pending.clear()
        self.engine.reset()
