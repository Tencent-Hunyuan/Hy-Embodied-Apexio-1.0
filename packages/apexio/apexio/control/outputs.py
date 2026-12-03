"""The raw auxiliary outputs the policy server returns -> ``policy.*`` stream channels."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

from apexio.stream import PolicyOutput, StateSequence, Stream, VisionFeature

logger = logging.getLogger(__name__)
VISION_KEYS = ("vision", "vision_intent", "vision_prediction")  # aux key = channel suffix


class PolicyOutputs:
    KEEP = 256  # requests whose goal is remembered for their deferred Stage 2 rollout

    def __init__(self, stream: Stream) -> None:
        self.stream = stream
        self._req_goal: dict[int, tuple[int, str | None]] = {}  # request_step -> (goal_epoch, goal_id)
        self._req_ids: dict[int, str] = {}
        self.unmatched = 0

    def clear(self) -> None:
        self._req_goal.clear()
        self._req_ids.clear()

    def remember(self, step: int, epoch: int, goal_id: str | None, request_id: str) -> None:
        if self._req_goal and step < max(self._req_goal):
            self.clear()
        self._req_goal[int(step)] = (epoch, goal_id)
        self._req_ids[int(step)] = request_id
        if len(self._req_goal) > self.KEEP:
            for s in sorted(self._req_goal)[: len(self._req_goal) - self.KEEP]:
                del self._req_goal[s]
                self._req_ids.pop(s, None)

    def write(
        self,
        step: int,
        epoch: int,
        goal_id: str | None,
        response: dict,
        diag: dict,
        aux: Mapping[str, Any],
        latency_ms: float,
        timestamp_ns: int,
    ) -> None:
        pred = aux.get("predicted_state")
        real = aux.get("realized_state")
        progress = diag.get("progress")
        self.stream.put(
            "policy.output",
            step,
            PolicyOutput(
                request_step=step,
                goal_id=goal_id,
                goal_epoch=epoch,
                chunk=response,
                progress=None if progress is None else float(progress),
                predicted_state=_state_seq(pred),
                realized_state=None
                if real is None
                else StateSequence(
                    target_steps=tuple(int(s) for s in real["steps"]), values=np.asarray(real["values"])
                ),
                latency_ms=latency_ms,
            ),
            timestamp_ns=timestamp_ns,
        )
        self._vision(step, aux, timestamp_ns)

    def _vision(self, step: int, aux: Mapping[str, Any], timestamp_ns: int | None = None) -> None:
        for key in VISION_KEYS:
            vis = aux.get(key)
            if not vis:
                continue
            for kind in ("realized", "pred"):
                part = vis.get(kind)
                if part is None:
                    continue
                frame_step = int(vis.get("step", step))
                target = frame_step if kind == "realized" else int(vis["target_step"])
                self.stream.put(
                    f"policy.{key}",
                    step,
                    VisionFeature(
                        kind=kind,
                        camera="all",
                        step=frame_step,
                        target_step=target,
                        features=np.asarray(part["features"]),
                        field_ids=np.asarray(part["field_ids"]),
                    ),
                    timestamp_ns=timestamp_ns,
                )

    def prediction(self, pred: dict, *, session_id: int, after_reset: bool, timestamp_ns: int | None = None) -> None:
        """Delayed Stage 2 rollout: vision prediction and predicted_state land on the originating request step."""
        self._vision(int(pred["request_step"]), pred, timestamp_ns)
        if pred.get("predicted_state") is not None:
            self.write_predicted_state(
                {"request_step": pred["request_step"], "request_id": pred.get("request_id"), **pred["predicted_state"]},
                session_id=session_id,
                after_reset=after_reset,
                timestamp_ns=timestamp_ns,
            )

    def write_predicted_state(
        self, payload: dict, *, session_id: int, after_reset: bool, timestamp_ns: int | None = None
    ) -> None:
        step = int(payload["request_step"])
        rec = self._req_goal.get(step)
        if payload.get("session_id", session_id) != session_id:
            rec = None
        request_id = payload.get("request_id")
        if request_id is not None and request_id != self._req_ids.get(step):
            rec = None
        elif request_id is None and after_reset:
            rec = None
        if rec is None:
            self.unmatched += 1
            logger.debug("policy.predicted_state for unknown request_step %s dropped", step)
            return
        epoch, goal_id = rec
        self.stream.put(
            "policy.predicted_state",
            step,
            PolicyOutput(request_step=step, goal_id=goal_id, goal_epoch=epoch, predicted_state=_state_seq(payload)),
            timestamp_ns=timestamp_ns,
        )


def _state_seq(seq: Mapping[str, Any] | None) -> StateSequence | None:
    if not seq:
        return None
    return StateSequence(
        target_steps=tuple(int(s) for s in seq["target_steps"]), values=np.asarray(seq["values"], dtype=np.float32)
    )
