"""Pair predictions by target step. Emit numbers, never scene semantics."""

from __future__ import annotations

import numpy as np

from apexio.stream import PolicyOutput, VisionFeature


class DiscrepancyTracker:
    def __init__(self, max_vis_lag: int = 15) -> None:
        self.traj: dict = {}  # request_step -> {target_step: predicted state}
        self.real: dict = {}  # step -> realized state not yet covered by any rollout
        self.vision: dict = {}  # cam -> {target_step: pred VisionFeature}
        self.max_vis_lag = max_vis_lag

    def reset(self) -> None:
        self.traj.clear()
        self.real.clear()
        self.vision.clear()

    def _pair(self, step: int, real: np.ndarray) -> float | None:
        # Requests overlap at the request rate (~14 Hz): score against the oldest rollout covering the step
        # (its full horizon, ~1 s), not the newest, which predicted it only one request earlier.
        owner = min((q for q, t in self.traj.items() if step in t), default=None)
        if owner is None:
            return None
        pred = self.traj[owner][step]
        for q in list(self.traj):
            self.traj[q] = {t: x for t, x in self.traj[q].items() if t > step}
            if not self.traj[q]:
                del self.traj[q]
        if pred.shape == real.shape and pred.size:
            error = float(np.linalg.norm(pred - real))
            return error if np.isfinite(error) else None
        return None

    def ingest(self, item) -> dict[str, float]:
        out: dict[str, float] = {}
        v = item.value
        if isinstance(v, PolicyOutput):
            self._output(v, out)
        elif isinstance(v, VisionFeature):
            self._vision_feature(v, out)
        # A bounded pairing buffer; missing observations are simply not paired.
        for pending in (self.traj, self.real, *self.vision.values()):
            while len(pending) > 256:
                del pending[next(iter(pending))]
        return out

    def _output(self, v: PolicyOutput, out: dict[str, float]) -> None:
        """A policy output: its progress, and the state error of the realized states a rollout now covers."""
        if v.progress is not None:
            out["progress"] = float(v.progress)
        if v.predicted_state is not None:
            self.traj[int(v.request_step)] = {
                int(t): np.asarray(x) for t, x in zip(v.predicted_state.target_steps, v.predicted_state.values)
            }
        if v.realized_state is not None:
            for step, vec in zip(v.realized_state.target_steps, v.realized_state.values):
                self.real[int(step)] = np.asarray(vec)
        if self.real:  # older than two horizons: no rollout will ever cover it
            newest = max(self.real)
            self.real = {s: x for s, x in self.real.items() if s >= newest - 2 * self.max_vis_lag}
        errors = []
        for step in sorted(self.real):  # a rollout may arrive after its realized state (deferred predicted_state)
            if any(step in t for t in self.traj.values()):
                error = self._pair(step, self.real.pop(step))
                if error is not None:
                    errors.append(error)
        if errors:
            out["state_error"] = max(errors)

    def _vision_feature(self, v: VisionFeature, out: dict[str, float]) -> None:
        preds = self.vision.setdefault(v.camera, {})
        if v.kind == "pred":
            preds[int(v.target_step)] = v
        # Realized features exist only at request heads (~every 14 steps) while predictions target the next
        # image frame (+5), so equal target steps never meet: pair with the latest prediction already due.
        due = [t for t in preds if t <= v.step <= t + self.max_vis_lag] if v.kind == "realized" else []
        if due:
            p, r = preds.pop(max(due)), v
            for t in [t for t in preds if t <= v.step]:
                del preds[t]
            error = _vision_error(p, r)
            if error is not None:
                out["vision_error"] = error


def _vision_error(p: VisionFeature, r: VisionFeature) -> float | None:
    """1 - cosine per field of the prediction ``p`` and the realized feature ``r``, the mean of the worst 10 %; None
    when they do not compare."""
    if p.features.shape == r.features.shape and np.array_equal(p.field_ids, r.field_ids):
        a, b = p.features.astype(float), r.features.astype(float)
        if a.ndim == 2 and a.size:
            den = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-6)
            delta = np.clip(1 - (a * b).sum(-1) / den, 0, 2)
            k = max(1, int(np.ceil(len(delta) * 0.1)))
            error = float(np.sort(delta)[-k:].mean())
            if np.isfinite(error):
                return error
    return None
