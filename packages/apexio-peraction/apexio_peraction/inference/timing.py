"""Per-request stage timing for the policy server, on with ``APEXIO_PERACTION_TIMING=1``.

The server opens one :class:`StageTimer` per request; code on the request path wraps its stages in
``span("name")``. Spans nest into ``/``-joined paths (``engine/generate/prefix``), a repeated path sums
(``count`` > 1), and every span boundary synchronizes the CUDA device so GPU work is charged to the span
that launched it (this serializes CPU launch with GPU execution, so the timed total runs slightly above the
untimed one). Off by default: ``span`` returns a shared no-op context and nothing synchronizes.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time

import torch

ENABLED = os.environ.get("APEXIO_PERACTION_TIMING", "").strip().lower() in {"1", "true", "on", "yes"}

_NULL = contextlib.nullcontext()
_local = threading.local()


class StageTimer:
    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device if device is not None and device.type == "cuda" else None
        self.stages: dict[str, list] = {}
        self._stack: list[str] = []

    def _sync(self) -> None:
        if self.device is not None:
            torch.cuda.synchronize(self.device)

    @contextlib.contextmanager
    def span(self, name: str):
        self._stack.append(name)
        path = "/".join(self._stack)
        self._sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self._stack.pop()
            self.add(path, (time.perf_counter() - t0) * 1e3)

    def add(self, path: str, ms: float) -> None:
        entry = self.stages.setdefault(path, [0.0, 0])
        entry[0] += ms
        entry[1] += 1

    def result(self) -> dict:
        return {
            "stages_ms": {k: round(v[0], 3) for k, v in self.stages.items()},
            "counts": {k: v[1] for k, v in self.stages.items() if v[1] > 1},
        }


def start(device: torch.device | None = None) -> StageTimer | None:
    """Open this thread's stage timer for one request (``None`` when timing is off)."""
    _local.rec = StageTimer(device) if ENABLED else None
    return _local.rec


def finish() -> dict | None:
    rec = getattr(_local, "rec", None)
    _local.rec = None
    return rec.result() if rec is not None else None


def add(name: str, ms: float) -> None:
    """Charge ``ms`` measured elsewhere (e.g. on a worker thread) to ``name`` under the current span."""
    rec = getattr(_local, "rec", None)
    if rec is not None:
        rec.add("/".join([*rec._stack, name]), ms)


def span(name: str):
    """Time a stage of the current request; a no-op without an open recorder or inside a torch.compile trace."""
    if torch.compiler.is_compiling():
        return contextlib.nullcontext()
    rec = getattr(_local, "rec", None)
    return _NULL if rec is None else rec.span(name)
