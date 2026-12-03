"""``Tracer``: instruments one processing pass (trace) and every stage within it (span).

* **Can be switched off at zero cost**: with ``enabled=False``, ``with tracer.span(...)`` degrades to a no-op, so
  the instrumentation can stay on the hot path permanently.
* **Swallows no exceptions**: a span / trace records ``status="error"`` and ``detail`` and then **re-raises as is**;
  the diagnostics layer only observes and does not change semantics.
* **Replayable**: once written into the ``diagnostics.trace`` channel, a ``TraceRecord`` can be recorded, replayed
  and transported across processes; console / inspect read the same data.

stage is the only lookup key and must stay stable; the ones control currently uses are in ``docs/reference/diagnostics.md``.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from apexio.stream.diagnostics import log as _ctx
from apexio.stream.types import Span, TraceRecord

logger = logging.getLogger(__name__)


@dataclass
class TracerStats:
    traces: int = 0
    spans: int = 0
    errors: int = 0
    dropped: int = 0


class TraceHandle:
    """Handle of one trace: holds the span list; on ``end()`` they are gathered into a ``TraceRecord`` and emitted."""

    __slots__ = (
        "tracer",
        "trace_id",
        "kind",
        "step",
        "t0_ns",
        "meta",
        "_spans",
        "_stack",
        "_status",
        "_detail",
        "_ended",
    )

    def __init__(
        self,
        tracer: Tracer,
        trace_id: str,
        kind: str,
        step: int,
        t0_ns: int,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.tracer = tracer
        self.trace_id = trace_id
        self.kind = kind
        self.step = int(step)
        self.t0_ns = int(t0_ns)
        self.meta: dict = dict(meta or {})
        self._spans: list = []
        self._stack: list = []
        self._status = "ok"
        self._detail = ""
        self._ended = False

    @contextmanager
    def span(self, stage: str, step: int | None = None, **meta: Any) -> Iterator[Span]:
        """Record one stage; an exception is recorded as ``status="error"`` and then re-raised as is."""
        if not self.tracer.enabled:
            yield _NULL_SPAN
            return
        st = int(self.step if step is None else step)
        par = self._stack[-1] if self._stack else ""
        t0 = self.tracer.clock()
        self._stack.append(stage)
        prev_stage = _ctx.get_context()[3]
        _ctx.set_stage(stage)
        status, detail = "ok", ""
        try:
            yield Span(stage=stage, step=st, t0_ns=t0, t1_ns=0, parent=par, meta=meta)
        except BaseException as exc:
            status, detail = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._stack.pop()
            _ctx.set_stage(prev_stage)
            self._add(
                Span(
                    stage=stage,
                    step=st,
                    t0_ns=t0,
                    t1_ns=self.tracer.clock(),
                    status=status,
                    parent=par,
                    detail=detail,
                    meta=meta,
                )
            )

    def mark(self, stage: str, *, t0_ns: int, t1_ns: int | None = None, **meta: Any) -> Span:
        """Record an interval whose start was already measured outside (``t1_ns`` defaults to now)."""
        if not self.tracer.enabled:
            return _NULL_SPAN
        sp = Span(
            stage=stage,
            step=self.step,
            t0_ns=int(t0_ns),
            t1_ns=int(self.tracer.clock() if t1_ns is None else t1_ns),
            meta=dict(meta),
        )
        self._add(sp)
        return sp

    def note(self, **fields: Any) -> None:
        self.meta.update(fields)

    def bind_step(self, step: int) -> None:
        """When the step is determined only during processing (protocol front end), fill it in on the trace."""
        self.step = int(step)
        _ctx.set_trace(self.trace_id or None, self.step, self.kind)

    def _on_error(self, exc: BaseException) -> None:
        """The trace ended with an exception: set the status and log the stack once while the trace context is still
        there (the span level does not log it, to avoid duplicates)."""
        self._status, self._detail = "error", f"{type(exc).__name__}: {exc}"
        if self.tracer.enabled and self.trace_id and isinstance(exc, Exception):
            stage = next((s.stage for s in self._spans if s.status == "error"), "")
            logger.error("%s failed", self.kind, exc_info=exc, extra={"stage": stage})

    def _add(self, sp: Span) -> None:
        stats = self.tracer.stats
        if len(self._spans) < self.tracer.max_spans:
            self._spans.append(sp)
        else:
            stats.dropped += 1
        stats.spans += 1
        if sp.status not in ("ok", "skip"):
            stats.errors += 1

    def end(self) -> TraceRecord:
        rec = TraceRecord(
            trace_id=self.trace_id,
            kind=self.kind,
            step=self.step,
            t0_ns=self.t0_ns,
            t1_ns=self.tracer.clock(),
            spans=tuple(self._spans),
            status=self._status,
            detail=self._detail,
            meta=self.meta,
        )
        if not self._ended:
            self._ended = True
            self.tracer._finish(rec)
        return rec


class Tracer:
    """Trace factory + statistics. With ``emit=None`` it only accumulates statistics (offline unit tests / log-only
    scenarios)."""

    max_spans = 256
    clock = staticmethod(time.time_ns)

    def __init__(self, emit: Callable[[TraceRecord], None] | None = None, *, enabled: bool = True) -> None:
        self.emit = emit
        self.enabled = bool(enabled)
        self.stats = TracerStats()
        self._local = threading.local()

    def begin(self, kind: str, step: int = -1, *, meta: Mapping[str, Any] | None = None) -> TraceHandle:
        """Open a trace and return its handle (span/mark/end can be called from any thread)."""
        return TraceHandle(self, f"{kind}-{uuid.uuid4().hex[:12]}", kind, int(step), self.clock(), meta)

    def _stack(self) -> list:
        st = getattr(self._local, "stack", None)
        if st is None:
            st = self._local.stack = []
        return st

    @property
    def current(self) -> TraceHandle | None:
        st = self._stack()
        return st[-1] if st else None

    @contextmanager
    def trace(self, kind: str, step: int = -1, *, meta: Mapping[str, Any] | None = None) -> Iterator[TraceHandle]:
        """One processing pass: opens a trace and automatically attaches ``trace_id`` to the logs of this thread. A
        nested call reuses the outer trace."""
        if not self.enabled:
            yield TraceHandle(self, "", kind, int(step), 0)
            return
        outer = self.current
        if outer is not None:
            yield outer
            return
        h = self.begin(kind, step, meta=meta)
        self._stack().append(h)
        prev = _ctx.get_context()
        _ctx.set_trace(h.trace_id, h.step, kind)
        try:
            yield h
        except BaseException as exc:
            h._on_error(exc)
            raise
        finally:
            self._stack().pop()
            _ctx.set_trace(prev[0], prev[1], prev[2])
            h.end()

    @contextmanager
    def span(self, stage: str, step: int | None = None, **meta: Any) -> Iterator[Span]:
        """One stage (attached to the current trace of this thread). Degrades to a no-op when no trace is active."""
        h = self.current
        if not self.enabled or h is None:
            yield _NULL_SPAN
            return
        with h.span(stage, step, **meta) as sp:
            yield sp

    def _finish(self, rec: TraceRecord) -> None:
        if not self.enabled:
            return
        self.stats.traces += 1
        if self.emit is not None:
            try:
                self.emit(rec)
            except Exception:  # a failed emit must not affect the business logic
                logger.exception("tracer.emit failed for trace %s", rec.trace_id)


_NULL_SPAN = Span(stage="", step=-1, t0_ns=0, t1_ns=0)
"""Placeholder return value of ``span()`` when there is no trace (immutable, safe to share)."""


def build_tracer(stream=None, *, enabled: bool = True) -> Tracer:
    """``TraceRecord`` is written into the stream's ``diagnostics.trace`` channel (via ``stream.put``; for a
    ``RemoteStream`` it is written to the hub)."""
    if stream is None:
        return Tracer(None, enabled=enabled)

    def emit(rec: TraceRecord) -> None:
        step = rec.step if rec.step >= 0 else (stream.head_step() or 0)
        stream.put("diagnostics.trace", step, rec)

    return Tracer(emit, enabled=enabled)


NULL_TRACER = Tracer(enabled=False)
"""The global null tracer: the module default; ``with NULL_TRACER.span(...)`` is a no-op anywhere."""
