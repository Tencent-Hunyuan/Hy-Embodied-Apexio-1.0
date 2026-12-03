"""``Timeline``: folds a pile of ``TraceRecord`` into a "continuously advancing time + step composite line" and renders
it as a terminal view.

This is the diagnostic view of ``apexio inspect`` (the console's step-scaled timeline is a different thing, see
``console/timeline_view.py``). The point is not "drawing it nicely" but making three things clear at once:

1. **Composite line**: the same X axis is step and wall-clock time at once. Normally ``t(step)`` is a straight line
   (slope = control period); as soon as the processing time of some step exceeds the control period, the curve
   "bulges", and where it bulges is where a beat was missed.
2. **Per-stage latency**: one swimlane per stage, showing heat bars of the time spent, by step.
   The brightest / tallest swimlane is the bottleneck stage.
3. **Anomaly location**: automatically marks ``slow_stage / error / missing_stage / step_regression /
   stall / clock_skew``, *each with one sentence on the likely cause and what to check*, pointing straight at the bug.

Pure functions, no third-party dependencies; ``render_ansi`` draws with terminal characters, ``render_text`` is for
export.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from apexio.stream.diagnostics.log import _BOLD, _CYAN, _DIM, _GREY, _RESET
from apexio.stream.types import HealthRecord, TraceRecord

# Canonical order of the stages (swimlanes are rendered in this order; absent ones are skipped, extra ones go last).
CANONICAL_STAGES: tuple[str, ...] = (
    "wire.parse",
    "obs.put",
    "lock.wait",
    "policy.infer",
    "policy.write",
    "lane.sample",
    "unattributed",
)
UNATTRIBUTED = "unattributed"  # pseudo stage: the trace's total time minus the sum of the top-level spans

_BLOCKS = " ▁▂▃▄▅▆▇█"
_RED = "\x1b[38;5;203m"
_YELLOW = "\x1b[38;5;214m"
_GREEN = "\x1b[38;5;114m"
_LABEL_W = 14  # the label column of the terminal view


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TimelinePoint:
    """One point of one trace on the composite line."""

    trace_id: str
    kind: str
    step: int
    t0_ns: int
    t1_ns: int
    total_ms: float
    status: str
    stages: Mapping[str, float]  # stage -> ms


@dataclass(frozen=True)
class StageStats:
    stage: str
    n: int
    p50: float
    p95: float
    p99: float
    max: float
    last: float
    errors: int
    share: float  # average share of the whole trace's total time


@dataclass(frozen=True)
class Anomaly:
    step: int
    kind: str
    stage: str
    detail: str
    hint: str = ""


@dataclass
class Timeline:
    traces: tuple
    stages: tuple
    points: tuple
    per_stage: Mapping[str, StageStats]
    step_range: tuple
    t_range: tuple
    duration_ms: float  # wall-clock span from the first to the last trace
    fps: float  # observed steps per second
    anomalies: tuple = ()
    gap_steps: tuple = ()
    span_stats: Mapping[str, Any] = field(default_factory=dict)  # whole-trace duration statistics

    @property
    def num_traces(self) -> int:
        return len(self.traces)

    def __len__(self) -> int:
        return len(self.traces)


def _pct(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac)


def _ordered_stages(present: Iterable[str]) -> tuple:
    seen = set(present)
    known = [s for s in CANONICAL_STAGES if s in seen and s != UNATTRIBUTED]
    extra = sorted(seen - set(CANONICAL_STAGES))
    return tuple(known + extra + ([UNATTRIBUTED] if UNATTRIBUTED in seen else []))


# --------------------------------------------------------------------------- #
# Folding
# --------------------------------------------------------------------------- #


def build_timeline(
    traces: Iterable[TraceRecord],
    *,
    slow_ms: float | None = None,
    now_ns: int | None = None,
    stall_s: float = 1.0,
    health: Iterable[Any] = (),
    main_kind: str = "infer",
    seen_ns: Mapping[str, int] | None = None,
) -> Timeline:
    """With ``now_ns`` None, idle / role_silent are not judged (offline recording). ``health``: the items of the
    ``diagnostics.health`` channel (``Item`` whose value is a ``HealthRecord``). ``seen_ns``: trace_id -> the
    ``Item.t_ns`` with which that trace was written into the stream."""
    seen_ns = seen_ns or {}
    recs = sorted((r for r in traces if isinstance(r, TraceRecord)), key=lambda r: (r.t0_ns, r.step))
    points, anomalies, errors = _fold(recs)
    stages = _ordered_stages({s for p in points for s in p.stages})
    per_stage = _stage_stats(stages, points, errors)

    # ---- Composite line: step monotonicity, time gaps, missed beats. Only the main control loop is looked at (infer
    # by default; when it is absent, the kind with the most records): the traces of cognition_sys2 / trigger
    # (cognition_sys2.round / trigger.decide) take step from their own contexts, and mixing them in would falsely
    # report step regressions and missed beats.
    points = _main_loop(points, main_kind)
    gap_steps, fwd, gaps = _step_gaps(points)
    anomalies += gaps
    anomalies += _stalls(fwd)
    anomalies += _idle(points, now_ns, seen_ns, stall_s)
    anomalies += _missing_stages(points, len(recs))
    anomalies += _slow_stages(per_stage, points, slow_ms)
    anomalies.extend(_health_anomalies(health, now_ns))

    t_range = (recs[0].t0_ns, recs[-1].t1_ns) if recs else (0, 0)
    duration_ms = (t_range[1] - t_range[0]) / 1e6 if recs else 0.0
    fps = 0.0
    if recs and duration_ms > 0:
        n_steps = max(1, points[-1].step - points[0].step) if points else 1
        fps = n_steps / (duration_ms / 1000.0)
    anomalies.sort(key=lambda a: (a.step, a.kind))
    return Timeline(
        traces=tuple(recs),
        stages=stages,
        points=tuple(points),
        per_stage=per_stage,
        step_range=(points[0].step, points[-1].step) if points else (-1, -1),
        t_range=t_range,
        duration_ms=duration_ms,
        fps=fps,
        anomalies=tuple(anomalies),
        gap_steps=tuple(gap_steps),
        span_stats=_span_stats(points),
    )


def _fold(recs: Sequence[TraceRecord]) -> tuple[list[TimelinePoint], list[Anomaly], dict[str, int]]:
    """One point per trace, the error anomalies, and the number of errors per stage."""
    points: list[TimelinePoint] = []
    anomalies: list[Anomaly] = []
    errors: dict[str, int] = {}
    for r in recs:
        by = r.by_stage()
        durations = {s: sp.duration_ms for s, sp in by.items()}
        if by:  # the time outside the top-level stages (waiting for a lock / uninstrumented code) must be visible too
            durations[UNATTRIBUTED] = max(0.0, r.duration_ms - sum(sp.duration_ms for sp in r.spans if not sp.parent))
        points.append(TimelinePoint(r.trace_id, r.kind, r.step, r.t0_ns, r.t1_ns, r.duration_ms, r.status, durations))
        for s, sp in by.items():
            if sp.status not in ("ok", "skip"):
                errors[s] = errors.get(s, 0) + 1
                anomalies.append(
                    Anomaly(
                        r.step, "error", s, f"{sp.detail or sp.status} (trace {r.trace_id})", _HINT.get("error", "")
                    )
                )
        if r.status not in ("ok", "skip"):
            if not any(a.step == r.step and a.kind == "error" for a in anomalies):
                anomalies.append(Anomaly(r.step, "error", r.kind, r.detail or r.status, _HINT.get("error", "")))
    return points, anomalies, errors


def _stage_stats(stages: tuple, points: Sequence[TimelinePoint], errors: Mapping[str, int]) -> dict[str, StageStats]:
    """Per stage, over every trace that has it (in trace order): its durations and their share of the trace's total."""
    per_stage: dict[str, StageStats] = {}
    for s in stages:
        seq = [p.stages[s] for p in points if s in p.stages]
        if not seq:
            continue
        vals = sorted(seq)
        shares = [p.stages[s] / max(p.total_ms, 1e-9) for p in points if s in p.stages]
        per_stage[s] = StageStats(
            stage=s,
            n=len(vals),
            p50=_pct(vals, 0.5),
            p95=_pct(vals, 0.95),
            p99=_pct(vals, 0.99),
            max=vals[-1],
            last=seq[-1],
            errors=errors.get(s, 0),
            share=sum(shares) / max(1, len(shares)),
        )
    return per_stage


def _main_loop(points: list[TimelinePoint], main_kind: str) -> list[TimelinePoint]:
    """The points of ``main_kind``; without one, of the kind with the most records."""
    if not points:
        return points
    kinds = {p.kind for p in points}
    if main_kind not in kinds:
        from collections import Counter

        main_kind = Counter(p.kind for p in points).most_common(1)[0][0]
    return [p for p in points if p.kind == main_kind]


def _step_gaps(points: Sequence[TimelinePoint]) -> tuple[list[tuple], list[tuple], list[Anomaly]]:
    """The steps that go back or jump: ``(gap_steps, forward pairs (point, Δstep, Δt ms), anomalies)``."""
    # One request may cover several steps (asynchronous chunk refill): the beat is computed over "adjacent requests",
    # and Δstep is compared only with its median
    pairs = [(points[i - 1], points[i]) for i in range(1, len(points))]
    fwd = [(b, b.step - a.step, (b.t0_ns - a.t0_ns) / 1e6) for a, b in pairs if b.step > a.step]
    med_dstep = _pct(sorted(d for _, d, _ in fwd), 0.5) if fwd else 1.0
    gap_steps: list[tuple] = []
    out: list[Anomaly] = []
    for a, b in pairs:
        d = b.step - a.step
        if d < 0 or d > max(1.0, 2.0 * med_dstep):
            gap_steps.append((a.step, b.step, d))
            kind = "step_regression" if d < 0 else "step_gap"
            out.append(
                Anomaly(
                    b.step, kind, "", f"step {a.step} → {b.step} (Δ={d}, usual Δ≈{med_dstep:g})", _HINT.get(kind, "")
                )
            )
    return gap_steps, fwd, out


def _stalls(fwd: Sequence[tuple]) -> list[Anomaly]:
    """Missed beat: the interval between adjacent requests is significantly larger than the normal request
    interval."""
    out: list[Anomaly] = []
    dts = sorted(dt for _, _, dt in fwd if dt > 0)
    if len(dts) >= 2:
        med = _pct(dts, 0.5)
        for b, _, dt_ms in fwd:
            if med > 0 and dt_ms > max(2.5 * med, med + 20.0):
                out.append(
                    Anomaly(
                        b.step,
                        "stall",
                        "",
                        f"request interval {dt_ms:.1f}ms >> usual ~{med:.1f}ms",
                        _HINT.get("stall", ""),
                    )
                )
    return out


def _idle(
    points: Sequence[TimelinePoint], now_ns: int | None, seen_ns: Mapping[str, int], stall_s: float
) -> list[Anomaly]:
    """Gap: nothing new between the last main-loop trace and now (stuck). Computed from Item.t_ns: replay shifts only
    the item times, the times inside the records do not change."""
    if not points or now_ns is None:
        return []
    idle_ms = (now_ns - seen_ns.get(points[-1].trace_id, points[-1].t1_ns)) / 1e6
    if idle_ms <= stall_s * 1000.0:
        return []
    return [Anomaly(points[-1].step, "idle", "", f"no new trace for {idle_ms / 1000.0:.1f}s", _HINT.get("idle", ""))]


def _missing_stages(points: Sequence[TimelinePoint], n_recs: int) -> list[Anomaly]:
    """Missing stages: the baseline is "the stages that appear in more than half (and at least 2) of the traces", so
    low-frequency / optional stages are not falsely reported."""
    expected_stages: list = []
    if len(points) >= 4:
        from collections import Counter

        cnt: Counter = Counter()
        for p in points:
            cnt.update(k for k in p.stages if k != UNATTRIBUTED)
        floor = max(2, 0.5 * len(points))
        expected_stages = [s for s, c in cnt.items() if c >= floor]
    out: list[Anomaly] = []
    if expected_stages and n_recs >= 2:
        for s in expected_stages:
            missing = [p for p in points if s not in p.stages]
            if missing and len(missing) >= max(2, len(points) // 2):
                out.append(
                    Anomaly(
                        missing[0].step,
                        "missing_stage",
                        s,
                        f"{len(missing)}/{len(points)} traces lack this stage",
                        _HINT.get("missing_stage", ""),
                    )
                )
    return out


def _slow_stages(
    per_stage: Mapping[str, StageStats], points: Sequence[TimelinePoint], slow_ms: float | None
) -> list[Anomaly]:
    """Slow stages: the p95 of a stage exceeds the threshold -> a constant bottleneck; only individual occurrences
    exceed it -> an occasional spike (only the stages of the main control loop are looked at; a cognition_sys2 LLM
    measured in seconds is normal and is not alerted on by the control-loop threshold)."""
    main_stages = {s for p in points for s in p.stages}
    out: list[Anomaly] = []
    if slow_ms is None:
        return out
    for s, st in per_stage.items():
        if s not in main_stages:
            continue
        if st.p95 >= slow_ms:
            out.append(
                Anomaly(
                    points[-1].step if points else -1,
                    "slow_stage",
                    s,
                    f"p95={st.p95:.2f}ms ≥ {slow_ms}ms (max={st.max:.2f}ms)",
                    _HINT.get("slow_stage", ""),
                )
            )
        elif st.max >= slow_ms:
            out.append(_slow_spike(s, st, points, slow_ms))
    return out


def _slow_spike(s: str, st: StageStats, points: Sequence[TimelinePoint], slow_ms: float) -> Anomaly:
    worst = max(
        (p for p in points if p.stages.get(s, 0.0) >= slow_ms),
        key=lambda p: p.stages.get(s, 0.0),
        default=None,
    )
    return Anomaly(
        worst.step if worst else -1,
        "slow_spike",
        s,
        f"occasional spike {st.max:.2f}ms ≥ {slow_ms}ms (p50={st.p50:.2f}ms)",
        _HINT.get("slow_spike", ""),
    )


def _span_stats(points: Sequence[TimelinePoint]) -> dict[str, Any]:
    """Whole-trace duration statistics of the main loop."""
    totals = sorted(p.total_ms for p in points)
    return {
        "n": len(points),
        "p50": _pct(totals, 0.5),
        "p95": _pct(totals, 0.95),
        "p99": _pct(totals, 0.99),
        "max": totals[-1] if totals else 0.0,
        "errors": sum(1 for p in points if p.status not in ("ok", "skip")),
    }


def _health_anomalies(items: Iterable[Any], now_ns: int | None) -> list:
    """Per process: it restarted → ``role_restarted``; a counter grew since this start → ``counter``; it stopped
    reporting → ``role_silent``."""
    by_role: dict[str, list] = {}
    for it in items:
        if isinstance(getattr(it, "value", None), HealthRecord):
            by_role.setdefault(it.value.role, []).append(it)
    out: list[Anomaly] = []
    for role, rows in by_role.items():
        last = rows[-1]
        seg = [it for it in rows if it.value.started_ns == last.value.started_ns]
        if len(seg) < len(rows):
            out.append(
                Anomaly(
                    seg[0].step,
                    "role_restarted",
                    role,
                    "the process restarted within the window",
                    _HINT["role_restarted"],
                )
            )
        base = seg[0].value.counters
        for key, v in last.value.counters.items():
            d = int(v) - int(base.get(key, 0))
            if d > 0:
                out.append(
                    Anomaly(last.step, "counter", f"{role}.{key}", f"+{d} ({v} since this start)", _HINT["counter"])
                )
        if now_ns is not None and (now_ns - last.timestamp_ns) / 1e9 > 3.0:
            out.append(
                Anomaly(
                    last.step,
                    "role_silent",
                    role,
                    f"no health report for {(now_ns - last.timestamp_ns) / 1e9:.1f}s",
                    _HINT["role_silent"],
                )
            )
    return out


_HINT = {
    "counter": (
        "this counter grows only when something goes wrong: read that process's log over the same period "
        "(stage = process.counter)."
    ),
    "role_restarted": "the process restarted: read its CRITICAL / uncaught log lines before the last exit.",
    "role_silent": "the process stopped reporting: it died, hangs, or lost the hub.",
    "slow_stage": (
        "this stage is the bottleneck: look inside it for blocking IO, large array copies or CPU work left on the loop."
    ),
    "slow_spike": (
        "an occasional spike: mostly GC, a first compile, allocation or the peer's jitter; "
        "read the logs and meta of this step's trace."
    ),
    "error": (
        "the stage raised (the tracer recorded it and re-raised): read the log lines of the same trace_id (exc stack)."
    ),
    "missing_stage": (
        "the stage was never entered: check whether its span is short-circuited "
        "(an early return, a swallowed exception, a config switch)."
    ),
    "step_gap": (
        "the step jumped: the protocol front end dropped requests, or a replay / recording seam; "
        "check that obs.state is continuous."
    ),
    "step_regression": (
        "the step went back: a new session / reset not isolated, or two producers mixed into one stream."
    ),
    "stall": (
        "the control period stretched: one request took longer than a beat, usually a synchronous GPU wait or a lock."
    ),
    "idle": (
        "no new step for a long time: the front end disconnected, the robot stopped sending, "
        "or the control thread hangs."
    ),
}


def _trace_items(stream, channel: str, lo: int | None, hi: int | None, last: int | None) -> list:
    if not stream.has(channel):
        return []
    items = stream.channel(channel).slice_steps(-(1 << 62) if lo is None else lo, (1 << 62) if hi is None else hi)
    return [it for it in (items[-last:] if last else items) if isinstance(it.value, TraceRecord)]


def read_traces(
    stream,
    *,
    channel: str = "diagnostics.trace",
    lo: int | None = None,
    hi: int | None = None,
    last: int | None = None,
) -> list[TraceRecord]:
    """Read the ``TraceRecord`` items in the ``diagnostics.trace`` channel from a stream / mirror."""
    return [it.value for it in _trace_items(stream, channel, lo, hi, last)]


def timeline_from_stream(
    stream,
    *,
    channel: str = "diagnostics.trace",
    lo: int | None = None,
    hi: int | None = None,
    last: int | None = None,
    now_ns: int | None = None,
    **kw: Any,
) -> Timeline:
    """Read the ``diagnostics.trace`` channel directly from a stream / mirror and fold it into a Timeline. idle is
    judged only when a live caller passes ``now_ns=time.time_ns()``."""
    items = _trace_items(stream, channel, lo, hi, last)
    health = (
        stream.channel("diagnostics.health").slice_steps(-(1 << 62), 1 << 62)
        if stream.has("diagnostics.health")
        else ()
    )
    return build_timeline(
        [it.value for it in items],
        now_ns=now_ns,
        health=health,
        seen_ns={it.value.trace_id: it.timestamp_ns for it in items},
        **kw,
    )


def find_trace(recs: Sequence[TraceRecord], step: int, *, main_kind: str = "infer") -> tuple[TraceRecord | None, bool]:
    """The trace for a given step: the main control loop is preferred; returns ``(trace, whether it is an exact hit)``,
    or ``(None, False)`` when there is no trace."""
    pool = [r for r in recs if r.kind == main_kind] or list(recs)
    exact = [r for r in pool if r.step == step]
    if exact:
        return exact[-1], True
    return (min(pool, key=lambda r: abs(r.step - step)), False) if pool else (None, False)


# --------------------------------------------------------------------------- #
# Rendering: ANSI terminal view
# --------------------------------------------------------------------------- #


def _bar(value: float, vmax: float, width: int = 1) -> str:
    if vmax <= 0 or value <= 0:
        return _BLOCKS[0] * width
    idx = 1 + int(round((len(_BLOCKS) - 2) * min(1.0, value / vmax)))
    return _BLOCKS[idx] * width


def _heat(frac: float) -> str:
    if frac < 0.25:
        return _GREEN
    if frac < 0.5:
        return _CYAN
    if frac < 0.75:
        return _YELLOW
    return _RED


def render_ansi(
    tl: Timeline,
    *,
    width: int | None = None,
    lanes_steps: int = 60,
    color: bool = True,
) -> str:
    """Render as multi-line terminal text. With ``color=False`` it is plain text (for export / logs)."""
    w = width or max(80, shutil.get_terminal_size((110, 30)).columns)
    c = color

    def paint(s: str, code: str) -> str:
        return f"{code}{s}{_RESET}" if c else s

    out = _header_lines(tl, paint)
    if not tl.points:
        out.append("")
        out.append(
            paint("  (the trace channel is empty: is control's tracer on? see docs/reference/diagnostics.md)", _YELLOW)
        )
        out.extend(_anomaly_lines(tl, paint))
        return "\n".join(out)

    # ---------------- composite line: step→time ----------------
    # All swimlanes share one X axis: each column = one recent step. The "composite line" is drawn first, at the top:
    # the wall-clock interval of that step (relative to the control beat); it bulges high where a beat is missed.
    n = min(lanes_steps, len(tl.points))
    recent = tl.points[-n:]
    out += _composite_lines(tl, recent, n, paint, c)
    out += _stage_lines(tl, recent, paint, c)
    out += _waterfall_lines(tl.traces[-1], w, paint, c)
    out.extend(_anomaly_lines(tl, paint))
    return "\n".join(out)


def _header_lines(tl: Timeline, paint) -> list[str]:
    span_s = tl.duration_ms / 1000.0
    head = (
        f"{paint('◆', _CYAN)} {paint('apexio', _BOLD)}  "
        f"t=+{span_s:6.2f}s  step={tl.step_range[1] if tl.step_range[1] >= 0 else '-'}"
        f"  span={tl.step_range[0]}..{tl.step_range[1]}  traces={tl.num_traces}"
        f"  fps={tl.fps:5.1f}"
    )
    out = [head]
    st = tl.span_stats
    if st.get("n"):
        out.append(
            paint(
                f"  trace ms: p50={st['p50']:.2f}  p95={st['p95']:.2f}  p99={st['p99']:.2f}  max={st['max']:.2f}"
                f"  errors={st['errors']}",
                _GREY,
            )
        )
    return out


def _composite_lines(tl: Timeline, recent: Sequence[TimelinePoint], lane_w: int, paint, c: bool) -> list[str]:
    label_w = _LABEL_W
    out: list[str] = []
    dt_ms: list[float] = []
    for i in range(1, len(tl.points)):
        a, b = tl.points[i - 1], tl.points[i]
        if b.step > a.step:
            dt_ms.append((b.t0_ns - a.t0_ns) / 1e6)
    med_dt = sorted(dt_ms)[len(dt_ms) // 2] if dt_ms else 0.0

    out.append("")
    out.append(
        paint(
            f"  time · step composite line   one column = one request ({recent[0].step}→{recent[-1].step})"
            f"  bar = interval between adjacent requests, reference = usual interval {med_dt:.1f}ms",
            _DIM,
        )
    )
    series = dt_ms[-lane_w:]
    pad = " " * (lane_w - len(series))
    vmax_dt = max(max(series, default=0.0), med_dt * 2, 1.0)
    row = "".join(
        (_heat(v / max(med_dt * 3, 1e-9)) if c else "") + _bar(v, vmax_dt) + (_RESET if c else "") for v in series
    )
    over = sum(1 for v in series if v > med_dt * 1.5)
    out.append(
        f"  {paint('Δt(ms)', _GREY):<{label_w}}{pad}{row}" + paint(f"   >1.5× beat: {over}", _YELLOW if over else _GREY)
    )
    return out


def _stage_lines(tl: Timeline, recent: Sequence[TimelinePoint], paint, c: bool) -> list[str]:
    label_w = _LABEL_W
    out = [paint("  stage latency       bar = the stage's duration at that step", _DIM)]
    for s in tl.stages:
        stat = tl.per_stage.get(s)
        if stat is None:
            continue
        vals = [p.stages.get(s, 0.0) for p in recent]
        vmax = stat.max or stat.p95 or 1.0  # the bar height is normalized by the maximum duration
        vp95 = stat.p95 or stat.max or 1.0  # the color is normalized by p95 (p95 and above = red)
        cells = "".join((_heat(v / vp95) if c else "") + _bar(v, vmax) + (_RESET if c else "") for v in vals)
        tail = f"   p50={stat.p50:6.2f} p95={stat.p95:6.2f} max={stat.max:6.2f}  share={stat.share * 100:4.1f}%"
        if stat.errors:
            tail += paint(f"  err={stat.errors}", _RED)
        out.append(f"  {s:<{label_w}}{cells}" + paint(tail, _GREY))
    return out


def _waterfall_lines(last: TraceRecord, w: int, paint, c: bool) -> list[str]:
    """The waterfall of the latest trace."""
    label_w = _LABEL_W
    out = [
        "",
        paint(
            f"  latest trace {last.trace_id}  ({last.kind} step={last.step}, {last.duration_ms:.2f}ms, {last.status})",
            _BOLD,
        ),
    ]
    wf_w = max(20, w - label_w - 26)
    tot = max(last.duration_ms, 1e-9)
    for sp in sorted(last.spans, key=lambda x: x.t0_ns):
        left = int(round((sp.t0_ns - last.t0_ns) / 1e6 / tot * wf_w))
        size = max(1, int(round(sp.duration_ms / tot * wf_w)))
        track = " " * left + _heat(sp.duration_ms / tot) + "█" * size + _RESET if c else " " * left + "#" * size
        tag = "" if sp.status in ("ok", "skip") else paint(f" [{sp.status}]", _RED)
        meta = " " + " ".join(f"{k}={v}" for k, v in list(sp.meta.items())[:3]) if sp.meta else ""
        out.append(
            f"  {sp.stage:<{label_w}}{track} {sp.duration_ms:6.2f}ms "
            f"{100 * sp.duration_ms / tot:5.1f}%{tag}{paint(meta, _GREY)}"
        )
    return out


def _anomaly_lines(tl: Timeline, paint) -> list:
    if not tl.anomalies:
        return ["", paint("  ✓ no anomalies", _GREEN)]
    out = ["", paint(f"  ⚠ {len(tl.anomalies)} anomalies", _YELLOW)]
    for a in tl.anomalies[-8:]:
        head_a = f"  step={a.step:<7} {a.kind:<15} {a.stage:<14}"
        out.append(paint(head_a, _RED if a.kind in ("error", "step_regression", "role_silent") else _YELLOW) + a.detail)
        if a.hint:
            out.append(paint(f"    ↳ {a.hint}", _GREY))
    return out


def render_text(tl: Timeline, *, width: int = 110) -> str:
    """Plain-text version (no ANSI), for file export / snapshot comparison."""
    return render_ansi(tl, width=width, color=False)


def render_json(tl: Timeline) -> dict:
    """Structured snapshot for the front end (console)."""
    return {
        "n": tl.num_traces,
        "step_range": list(tl.step_range),
        "t_range": list(tl.t_range),
        "duration_ms": tl.duration_ms,
        "fps": tl.fps,
        "stages": list(tl.stages),
        "span_stats": dict(tl.span_stats),
        "per_stage": {s: st.__dict__ for s, st in tl.per_stage.items()},
        "points": [
            {
                "trace": p.trace_id,
                "kind": p.kind,
                "step": p.step,
                "t0": p.t0_ns,
                "t1": p.t1_ns,
                "ms": p.total_ms,
                "status": p.status,
                "stages": dict(p.stages),
            }
            for p in tl.points
        ],
        "traces": [
            {
                "trace": r.trace_id,
                "kind": r.kind,
                "step": r.step,
                "t0": r.t0_ns,
                "t1": r.t1_ns,
                "status": r.status,
                "detail": r.detail,
                "meta": dict(r.meta),
                "spans": [
                    {
                        "stage": s.stage,
                        "step": s.step,
                        "t0": s.t0_ns,
                        "t1": s.t1_ns,
                        "status": s.status,
                        "parent": s.parent,
                        "detail": s.detail,
                        "ms": s.duration_ms,
                        "meta": dict(s.meta),
                    }
                    for s in r.spans
                ],
            }
            for r in tl.traces[-40:]
        ],
        "anomalies": [a.__dict__ for a in tl.anomalies],
        "gap_steps": [list(g) for g in tl.gap_steps],
    }
