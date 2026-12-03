"""``StepTimelineView``: flattens the public time-series stream into one timeline on the client step ruler.

Only the real records on the stream are used; nothing is interpolated, extrapolated or derived from the control rate.
"""

from __future__ import annotations

import threading
import time
from bisect import bisect_right
from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np

_SPARSE = ("control.goal", "system.event", "control.command", "control.report", "control.lane")
RULER = ("step", "ts", "recv", "req", "rev", "img", "exec")  # the ruler's columns = a ruler row, in this order
LISTS = ("ruler", "requests", "chunks", "goals", "events", "surprises", "signals", "commands", "reports")


def _short(v: Any, width: int = 160) -> str:
    s = "" if v is None else str(v)
    return s if len(s) <= width else s[: width - 1] + "…"


def _scalars(d: Mapping[str, Any] | None, limit: int = 8) -> dict:
    out: dict = {}
    for k, v in list(dict(d or {}).items())[:limit]:
        if isinstance(v, bool) or v is None:
            out[str(k)] = v
        elif isinstance(v, (int, float)):
            out[str(k)] = round(float(v), 5)
        elif hasattr(v, "item") and getattr(v, "size", 2) == 1:
            out[str(k)] = round(float(v.item()), 5)
        else:
            out[str(k)] = _short(v, 60)
    return out


def _evt_label(kind: str, payload: Mapping[str, Any] | None) -> str:
    """Lane label: which signal woke Cognition-Sys2."""
    p = dict(payload or {})
    if kind == "presence":
        return {"enter": "person in", "leave": "person out"}.get(str(p.get("mark")), "presence")
    if kind != "review":
        return kind
    reason = p.get("reason")
    if reason == "surprise":
        name = {"vision": "vis_surprise", "state": "state_surprise"}.get(str(p.get("signal")), "surprise")
        for key, fallback in (("vision_error", "vis_surprise"), ("state_error", "state_surprise")):
            if isinstance(p.get(key), (int, float)):
                name = f"{fallback} {float(p[key]):.2f}"
                break
        return " ".join(x for x in (name, p.get("phase"), p.get("gate")) if x)
    if reason == "watch":
        return f"watch {p.get('gate', '')}".strip()
    if reason == "progress" and isinstance(p.get("progress"), (int, float)):
        return f"progress {float(p['progress']):.2f}"
    return str(reason) if reason else "review"


class StepWatermarkIndex:
    """Control wall clock -> newest client step control had already received at that moment (step function)."""

    def __init__(self) -> None:
        self.t: list[int] = []
        self.s: list[int] = []

    def add(self, it) -> None:
        best = it.step if not self.s else max(self.s[-1], it.step)
        if self.t and self.t[-1] >= it.timestamp_ns:  # one request's frames share a receive time
            self.s[-1] = best
        else:
            self.t.append(it.timestamp_ns)
            self.s.append(best)

    def at(self, timestamp_ns: int) -> int | None:
        i = bisect_right(self.t, int(timestamp_ns)) - 1
        return None if i < 0 else self.s[i]


def _actions(v) -> tuple[int | None, list]:
    wire: Mapping = v.chunk if isinstance(getattr(v, "chunk", None), Mapping) else {}
    body = wire.get("chunk")
    body = body if isinstance(body, Mapping) else {}
    start = body.get("start_step")
    return (None if start is None else int(start)), list(body.get("actions") or [])


def _raw(a) -> np.ndarray | None:
    if not isinstance(a, Mapping) or a.get("raw_action") is None:
        return None
    return np.asarray(a["raw_action"], dtype=np.float32).reshape(-1)


def _diff(old: list, new: list) -> dict | None:
    """Minimal patch turning ``old`` into ``new``; None when unchanged."""
    drop = next((i for i, r in enumerate(old) if r is new[0]), len(old)) if new else len(old)
    keep, n = 0, min(len(old) - drop, len(new))
    while keep < n and old[drop + keep] is new[keep]:
        keep += 1
    if not drop and keep == len(old) == len(new):
        return None
    return {"drop": drop, "keep": keep, "rows": new[keep:]}


class StepTimelineView:
    """Incremental accumulation + timeline builder. Thread-safe."""

    def __init__(self, stream, *, max_steps: int = 6000, max_items: int = 1500, max_images: int = 600) -> None:
        self.stream = stream
        self._lock = threading.RLock()
        self._cursors: dict = {}
        self._max_steps = int(max_steps)
        self._frames: deque = deque(maxlen=self._max_steps)
        self._buf: dict[str, deque] = {
            n: deque(maxlen=max_items) for n in ("diagnostics.trace", "policy.output", "trigger.surprise", *_SPARSE)
        }
        self._buf["trigger.signal"] = deque(maxlen=int(max_steps))
        self._img: dict[str, deque] = {}
        self._img_keep = int(max_images)
        self._carry_goal = None
        self._known = StepWatermarkIndex()
        self._index: dict[bytes, list] = {}
        self._action_keys: dict[int, list] = {}
        self._chunks_t = -1
        self._cache: dict = {}
        self._head = 0
        self.session = 0
        self.session_t0: int | None = None

    def _new(self, name: str) -> list:
        cur = self._cursors.get(name)
        if cur is None:
            if not self.stream.has(name):
                return []
            cur = self._cursors[name] = self.stream.channel(name).cursor("start", name="console")
        return cur.poll()

    def _reset(self, t0: int) -> None:
        before = [it for it in self._buf["control.goal"] if it.timestamp_ns < t0]
        self._carry_goal = before[-1] if before else self._carry_goal
        self._frames.clear()
        for name, buf in self._buf.items():
            if name != "control.lane":
                buf.clear()
        for buf in self._img.values():
            buf.clear()
        self._known = StepWatermarkIndex()
        self._index.clear()
        self._action_keys.clear()
        self.session += 1
        self.session_t0 = t0

    def _chunk(self, it, add: bool) -> None:
        if add:
            self._chunks_t = max(self._chunks_t, it.timestamp_ns)
            self._action_keys[it.seq] = [None if (r := _raw(a)) is None else r.tobytes() for a in _actions(it.value)[1]]
        for k, raw in enumerate(self._action_keys[it.seq] if add else self._action_keys.pop(it.seq, ())):
            if raw is None:
                continue
            where = (int(it.timestamp_ns), int(it.step), k)
            if add:
                self._index.setdefault(raw, []).append(where)
            else:
                self._index[raw].remove(where)
                if not self._index[raw]:
                    del self._index[raw]

    def update(self) -> None:
        with self._lock:
            self._take_frames()
            for name, buf in self._buf.items():
                for it in self._new(name):
                    if name == "policy.output":
                        if len(buf) == buf.maxlen:
                            self._chunk(buf[0], add=False)
                        self._chunk(it, add=True)
                    buf.append(it)
            self._take_images()
            if self._carry_goal is None and self.session_t0 is not None:
                before = [it for it in self._buf["control.goal"] if it.timestamp_ns < self.session_t0]
                if before:
                    self._carry_goal = before[-1]

    def _take_frames(self) -> None:
        for it in self._new("obs.frame"):
            if self._frames and it.value.request_step < self._head:
                self._reset(it.timestamp_ns)
            elif self.session_t0 is None:
                self.session_t0 = it.timestamp_ns
            self._head = it.step if not self._frames else max(self._head, it.step)
            self._frames.append(it)
            self._known.add(it)
        keep = self._max_steps
        if len(self._known.t) > 2 * keep:
            del self._known.t[:-keep], self._known.s[:-keep]

    def _take_images(self) -> None:
        try:
            cams = self.stream.match("obs.image.*")
        except Exception:
            cams = []
        for name in cams:
            buf = self._img.setdefault(name[len("obs.image.") :], deque(maxlen=self._img_keep))
            fresh = [it for it in self._new(name) if self.session_t0 is None or it.timestamp_ns >= self.session_t0]
            if fresh:
                items = sorted([*buf, *fresh], key=lambda x: (x.step, x.seq))[-self._img_keep :]
                buf.clear()
                buf.extend(items)

    def frame_at(self, cam: str, step: int | None = None):
        self.update()
        with self._lock:
            buf = list(self._img.get(cam) or ())
        if not buf:
            return None
        if step is None:
            return buf[-1]
        i = bisect_right([it.step for it in buf], int(step)) - 1
        return None if i < 0 else buf[i]

    def _match_executed(self, executed: np.ndarray | None, recv_t: int) -> dict | None:
        if executed is None:
            return None
        cands = [c for c in self._index.get(executed.astype(np.float32).tobytes(), ()) if c[0] <= recv_t]
        if not cands:
            return {"chunk_step": None, "index": None, "ambiguous": 0}
        _, step, k = max(cands)
        return {"chunk_step": step, "index": k, "ambiguous": len(cands)}

    def inspect(self, step: int) -> dict:
        step = int(step)
        with self._lock:
            return self._inspect(step)

    def _inspect(self, step: int) -> dict:
        self.update()
        revs = [it for it in self._frames if it.step == step]
        first = revs[0].value if revs else None
        return {
            "step": step,
            "frame": self._frame_info(step, revs[-1]) if revs else None,
            "revisions": len(revs),
            "request": self._request_info(step),
            "carried_by": None if first is None else {"req_id": first.request_id, "req_step": first.request_step},
            "chunks": self._chunks_at(step),
            "goal": self._goal_at(step),
        }

    def _frame_info(self, step: int, it) -> dict:
        v = it.value
        ex = v.executed
        return {
            "step": step,
            "ts": int(v.client_timestamp_ns),
            "recv_t": int(it.timestamp_ns),
            "req_id": v.request_id,
            "req_step": v.request_step,
            "revision": v.revision,
            "cams": list(v.cameras),
            "state_dim": int(v.state.size),
            "state_head": [round(float(x), 4) for x in v.state[:8]],
            "executed_head": None if ex is None else [round(float(x), 4) for x in ex[:12]],
            "executed_from": self._match_executed(ex, it.timestamp_ns),
        }

    def _request_info(self, step: int) -> dict | None:
        tr = [it for it in self._buf["diagnostics.trace"] if it.value.step == step]
        if not tr:
            return None
        r = tr[-1].value
        return {
            "trace": r.trace_id,
            "kind": r.kind,
            "step": r.step,
            "t0": r.t0_ns,
            "t1": r.t1_ns,
            "ms": round(r.duration_ms, 3),
            "status": r.status,
            "detail": r.detail,
            "meta": {str(k): _short(v, 80) for k, v in dict(r.meta or {}).items()},
            "spans": [
                {
                    "stage": s.stage,
                    "t0": s.t0_ns,
                    "t1": s.t1_ns,
                    "ms": round(s.duration_ms, 3),
                    "status": s.status,
                    "detail": _short(s.detail, 120),
                }
                for s in sorted(r.spans, key=lambda s: s.t0_ns)
            ],
        }

    def _chunks_at(self, step: int) -> list:
        out = []
        for it in self._buf["policy.output"]:
            start, acts = _actions(it.value)
            if start is None or not start <= step < start + len(acts):
                continue
            v = it.value
            r = _raw(acts[step - start])
            out.append(
                {
                    "chunk_step": int(it.step),
                    "start": start,
                    "n": len(acts),
                    "index": step - start,
                    "action_head": None if r is None else [round(float(x), 4) for x in r[:12]],
                    "progress": None if v.progress is None else round(float(v.progress), 4),
                    "goal_epoch": v.goal_epoch,
                    "goal_id": v.goal_id,
                    "latency_ms": round(float(v.latency_ms or 0.0), 2),
                }
            )
        return out

    def _goal_at(self, step: int) -> dict | None:
        goal = self._carry_goal
        for it in self._buf["control.goal"]:
            if it.step <= step:
                goal = it
        if goal is None:
            return None
        g = goal.value
        return {"epoch": g.epoch, "goal_id": g.goal_id, "text": g.text, "issuer": g.issuer, "step": goal.step}

    def _rows(self) -> dict:
        with self._lock:
            self.update()
            frames, buf, carry, kat = self._frames, self._buf, self._carry_goal, self._known.at
            frames_t = self._known.t[-1] if self._known.t else -1
            old, cache = self._cache, {}

            def row(name: str, it, make, final: bool):
                key = (name, it.seq)
                hit = old.get(key)
                if hit is None or not hit[1]:
                    made = make(it)
                    hit = (hit[0] if hit is not None and hit[0] == made else made, final)
                cache[key] = hit
                return hit[0]

            latest: dict[int, Any] = {}
            for it in frames:
                latest[it.step] = it
            ordered = [latest[s] for s in sorted(latest)]
            t_start = min(it.timestamp_ns for it in frames) if frames else self.session_t0

            def cur(name: str) -> list:
                return [] if t_start is None else [it for it in buf[name] if it.timestamp_ns >= t_start]

            def tick(it) -> list:
                v, m = it.value, self._match_executed(it.value.executed, it.timestamp_ns)
                return [
                    it.step,
                    int(v.client_timestamp_ns),
                    int(it.timestamp_ns),
                    int(v.request_step),
                    int(v.revision),
                    1 if v.cameras else 0,
                    None if m is None else [m["chunk_step"], m["index"]],
                ]

            def request(it) -> dict:
                r = it.value
                spans = getattr(r, "spans", ()) or ()
                meta = dict(r.meta or {})
                return {
                    "step": int(r.step),
                    "t0": int(r.t0_ns),
                    "t1": int(r.t1_ns),
                    "ms": round(float(r.duration_ms), 3),
                    "kind": str(r.kind),
                    "status": str(r.status),
                    "trace": str(r.trace_id),
                    "detail": _short(r.detail, 120),
                    "stages": {s.stage: round(float(s.duration_ms), 3) for s in spans},
                    "spans": [
                        [s.stage, round((s.t0_ns - r.t0_ns) / 1e6, 3), round(float(s.duration_ms), 3)]
                        for s in sorted(spans, key=lambda s: s.t0_ns)
                    ],
                    "epoch": meta.get("goal_epoch"),
                    "frames_new": meta.get("frames_new"),
                    "frames_revised": meta.get("frames_revised"),
                    "frame_conflicts": meta.get("frame_conflicts"),
                }

            def chunk(it) -> dict:
                v = it.value
                start, acts = _actions(v)
                return {
                    "step": int(it.step),
                    "t": int(it.timestamp_ns),
                    "start": int(it.step if start is None else start),
                    "n": len(acts),
                    "latency_ms": round(float(getattr(v, "latency_ms", 0.0) or 0.0), 2),
                    "progress": None if getattr(v, "progress", None) is None else round(float(v.progress), 4),
                    "epoch": int(getattr(v, "goal_epoch", 0) or 0),
                    "goal_id": getattr(v, "goal_id", None),
                }

            def event(it) -> dict:
                e = it.value
                return {
                    "id": str(getattr(e, "id", "")),
                    "kind": str(getattr(e, "kind", "")),
                    "step": int(getattr(e, "step", it.step)),
                    "known": kat(it.timestamp_ns),
                    "t": int(it.timestamp_ns),
                    "severity": int(getattr(e, "severity", 0) or 0),
                    "text": _short(getattr(e, "text", ""), 200),
                    "payload": _scalars(getattr(e, "payload", None)),
                    "label": _evt_label(str(getattr(e, "kind", "")), getattr(e, "payload", None)),
                }

            def surprise(it) -> dict:
                f = it.value
                return {
                    "step": int(it.step),
                    "known": kat(it.timestamp_ns),
                    "t": int(it.timestamp_ns),
                    "signal": str(f.get("signal") or ""),
                    "payload": _scalars(f),
                    "label": _evt_label("review", f),
                }

            def signal(it) -> dict:
                f = it.value
                return {
                    "step": int(it.step),
                    **{
                        k: round(float(f[k]), 5)
                        for k in ("vision_error", "state_error")
                        if isinstance(f.get(k), (int, float)) and not isinstance(f.get(k), bool)
                    },
                }

            def command(it) -> dict:
                c = it.value
                return {
                    "id": str(getattr(c, "id", "")),
                    "issuer": str(getattr(c, "issuer", "")),
                    "kind": str(getattr(c, "kind", "")),
                    "step": int(it.step),
                    "known": kat(it.timestamp_ns),
                    "t": int(it.timestamp_ns),
                    "based_on_step": getattr(c, "based_on_step", None),
                    "args": _scalars(getattr(c, "args", None)),
                }

            def report(it) -> dict:
                r = it.value
                return {
                    "cmd_id": str(getattr(r, "cmd_id", "")),
                    "status": str(getattr(r, "status", "")),
                    "detail": _short(getattr(r, "detail", ""), 160),
                    "step": int(it.step),
                    "known": kat(it.timestamp_ns),
                    "t": int(it.timestamp_ns),
                }

            def sparse(name: str, channel: str, make) -> list:
                return [row(name, it, make, frames_t > it.timestamp_ns) for it in cur(channel)]

            def signals() -> list:
                rows = (
                    row("signals", it, signal, True)
                    for it in cur("trigger.signal")
                    if isinstance(it.value, Mapping) and "reason" not in it.value
                )
                return [x for x in rows if len(x) > 1]

            goals = []
            if ordered and carry is not None and carry.timestamp_ns < t_start:
                goals.append(row("carry", carry, lambda it: _goal(it, carry=True, known=None), True))
            goals += sparse("goals", "control.goal", lambda it: _goal(it, carry=False, known=kat(it.timestamp_ns)))
            out = {
                "session": self.session,
                "now": time.time_ns(),
                "head_step": ordered[-1].step if ordered else None,
                "t_start": t_start,
                "ruler": [
                    row("ruler", it, tick, it.value.executed is None or self._chunks_t > it.timestamp_ns)
                    for it in ordered
                ],
                "requests": [
                    row("requests", it, request, frames_t > it.value.t1_ns) for it in cur("diagnostics.trace")
                ],
                "chunks": [row("chunks", it, chunk, True) for it in cur("policy.output")],
                "goals": goals,
                "events": sparse("events", "system.event", event),
                "surprises": [
                    row("surprises", it, surprise, frames_t > it.timestamp_ns)
                    for it in cur("trigger.surprise")
                    if isinstance(it.value, Mapping)
                ],
                "signals": signals(),
                "commands": sparse("commands", "control.command", command),
                "reports": sparse("reports", "control.report", report),
            }
            self._cache = cache
            return out

    def build(self) -> dict:
        out = self._rows()
        out["ruler"] = {name: [r[i] for r in out["ruler"]] for i, name in enumerate(RULER)}
        return out

    def delta(self, sent: dict) -> dict:
        now = self._rows()
        if sent.get("session") != now["session"]:
            sent.clear()
            sent.update({name: now[name] for name in ("session", *LISTS)})
            return {"stream": {**now, "ruler": {name: [r[i] for r in now["ruler"]] for i, name in enumerate(RULER)}}}
        out = {name: now[name] for name in ("session", "now", "head_step", "t_start")}
        for name in LISTS:
            patch = _diff(sent[name], now[name])
            if patch is not None:
                out[name] = patch
            sent[name] = now[name]
        return {"delta": out}


def _goal(it, *, carry: bool, known: int | None) -> dict:
    g = it.value
    return {
        "step": int(it.step),
        "known": known,
        "t": int(it.timestamp_ns),
        "epoch": int(getattr(g, "epoch", 0) or 0),
        "goal_id": getattr(g, "goal_id", None),
        "text": getattr(g, "text", None),
        "issuer": str(getattr(g, "issuer", "")),
        "carry": carry,
    }
