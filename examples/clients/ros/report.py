"""The ROS client's record (``record:`` JSONL) as numbers and pictures: what the model predicted, what was sent, what
the robot did (docs/agent/troubleshoot.md, "Diagnose with three curves"; the deploy guide's phases 7 to 9).

    python examples/clients/ros/report.py RECORD.jsonl [--config CONFIG.yaml] [--info HOST:PORT]
                                  [--field F [--dim D]] [--from STEP --to STEP] [--out DIR]

Numbers: steps, published, chunks, request latency (and, from the ``timing`` the client records with each chunk, where
it went: ``latency_split_ms``, see ``_latency_split``), per field the largest ``|action - state|`` (against ``limits``
from ``--config`` and the data's per-step q99.9 from ``--info``), the interval between published steps (median,
jitter) against ``1 / rate_hz``, and the actions skipped per chunk because they went stale in flight. Per field the
robot also measures (not a ``units`` one; a pose by its position):

* ``tracking_delay_ms``: from a published command to the measured state reaching it, the shift that best aligns
  them (``tracking_delay_s`` of the client config: a command is the target for the end of its step, so a robot
  with no delay measures 0);
* ``boundary_step``: the command's step along the motion where a new chunk took over, in steps of the motion just
  before (1: it went on as before; 1 - N: N steps back, the tracking delay uncompensated);
* ``missing_lead_steps``: how much later along the new chunk the running command lies than the action executed
  (0 with the right lead; the lead is short by that many steps when positive, long when negative).

A gripper (a field in ``--config``'s ``grasp``, or with ``units``) gets ``gripper``: the closes and opens sent (the
command crossing half way between open and closed), the opens grasped again within a second, and where the measured
gripper held while the command was closed, as closedness: 0 open, 1 closed (``grasp``'s ``opened`` / ``closed``,
else ``units``).

Pictures (``--out``), one per field and dim (``--field`` / ``--dim`` to pick): the measured state (blue), what was
sent (orange; grey where nothing was published: dry run or e-stop) and every chunk the model returned (red, from the
step it starts at), with the steps where a chunk arrived marked. Chunks are in the data's units and converted with
``--config``'s ``units``; state and sent actions are in the robot's.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages" / "apexio")]

BLUE, ORANGE, GREY, RED, INK = (255, 90, 0), (0, 140, 255), (170, 170, 170), (0, 0, 220), (40, 40, 40)


def load(path) -> tuple[list, list]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if "step" in r], [r for r in rows if "actions" in r]


def numbers(steps: list, chunks: list, cfg: dict | None = None, info: dict | None = None) -> dict:
    cfg, data = cfg or {}, (info or {}).get("data") or {}
    lat = [c["latency_ms"] for c in chunks[1:] if "latency_ms" in c]  # the first pays the server's warm-up
    out = {
        "steps": len(steps),
        "published": sum(bool(s.get("published")) for s in steps),
        "chunks": len(chunks),
        "latency_ms": _spread(lat),
        "skipped_per_chunk": _spread([max(0, c.get("received_step", c["chunk"]) - c["chunk"]) for c in chunks]),
        "fields": {},
    }
    if split := _latency_split(chunks[1:]):
        out["latency_split_ms"] = split
    pub = np.asarray([s["stamp"] for s in steps if s.get("published")], np.float64)
    if len(pub) > 2:
        dt = np.diff(pub) * 1e3
        out["published_interval_ms"] = {**_spread(dt.tolist()), "jitter": round(float(dt.std()), 2)}
        if cfg.get("rate_hz"):
            out["published_interval_ms"]["learned"] = round(1e3 / float(cfg["rate_hz"]), 2)
    rate = float(cfg.get("rate_hz") or 0.0) or (1e3 / out["published_interval_ms"]["median"] if len(pub) > 2 else 0.0)
    for name in sorted({k for s in steps for k in s.get("action", {})}):
        out["fields"][name] = _field_row(steps, name, cfg, data)
        if name not in (cfg.get("units") or {}):
            dims, pose = _dims(cfg, name, steps)
            floor = _floor(name, dims, data, pose)
            out["fields"][name].update(_tracking(steps, chunks, name, dims, rate, floor))
        ends = _gripper_ends(cfg, name)
        if ends is not None:
            out["fields"][name]["gripper"] = gripper_events(steps, name, ends, rate)
    return out


def _gripper_ends(cfg: dict, name: str) -> tuple | None:
    """A gripper's (opened, closed) in robot units: ``grasp``'s, else ``units``' (data 0 .. 1); None otherwise."""
    grasp = (cfg.get("grasp") or {}).get(name)
    if grasp:
        return float(grasp["opened"]), float(grasp["closed"])
    units = (cfg.get("units") or {}).get(name)
    return (float(units[0]), float(units[1])) if units else None


def gripper_events(steps: list, name: str, ends: tuple, rate: float) -> dict:
    """The closes and opens a gripper's published command made, the opens grasped again within a second, and the
    measured gripper's closedness while the command was closed (median, max). A dry run publishes nothing: its
    numbers are then those of the commands the client would have sent (``dry_run``)."""
    opened, closed = ends
    rows = [s for s in steps if s.get("published") and name in s.get("action", {})]
    dry_run = not rows
    if dry_run:
        rows = [s for s in steps if name in s.get("action", {})]
    cmd = np.array([(s["action"][name][0] - opened) / (closed - opened) for s in rows])
    meas = np.array([(s["state"][name][0] - opened) / (closed - opened) for s in rows if name in s.get("state", {})])
    shut = cmd > 0.5
    closes = [i for i in range(1, len(cmd)) if shut[i] and not shut[i - 1]]
    opens = [i for i in range(1, len(cmd)) if shut[i - 1] and not shut[i]]
    again = sum(1 for i in opens if any(i < j <= i + max(1, int(rate or 15)) for j in closes))
    held = meas[shut[: len(meas)]] if len(meas) == len(cmd) else np.zeros(0)
    return {
        "closes": len(closes),
        "opens": len(opens),
        "regrasped_within_1s": again,
        "ends": "closed" if len(shut) and shut[-1] else "open",
        "measured_while_closed": {"median": round(float(np.median(held)), 3), "max": round(float(held.max()), 3)}
        if len(held)
        else None,
        "dry_run": dry_run,
    }


PIPELINE = ("unpack", "preprocess", "policy", "pack")  # the server's top-level stages, in the order they run


def _latency_split(chunks: list) -> dict:
    """Where each request's ``latency_ms`` went, from the ``timing`` the client recorded with its chunks (the first
    chunk pays the server's warm-up and is left out):

    * ``fit``: the client resizing the frames to the model's size;
    * ``send``: from the frames handed to the socket to the reply decoded: network, the server and both codecs;
    * ``wait``: the rest of ``latency_ms``: the request thread starting, and the control loop noticing the reply
      (up to a step later);
    * with the server run under ``APEXIO_PERACTION_TIMING=1``: ``server`` (its total), ``network`` (``send`` minus that:
      the wire plus the client's encode and decode) and ``stages`` (unpack, preprocess, policy, pack and what is
      inside them, by path).

    ``largest`` names the one that took most of the median request, among ``fit``, ``wait``, ``network`` (or ``send``
    when the server's stages are not there) and the server's top-level stages."""
    rows = [c for c in chunks if c.get("timing") and "latency_ms" in c]
    if not rows:
        return {}
    t = [c["timing"] for c in rows]
    out: dict = {
        "requests": len(rows),
        "fit": _spread([x["fit_ms"] for x in t]),
        "send": _spread([x["send_ms"] for x in t]),
        "wait": _spread([c["latency_ms"] - x["fit_ms"] - x["send_ms"] for c, x in zip(rows, t)]),
    }
    parts = {k: out[k]["median"] for k in ("fit", "wait")}
    served = [(x, x["server"]) for x in t if x.get("server")]
    if served:
        out["server"] = _spread([s["server_ms"] for _, s in served])
        out["network"] = _spread([x["send_ms"] - s["server_ms"] for x, s in served])
        paths = sorted({p for _, s in served for p in s["stages_ms"]},
                       key=lambda p: (PIPELINE.index(p.split("/")[0]) if p.split("/")[0] in PIPELINE else 9, p))  # fmt: skip
        out["stages"] = {p: _spread([s["stages_ms"][p] for _, s in served if p in s["stages_ms"]]) for p in paths}
        parts["network"] = out["network"]["median"]
        parts |= {p: out["stages"][p]["median"] for p in paths if "/" not in p}
    else:
        parts["send"] = out["send"]["median"]
    out["largest"] = max(parts, key=lambda k: parts[k])
    return out


def _dims(cfg: dict, name: str, steps: list) -> tuple[slice, bool]:
    """A pose's position (its first three values), every value of any other field; and whether it is a pose."""
    kind = ((cfg.get("action") or {}).get(name) or {}).get("type")
    width = next((len(s["action"][name]) for s in steps if name in s.get("action", {})), 0)
    pose = kind in ("pose", "eef_pose") or (kind is None and width == 9)
    return (slice(0, 3) if pose else slice(0, width)), pose


def _runs(steps: list, name: str) -> list:
    """Runs of consecutive published steps with ``name`` in both action and state: ``[(actions, states)]``."""
    runs, cur = [], []
    for s in steps:
        ok = s.get("published") and name in s.get("state", {}) and name in s.get("action", {})
        ok = ok and np.shape(s["state"][name]) == np.shape(s["action"][name])
        if ok and cur and s["step"] == cur[-1]["step"] + 1:
            cur.append(s)
        elif ok:
            cur = [s]
            runs.append(cur)
        else:
            cur = []
    return [
        (np.array([s["action"][name] for s in r], np.float64), np.array([s["state"][name] for s in r], np.float64))
        for r in runs
    ]


def tracking_delay(
    steps: list, name: str, dims: slice, floor: float = 0.0, top: float = 12.0, least: int = 45
) -> float | None:
    """Steps from a published command (the target for the end of its step) to the measured state reaching it: the
    shift that best aligns them, every 0.05 step up to ``top``, over the steps whose command moved at least
    ``floor``. None with fewer than ``least`` of those (3 s at 15 Hz): a field that stood still, or moved only in
    a few jumps, has no delay to measure."""
    shifts = np.arange(0.0, top, 0.05)
    err, n = np.zeros(len(shifts)), np.zeros(len(shifts))
    moving = 0
    for a, s in _runs(steps, name):
        a, s = a[:, dims], s[:, dims]
        t = np.arange(len(s), dtype=np.float64)
        step = np.r_[0.0, np.linalg.norm(np.diff(a, axis=0), axis=1)]
        go = step >= max(floor, 1e-12)
        moving += int(go.sum())
        for i, d in enumerate(shifts):
            at = t + 1.0 + d
            keep = go & (at <= t[-1])
            if keep.any():
                ref = np.stack([np.interp(at[keep], t, s[:, j]) for j in range(s.shape[1])], 1)
                err[i] += float(np.linalg.norm(a[keep] - ref, axis=1).sum())
                n[i] += int(keep.sum())
    if moving < least or not n.any():
        return None
    mean = (err / np.maximum(n, 1))[n > 0]
    return float(shifts[int(np.argmin(mean))])


def _nearest(points: np.ndarray, p: np.ndarray) -> float:
    """The fractional index along the polyline ``points`` closest to ``p``."""
    best, at = np.inf, 0.0
    for j in range(len(points) - 1):
        d = points[j + 1] - points[j]
        w = float(np.clip((p - points[j]) @ d / (d @ d), 0.0, 1.0)) if d @ d > 0 else 0.0
        dist = float(np.linalg.norm(points[j] + w * d - p))
        if dist < best:
            best, at = dist, j + w
    return at


def boundaries(steps: list, chunks: list, name: str, dims: slice, floor: float = 0.0) -> tuple[list, list]:
    """At every chunk that took over while the field's command moved at least ``floor`` a step: the command's step
    along the motion in steps of the motion before (1: no change), and how far along the new chunk the running
    command lies beyond the executed action, in steps."""
    by_step = {s["step"]: s for s in steps if s.get("published") and name in s.get("action", {})}
    moves = [np.linalg.norm(np.subtract(by_step[k]["action"][name], by_step[k - 1]["action"][name])[dims])
             for k in by_step if k - 1 in by_step]  # fmt: skip
    typical = float(np.median(moves)) if moves else 0.0
    step_along, missing = [], []
    for c in chunks[1:]:
        s = c.get("received_step", c["chunk"])
        rows = [by_step.get(s - 2), by_step.get(s - 1), by_step.get(s)]
        if any(r is None for r in rows) or typical == 0:
            continue
        a0, a1, a2 = (np.asarray(r["action"][name], np.float64)[dims] for r in rows)
        v = a1 - a0
        speed = float(np.linalg.norm(v))
        if speed < max(0.5 * typical, floor):
            continue
        step_along.append(float((a2 - a1) @ v) / speed**2)
        plan = np.array([np.asarray(a[name], np.float64)[dims] for a in c["actions"] if name in a])
        if len(plan) > 1:
            executed = s - c["chunk"] + float((rows[2].get("lead") or {}).get(name, 0.0))
            missing.append(_nearest(plan, a1 + v) - executed)
    return step_along, missing


def _floor(name: str, dims: slice, data: dict, pose: bool) -> float:
    """What a step of motion is at least: a tenth of the data's per-step q99.9, else 1 mm for a pose's position."""
    q = (data.get("action_step_q999") or {}).get(name)
    if q:
        return 0.1 * float(np.linalg.norm(np.asarray(q, np.float64)[dims]))
    return 1e-3 if pose else 0.0


def _tracking(steps: list, chunks: list, name: str, dims: slice, rate: float, floor: float) -> dict:
    out = {}
    delay = tracking_delay(steps, name, dims, floor)
    if delay is not None and rate:
        out["tracking_delay_ms"] = round(delay / rate * 1e3, 1)
    step_along, missing = boundaries(steps, chunks, name, dims, floor)
    if step_along:
        out["boundary_step"] = _spread(step_along) | {"p10": round(float(np.quantile(step_along, 0.1)), 2)}
        out["missing_lead_steps"] = _spread(missing)
    return out


def _field_row(steps: list, name: str, cfg: dict, data: dict) -> dict:
    """The largest ``|action - state|`` of one field, its limit and the data's per-step q99.9."""
    d = [np.abs(np.subtract(s["action"][name], s["state"][name])).max() for s in steps
         if name in s.get("state", {}) and np.shape(s["action"][name]) == np.shape(s["state"][name])]  # fmt: skip
    row = {"max_action_minus_state": round(float(max(d)), 5) if d else None}
    if name in (cfg.get("limits") or {}):
        row["limit"] = cfg["limits"][name]
    if (data.get("action_step_q999") or {}).get(name):
        row["data_step_q999"] = round(float(max(data["action_step_q999"][name])), 5)
    return row


def _spread(values) -> dict:
    a = np.asarray(values, np.float64)
    if len(a) == 0:
        return {}
    return {
        "median": round(float(np.median(a)), 2),
        "p90": round(float(np.quantile(a, 0.9)), 2),
        "max": round(float(a.max()), 2),
    }


def to_robot(name: str, value: float, cfg: dict | None) -> float:
    a, b = ((cfg or {}).get("units") or {}).get(name, (0.0, 1.0))
    return a + value * (b - a) if name in ((cfg or {}).get("units") or {}) else value


def chart(series: list, marks: list, title: str, size=(1200, 460)) -> np.ndarray:
    """``series``: ``[(xs, ys, color, thickness)]``; ``marks``: x positions drawn as dashed verticals."""
    w, h = size
    left, right, top, bottom = 70, 20, 30, 40
    img = np.full((h, w, 3), 255, np.uint8)
    xs = np.concatenate([np.asarray(s[0], np.float64) for s in series if len(s[0])] or [np.zeros(1)])
    ys = np.concatenate([np.asarray(s[1], np.float64) for s in series if len(s[1])] or [np.zeros(1)])
    x0, x1 = xs.min(), max(xs.max(), xs.min() + 1)
    y0, y1 = ys.min(), ys.max()
    pad = 0.05 * (y1 - y0) or 0.5
    y0, y1 = y0 - pad, y1 + pad

    def at(x, y):
        return (
            int(left + (x - x0) / (x1 - x0) * (w - left - right)),
            int(top + (y1 - y) / (y1 - y0) * (h - top - bottom)),
        )

    cv2.rectangle(img, at(x0, y1), at(x1, y0), INK, 1)
    for m in marks:
        for yy in np.linspace(y0, y1, 40)[::2]:
            cv2.line(img, at(m, yy), at(m, yy + (y1 - y0) / 40), GREY, 1)
    for sx, sy, color, thick in series:
        pts = np.array([at(x, y) for x, y in zip(sx, sy)], np.int32)
        if len(pts) > 1:
            # cv2 stub
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, color, thick, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, title, (left, 20), font, 0.55, INK, 1, cv2.LINE_AA)
    for v in (y0 + pad, y1 - pad):
        cv2.putText(img, f"{v:.4g}", (4, at(x0, v)[1] + 4), font, 0.42, INK, 1, cv2.LINE_AA)
    for v in (x0, x1):
        cv2.putText(img, f"step {v:.0f}", (at(v, y0)[0] - 25, h - 15), font, 0.42, INK, 1, cv2.LINE_AA)
    for i, (label, color) in enumerate(
        (("measured", BLUE), ("sent", ORANGE), ("not published", GREY), ("chunks", RED))
    ):
        cv2.putText(img, label, (w - 130, top + 18 + 16 * i), font, 0.45, color, 1, cv2.LINE_AA)
    return img


def three_curves(steps, chunks, name: str, dim: int, cfg=None, first=None, last=None) -> np.ndarray:
    def keep(s):
        return (first is None or s >= first) and (last is None or s <= last)

    rows = [s for s in steps if keep(s["step"]) and name in s.get("action", {})]
    series = _state_and_sent(rows, name, dim)
    marks = []
    for c in chunks:
        xs = [c["chunk"] + k for k in range(len(c["actions"])) if keep(c["chunk"] + k) and name in c["actions"][k]]
        if xs:
            ys = [to_robot(name, c["actions"][x - c["chunk"]][name][dim], cfg) for x in xs]
            series.append((xs, ys, RED, 1))
            if keep(c.get("received_step", c["chunk"])):
                marks.append(c.get("received_step", c["chunk"]))
    return chart(series, marks, f"{name}[{dim}]: measured, sent and every chunk; dashed: a chunk arrived")


def _state_and_sent(rows: list, name: str, dim: int) -> list:
    """The measured state, the published and the unpublished actions of ``name[dim]``, as chart series."""
    series = []
    measured = [(s["step"], s["state"][name][dim]) for s in rows if name in s.get("state", {})]
    if measured:
        series.append(([m[0] for m in measured], [m[1] for m in measured], BLUE, 2))
    for published, color in ((True, ORANGE), (False, GREY)):
        sent = [(s["step"], s["action"][name][dim]) for s in rows if bool(s.get("published")) == published]
        if sent:
            series.append(([p[0] for p in sent], [p[1] for p in sent], color, 2))
    return series


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n", maxsplit=1)[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("record")
    p.add_argument("--config", help="the client config: rate_hz, limits, units")
    p.add_argument("--info", help="apexio-peraction serve core's host:port, for the data's per-step motion")
    p.add_argument("--field", action="append", help="action fields to draw (default: all)")
    p.add_argument("--dim", type=int, action="append", help="dims to draw (default: all of each field)")
    p.add_argument("--from", dest="first", type=int)
    p.add_argument("--to", dest="last", type=int)
    p.add_argument("--out", help="a directory for report.json and the pictures")
    args = p.parse_args(argv)
    steps, chunks = load(args.record)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if args.config else None
    info = None
    if args.info:
        from apexio.wire.policy import fetch_info

        info = fetch_info(args.info)
    report = numbers(steps, chunks, cfg, info)
    print(json.dumps(report, indent=1))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=1))
        fields = args.field or sorted({k for s in steps for k in s.get("action", {})})
        for name in fields:
            width = max((len(s["action"][name]) for s in steps if name in s.get("action", {})), default=0)
            for dim in args.dim or range(width):
                if dim < width:
                    path = out / f"{name}_{dim}.png"
                    cv2.imwrite(str(path), three_curves(steps, chunks, name, dim, cfg, args.first, args.last))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
