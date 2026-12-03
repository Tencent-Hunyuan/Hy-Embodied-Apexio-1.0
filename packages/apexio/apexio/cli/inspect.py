"""``apexio inspect``: view the contents of the stream and diagnose "every stage".

Data source, one of the two:
  --url ws://host:port    connect to a running stream (mirrored via RemoteStream + RPC)
  --session DIR           open a recorded session offline

Subcommands:
  channels                     item count / span of each channel
  tail CH [-f]                 view the latest items of a channel (can follow)
  at CH STEP                   view the value of a channel at a given step
  lag                          how far behind each reader is (needs --url)
  timeline [--steps N]         time+step composite line + per-stage latency + latest trace waterfall + anomalies
  watch [--interval S]         refresh the timeline live (diagnose "where is it stuck right now")
  trace [--id ID] [--last N]   list the latest traces (or all stages of one trace)
  why --step S                 the full picture of one step: waterfall + channel values + log lines of that trace
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from apexio.stream.bus import Stream
from apexio.stream.diagnostics import (
    build_timeline,
    find_trace,
    read_jsonl,
    read_traces,
    render_ansi,
    render_json,
    render_text,
    timeline_from_stream,
)
from apexio.stream.replay import load_session
from apexio.stream.store import SessionReader


def summarize(value: Any, width: int = 110) -> str:
    """Squeeze one channel value into one line; arrays / bytes show only shape and size."""

    def short(v: Any, depth: int = 0) -> str:
        if isinstance(v, np.ndarray):
            return f"ndarray{list(v.shape)}:{v.dtype}"
        if isinstance(v, (bytes, bytearray)):
            return f"<{len(v)}B>"
        if isinstance(v, float):
            return f"{v:.4g}"
        if hasattr(v, "__dataclass_fields__"):
            import dataclasses

            inner = ", ".join(f"{f.name}={short(getattr(v, f.name), depth + 1)}" for f in dataclasses.fields(v))
            return f"{type(v).__name__}({inner})"
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k}: {short(x, depth + 1)}" for k, x in list(v.items())[:8]) + "}"
        if isinstance(v, (list, tuple)):
            body = ", ".join(short(x, depth + 1) for x in v[:6])
            return f"[{body}{', …' if len(v) > 6 else ''}]"
        return repr(v)

    s = short(value)
    return s if len(s) <= width else s[: width - 1] + "…"


def _open(args: argparse.Namespace):
    if args.session:
        n = len(SessionReader(args.session).sessions())
        if n > 1:
            print(
                f"(the recording holds {n} client sessions, showing {args.session_index}; pick one with "
                "--session-index)",
                file=sys.stderr,
            )
        return load_session(args.session, session=args.session_index), None
    if args.url:
        from apexio.stream.transport import RemoteStream

        rs = RemoteStream(args.url, subscribe=args.subscribe.split(","))
        time.sleep(args.settle_s)  # wait for the history to be fed back into the mirror
        return rs, rs
    raise SystemExit("need --url or --session")


def cmd_channels(stream: Stream, _remote, _args) -> None:
    rows = stream.stats()
    print(f"{'channel':<26}{'n':>7}{'total':>9}{'steps':>20}{'span_s':>9}")
    for r in rows:
        steps = f"{r['oldest_step']}..{r['newest_step']}" if r["n"] else "-"
        print(f"{r['name']:<26}{r['n']:>7}{r['total']:>9}{steps:>20}{r['span_s']:>9.1f}")


def cmd_tail(stream: Stream, _remote, args) -> None:
    ch = stream.channel(args.channel)
    items = ch.slice_steps(-(1 << 62), 1 << 62)[-args.n :]
    for it in items:
        print(f"seq={it.seq:<6} step={it.step:<8} t={it.timestamp_ns / 1e9:.3f}  {summarize(it.value)}")
    if args.follow:
        cur = ch.cursor("now", name="inspect")
        try:
            while True:
                for it in cur.wait(0.5):
                    print(f"seq={it.seq:<6} step={it.step:<8} t={it.timestamp_ns / 1e9:.3f}  {summarize(it.value)}")
        except KeyboardInterrupt:
            pass


def cmd_at(stream: Stream, _remote, args) -> None:
    it = stream.channel(args.channel).at(args.step)
    if it is None:
        print("(none)")
        return
    print(f"seq={it.seq} step={it.step} timestamp_ns={it.timestamp_ns}")
    print(summarize(it.value, width=2000))


def cmd_lag(_stream: Stream, remote, _args) -> None:
    if remote is None:
        print("lag needs --url (reader cursors live in the hub process)")
        return
    stats = remote.remote_stats()
    print(f"{'channel':<26}{'reader':<28}{'lag':>7}{'gap':>6}")
    for ch, infos in stats["cursors"].items():
        for i in infos:
            print(f"{ch:<26}{i['name']:<28}{i['lag']:>7}{str(i['gap']):>6}")


def _color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def cmd_timeline(stream: Stream, remote, args) -> None:
    tl = timeline_from_stream(stream, last=args.steps, slow_ms=args.slow_ms, now_ns=time.time_ns() if remote else None)
    if args.json:
        print(json.dumps(render_json(tl), ensure_ascii=False, default=str))
        return
    text = (
        render_text(tl, width=args.width)
        if args.no_color or not _color()
        else render_ansi(tl, width=args.width, lanes_steps=args.lanes)
    )
    print(text)
    if args.out:
        Path(args.out).write_text(render_text(tl, width=args.width), encoding="utf-8")
        print(f"-> {args.out}")


def cmd_watch(stream: Stream, remote, args) -> None:
    """Refresh the timeline live. Ctrl-C exits. The first entry point for diagnosing "where is it stuck right now"."""
    if not _color():
        print("watch needs a color tty; outside a tty, --no-color prints one snapshot.")
    try:
        while True:
            tl = timeline_from_stream(
                stream, last=args.steps, slow_ms=args.slow_ms, now_ns=time.time_ns() if remote else None
            )
            screen = (
                render_text(tl, width=args.width)
                if args.no_color
                else render_ansi(tl, width=args.width, lanes_steps=args.lanes)
            )
            if not args.no_color:
                sys.stdout.write("\x1b[2J\x1b[H" + screen + "\x1b[J")  # clear the screen + home the cursor
            else:
                sys.stdout.write(screen + "\n")
            sys.stdout.flush()
            time.sleep(max(0.05, args.interval))
    except KeyboardInterrupt:
        pass


def cmd_trace(stream: Stream, _remote, args) -> None:
    recs = read_traces(stream, last=2000)
    if args.id:
        recs = [r for r in recs if args.id in r.trace_id]
        if not recs:
            print(f"(no trace matches {args.id!r})")
            return
        for r in recs:
            print(f"trace {r.trace_id}  kind={r.kind} step={r.step} {r.duration_ms:.2f}ms status={r.status}")
            if r.detail:
                print(f"  detail: {r.detail}")
            if r.meta:
                print(f"  meta: {json.dumps(dict(r.meta), ensure_ascii=False, default=str)}")
            for sp in sorted(r.spans, key=lambda s: s.t0_ns):
                rel = (sp.t0_ns - r.t0_ns) / 1e6
                print(
                    f"    {sp.stage:<18} +{rel:7.2f}ms  {sp.duration_ms:8.2f}ms  {sp.status:<6}"
                    f"{(' ' + sp.detail) if sp.detail else ''}"
                )
        return
    recs = recs[-args.last :]
    print(f"{'trace_id':<26}{'kind':<10}{'step':>8}{'ms':>9}{'spans':>7}  status")
    for r in recs:
        print(f"{r.trace_id:<26}{r.kind:<10}{r.step:>8}{r.duration_ms:>9.2f}{len(r.spans):>7}  {r.status}")


def cmd_why(stream: Stream, _remote, args) -> None:
    """The full picture of one step: the main entry point for locating a bug."""
    recs = read_traces(stream)
    if not recs:
        print("the trace channel is empty: is control's tracer on? (see docs/reference/diagnostics.md)")
        return
    r, exact = find_trace(recs, args.step)
    assert r is not None  # recs is not empty
    if not exact:
        print(f"(no exact match for step={args.step}, the nearest is step={r.step})")
    print(f"trace {r.trace_id}  kind={r.kind} step={r.step}  {r.duration_ms:.2f}ms  status={r.status}")
    if r.detail:
        print(f"  detail: {r.detail}")
    if r.meta:
        print(f"  meta: {json.dumps(dict(r.meta), ensure_ascii=False, default=str)}")
    print()
    print(render_text(build_timeline([r], slow_ms=args.slow_ms), width=args.width))

    print("\n--- every channel at this step (the latest item at or before it) ---")
    for name in stream.channels():
        if name == "diagnostics.trace":
            continue
        it = stream.channel(name).at(args.step)
        if it is not None:
            print(f"  {name:<24} step={it.step:<7} {summarize(it.value)}")

    if args.log:
        rows = read_jsonl(args.log, trace_id=r.trace_id)
        if not rows:
            rows = read_jsonl(args.log, step=r.step, limit=100)
        print(f"\n--- log {args.log}  (trace={r.trace_id}) ---")
        for rec in rows:
            print("  " + json.dumps(rec, ensure_ascii=False, default=str))
        if not rows:
            print("  (no matching log lines)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="apexio inspect", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--url", help="ws://host:port of a running stream")
    p.add_argument("--session", help="a recorded session directory")
    p.add_argument(
        "--session-index",
        type=int,
        default=-1,
        help="which client session of a recording that holds several (default: the last)",
    )
    p.add_argument("--subscribe", default="*", help="with --url: the channel patterns to subscribe to, comma-separated")
    p.add_argument("--settle-s", type=float, default=0.5, help="with --url: seconds to wait for the history to arrive")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("channels").set_defaults(fn=cmd_channels)
    t = sub.add_parser("tail")
    t.add_argument("channel")
    t.add_argument("-n", type=int, default=20)
    t.add_argument("-f", "--follow", action="store_true")
    t.set_defaults(fn=cmd_tail)
    a = sub.add_parser("at")
    a.add_argument("channel")
    a.add_argument("step", type=int)
    a.set_defaults(fn=cmd_at)
    sub.add_parser("lag").set_defaults(fn=cmd_lag)

    def add_timeline_args(sp):
        sp.add_argument("--steps", type=int, default=120, help="the latest N steps")
        sp.add_argument("--lanes", type=int, default=60, help="swimlane width (columns)")
        sp.add_argument("--width", type=int, default=0, help="render width (0 = the terminal width)")
        sp.add_argument("--slow-ms", type=float, default=None, help="slow-stage threshold (ms)")
        return sp

    t = add_timeline_args(sub.add_parser("timeline", help="time / step composite line, stage latency, anomalies"))
    t.add_argument("--json", action="store_true", help="structured JSON (what the console reads)")
    t.add_argument("--no-color", action="store_true")
    t.add_argument("--out", default="", help="also write a plain-text snapshot to this file")
    t.set_defaults(fn=cmd_timeline, width=0)

    w = add_timeline_args(sub.add_parser("watch", help="the timeline, refreshed live"))
    w.add_argument("--interval", type=float, default=0.25)
    w.add_argument("--no-color", action="store_true")
    w.set_defaults(fn=cmd_watch, width=0)

    tr = sub.add_parser("trace", help="list traces (or the stages of one)")
    tr.add_argument("--id", default="", help="a trace_id substring")
    tr.add_argument("--last", type=int, default=20)
    tr.set_defaults(fn=cmd_trace)

    y = sub.add_parser("why", help="everything about one step: waterfall, channels, log")
    y.add_argument("--step", type=int, required=True)
    y.add_argument("--width", type=int, default=0)
    y.add_argument("--slow-ms", type=float, default=None)
    y.add_argument("--log", default=os.environ.get("APEXIO_LOG_DIR", ""), help="JSONL log directory (or one file)")
    y.set_defaults(fn=cmd_why)
    return p


def main(argv: list | None = None) -> int:
    args = build_parser().parse_args(argv)
    stream, remote = _open(args)
    try:
        args.fn(stream, remote, args)
    finally:
        if remote is not None:
            remote.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
