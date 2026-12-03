"""The diagnostics layer (tracer / log): spans are right, exceptions are not swallowed, it works across threads,
serializes and reads back.

Diagnostics wiring: exceptions, log files and reports on the deployment path can be found (not unit tests of the
diagnostics library itself).

GILWatchdog: the GIL jitter watchdog in the control process.

diagnostics.health: counter growth / process restart / silent process, and the trigger's "input but no output"
(starved signals).

Timeline folding and anomaly detection: an anomaly must point at a specific step and stage.

The diagnostics subcommands of ``apexio inspect``: timeline / trace / why read from a recorded session."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time

import pytest

from apexio.cli.inspect import main as inspect_main
from apexio.control.pipeline import ControlPipeline
from apexio.control.server import GILWatchdog
from apexio.stream import HealthRecord, Item, Stream, serialization
from apexio.stream.diagnostics import (
    HealthReporter,
    Tracer,
    build_timeline,
    build_tracer,
    configure_from_env,
    read_jsonl,
    read_traces,
    render_ansi,
    render_json,
    render_text,
    setup_logging,
    timeline_from_stream,
)
from apexio.stream.record import StreamRecorder
from apexio.stream.types import ObsState, Span, TraceRecord


def test_spans_and_stats():
    tr = Tracer()
    with tr.trace("infer", step=7) as h:
        with tr.span("fe.recv"):
            pass
        with tr.span("policy.infer", n=3):
            pass
        assert tr.current.trace_id == h.trace_id
    assert tr.stats.traces == 1 and tr.stats.spans == 2
    rec = h.end()
    assert rec.step == 7 and tuple(s.stage for s in rec.spans) == ("fe.recv", "policy.infer")
    assert rec.span("policy.infer").meta["n"] == 3
    # with no active trace a span is a no-op: no error, no orphan span
    with tr.span("orphan"):
        pass
    assert tr.stats.spans == 2


def test_exception_is_recorded_and_reraised():
    tr = Tracer()
    with pytest.raises(ValueError):
        with tr.trace("infer", step=1) as h:
            with tr.span("boom"):
                raise ValueError("x")
    rec = h.end()
    assert rec.status == "error" and "ValueError" in rec.detail
    assert rec.span("boom").status == "error"
    assert tr.stats.errors == 1


def test_nested_trace_reuses_outer():
    tr = Tracer()
    seen = []
    with tr.trace("infer", step=1) as outer:
        with tr.trace("skill.stage", step=1) as inner:
            seen.append(inner is outer)
        with tr.span("inner"):  # still under the outer trace
            pass
    assert seen == [True]
    assert tr.stats.traces == 1
    assert tuple(s.stage for s in outer.end().spans) == ("inner",)


def test_handle_crosses_threads():
    tr = Tracer()
    h = tr.begin("infer", step=42)
    box = {}

    def worker():
        with h.span("worker.step"):
            pass
        t0 = time.time_ns()
        box["ms"] = h.mark("worker.mark", t0_ns=t0, t1_ns=t0 + 1_000_000).duration_ms

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    rec = h.end()
    assert [s.stage for s in rec.spans] == ["worker.step", "worker.mark"]
    assert box["ms"] == pytest.approx(1.0, abs=1e-6)


def test_trace_rec_roundtrips_through_codec():
    rec = TraceRecord(
        trace_id="t-1",
        kind="infer",
        step=3,
        t0_ns=100,
        t1_ns=250,
        spans=(Span("fe.recv", 3, 100, 150, meta={"n": 2}),),
        status="ok",
        detail="",
        meta={"goal": "g"},
    )
    back = serialization.unpackb(serialization.packb(rec))
    assert isinstance(back, TraceRecord)
    assert isinstance(back.spans, tuple) and isinstance(back.spans[0], Span)
    assert back.spans[0].stage == "fe.recv" and back.spans[0].meta == {"n": 2}
    assert back.duration_ms == pytest.approx(0.00015)


def test_tracer_emits_into_stream_and_from_stream_reads_it():
    s = Stream(realtime_window_s=None)
    tr = build_tracer(s)
    for step in range(5):
        with tr.trace("infer", step=step):
            with tr.span("a"):
                pass
    items = s.channel("diagnostics.trace").slice_steps(-(1 << 62), 1 << 62)
    assert len(items) == 5
    tl = timeline_from_stream(s, slow_ms=1.0)
    assert tl.num_traces == 5 and tl.stages == ("a", "unattributed")
    assert tl.step_range == (0, 4)


def test_disabled_tracer_is_cheap_and_silent():
    s = Stream(realtime_window_s=None)
    tr = build_tracer(s, enabled=False)
    with tr.trace("infer", step=1):
        with tr.span("a"):
            pass
    assert len(s.channel("diagnostics.trace")) == 0 and tr.stats.traces == 0


def test_log_carries_trace_context_and_reads_back(tmp_path):
    path = tmp_path / "apexio.jsonl"
    setup_logging("INFO", json_path=path)
    log = logging.getLogger("apexio.demo")
    tr = Tracer(emit=None)
    with tr.trace("infer", step=9):
        with tr.span("policy.infer"):
            log.info("hello", extra={"k": 1})
    rows = read_jsonl(path)
    assert any(
        r["msg"] == "hello" and r["trace"] and r["step"] == 9 and r["stage"] == "policy.infer" and r["k"] == 1
        for r in rows
    )
    only = read_jsonl(path, stage="policy.infer")
    assert only and all(r["stage"] == "policy.infer" for r in only)
    assert read_jsonl(path, step=9) and read_jsonl(path, step=12345) == []
    assert read_jsonl(path, stage="nope") == []
    logging.getLogger().handlers.clear()


def test_render_json_shape():
    s = Stream(realtime_window_s=None)
    tr = build_tracer(s)
    for step in range(3):
        with tr.trace("infer", step=step):
            with tr.span("slow"):
                time.sleep(0.002)
    payload = render_json(timeline_from_stream(s, slow_ms=0.001))
    assert set(payload) >= {"n", "stages", "points", "traces", "anomalies", "per_stage", "span_stats"}
    assert payload["n"] == 3
    assert json.dumps(payload)  # JSON-serializable (for the frontend)


@pytest.fixture
def jsonl(tmp_path):
    path = tmp_path / "apexio.control.jsonl"
    setup_logging("INFO", json_path=path, stdout=False)
    yield path
    logging.getLogger().handlers.clear()


def _predict(handler, step):
    return handler(
        "predict",
        {"request_id": f"r{step}", "history": [{"step": step, "state": [0.0], "timestamp_ns": 10**18 + step}]},
    )


def test_predict_error_is_logged_with_trace_step_stage_and_stack(jsonl):
    s = Stream(realtime_window_s=None)
    svc = ControlPipeline(s, tracer=build_tracer(s), image_tap=False)

    def broken(op, payload):
        raise RuntimeError("executed_action dim mismatch")

    with pytest.raises(RuntimeError):
        _predict(svc.wrap_transport_handler(broken), 7)
    rec = read_traces(s)[-1]
    assert rec.status == "error" and rec.span("policy.infer").status == "error"
    assert rec.span("lock.wait") is not None
    rows = [r for r in read_jsonl(jsonl, trace_id=rec.trace_id) if r["level"] == "ERROR"]
    assert len(rows) == 1
    assert rows[0]["step"] == 7 and rows[0]["stage"] == "policy.infer"
    assert "executed_action dim mismatch" in rows[0]["exc"]


def test_read_jsonl_merges_every_process_file_and_rotated_backups(tmp_path):
    rows = [
        ("apexio.control.jsonl.1", 1.0, "old"),
        ("apexio.cognition_sys2.jsonl", 3.0, "cognition_sys2"),
        ("apexio.control.jsonl", 2.0, "control"),
    ]
    for name, ts, msg in rows:
        (tmp_path / name).write_text(json.dumps({"ts": ts, "level": "INFO", "msg": msg, "trace": "t-1"}) + "\n")
    (tmp_path / "apexio.cognition_sys2.jsonl").open("a").write('{"ts": 4, "msg": "other", "trace": "t-2"}\n{"broken\n')
    assert [r["msg"] for r in read_jsonl(tmp_path, trace_id="t-1")] == ["old", "control", "cognition_sys2"]


def test_configure_from_env_puts_thread_exceptions_into_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv("APEXIO_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("APEXIO_LOG_STDOUT", "0")
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)
    configure_from_env(app="apexio.trigger")

    def boom():
        raise ValueError("thread died")

    t = threading.Thread(target=boom, name="worker-x")
    t.start()
    t.join()
    rows = read_jsonl(tmp_path, level="CRITICAL")
    assert rows and "worker-x" in rows[0]["msg"] and "thread died" in rows[0]["exc"]
    assert (tmp_path / "apexio.trigger.jsonl").exists()
    logging.getLogger().handlers.clear()


def test_recording_with_client_reset_reads_back_per_session(tmp_path):
    from apexio.stream.replay import load_session
    from apexio.stream.store import SessionReader

    s = Stream(realtime_window_s=None)
    svc = ControlPipeline(s, image_tap=False)
    h = svc.wrap_transport_handler(
        lambda op, p: (
            {"request_id": p.get("request_id"), "chunk": {"actions": [], "start_step": 0}, "diagnostics": {}}
            if op == "predict"
            else {"ok": True}
        )
    )
    rec = StreamRecorder(s, tmp_path / "sess")
    h("set_goal", {"goal_id": "g1", "goal": {"language": "wipe"}})
    for step in list(range(100, 150)) + list(range(0, 20)):  # the client restarts midway
        _predict(h, step)
        rec.drain()
    rec.stop()
    path = tmp_path / "sess"
    assert len(SessionReader(path).sessions()) == 2
    last, first = load_session(path), load_session(path, session=0)
    assert len(last.channel("obs.state")) == 20 and last.channel("obs.state").oldest_step() == 0
    assert len(first.channel("obs.state")) == 50 and first.channel("obs.state").newest_step() == 149
    assert last.latest("control.goal").value.goal_id == "g1"  # sparse channel: a goal still in effect is kept
    assert [it.step for it in last.channel("obs.state").slice_steps(-1, 10**9)] == list(range(20))


def test_watchdog_quiet_when_clean_and_reports_telemetry():
    s = Stream()
    wd = GILWatchdog(s, report_s=0.3, warn_ms=50).start()
    time.sleep(1.0)
    wd.stop()
    assert wd.warnings == 0 and len(s.channel("diagnostics.telemetry")) >= 2
    assert "gil_lag_p99_ms" in s.latest("diagnostics.telemetry").value.values


def test_watchdog_uses_head_step_not_own_counter():
    """The watchdog's step must come from head_step; otherwise it and control's telemetry step each other back and the
    channel is cleared."""
    s = Stream()
    wd = GILWatchdog(s, report_s=0.2, warn_ms=50).start()
    time.sleep(0.5)
    assert all(it.step == 0 for it in s.channel("diagnostics.telemetry").slice_steps(0, 10**9))
    s.put("obs.state", 500, ObsState(state=[0.0]))
    time.sleep(0.5)
    wd.stop()
    steps = [it.step for it in s.channel("diagnostics.telemetry").slice_steps(0, 10**9)]
    assert steps[-1] == 500 and steps == sorted(steps)
    assert len(steps) >= 3  # the channel was not cleared


def test_watchdog_warns_under_gil_contention():
    s = Stream()
    wd = GILWatchdog(s, report_s=0.3, warn_ms=5).start()
    stop = threading.Event()

    def busy():
        x = 0
        while not stop.is_set():
            for i in range(10000):
                x += i * i

    ths = [threading.Thread(target=busy, daemon=True) for _ in range(3)]
    for t in ths:
        t.start()
    time.sleep(1.5)
    stop.set()
    wd.stop()
    assert wd.warnings >= 1


S = 1_000_000_000


def _h(i, role="trigger", started=1, t=None, **counters):
    return Item(i, 100 + i, (t if t is not None else i) * S, HealthRecord(role, started, counters))


def _kinds(tl):
    return {(a.kind, a.stage) for a in tl.anomalies}


def test_counter_growth_restart_and_silence():
    rows = [_h(0, gaps=2), _h(1, gaps=2), _h(2, gaps=5)]
    assert _kinds(build_timeline([], health=rows)) == {("counter", "trigger.gaps")}
    assert _kinds(build_timeline([], health=rows[:2])) == set()  # no growth = normal (even when not 0)
    restarted = rows + [_h(3, started=2, gaps=0), _h(4, started=2, gaps=0)]
    assert _kinds(build_timeline([], health=restarted)) == {
        ("role_restarted", "trigger")
    }  # a counter back at zero is not negative growth
    tl = build_timeline([], health=rows[:2], now_ns=10 * S)
    assert _kinds(tl) == {("role_silent", "trigger")}
    assert _kinds(build_timeline([], health=rows[:2], now_ns=2 * S)) == set()


def test_reporter_publishes_and_survives_disconnect():
    s = Stream(realtime_window_s=None)
    rec = HealthReporter(s, "control").add(lambda: {"a": 1}).add(lambda: {"b": 2}).publish()
    assert s.latest("diagnostics.health").value == rec and rec.counters == {"a": 1, "b": 2}

    class Down:
        def head_step(self):
            return 0

        def put(self, *a, **k):
            raise ConnectionError("hub down")

    assert HealthReporter(Down(), "cognition_sys2").publish() is None


def test_older_instance_leaves_when_a_newer_one_joins_the_hub():
    from apexio.stream.diagnostics import PROCESS_STARTED_NS

    s = Stream(realtime_window_s=None)
    left = []
    me = HealthReporter(s, "cognition_sys2", on_superseded=left.append)
    me.publish()  # own record: ignored
    s.put("diagnostics.health", 1, HealthRecord("trigger", PROCESS_STARTED_NS + 5, {}))  # other role: ignored
    s.put(
        "diagnostics.health", 2, HealthRecord("cognition_sys2", PROCESS_STARTED_NS - 5, {})
    )  # older cognition_sys2: warn only
    me.check_peers()
    assert left == []
    s.put("diagnostics.health", 3, HealthRecord("cognition_sys2", PROCESS_STARTED_NS + 5, {}))
    s.put("diagnostics.health", 4, HealthRecord("cognition_sys2", PROCESS_STARTED_NS + 5, {}))
    me.check_peers()
    assert [r.started_ns for r in left] == [PROCESS_STARTED_NS + 5]  # once per newcomer


def test_health_channel_is_remotely_writable():
    from apexio.stream.transport import RemoteStream, StreamServer

    s = Stream(realtime_window_s=None)
    hub = StreamServer(s, "127.0.0.1", 0).start()
    try:
        r = RemoteStream(f"ws://127.0.0.1:{hub.port}", subscribe=["diagnostics.health"])
        try:
            HealthReporter(r, "cognition_sys2").add(lambda: {"llm_errors": 1}).publish()
            end = time.time() + 3
            while s.latest("diagnostics.health") is None and time.time() < end:
                time.sleep(0.02)
            assert s.latest("diagnostics.health").value.counters == {"llm_errors": 1}
        finally:
            r.close()
    finally:
        hub.stop()


def test_publish_run_writes_meta_and_structured_log(tmp_path):

    from apexio.stream.diagnostics import PROCESS_STARTED_NS, publish_run

    setup_logging("INFO", json_path=tmp_path / "x.jsonl", stdout=False)
    try:
        s = Stream(realtime_window_s=None)
        publish_run(s, "trigger", config={"detectors": {"stall": {"window": 20}}})
        meta = s.latest("meta.run.trigger").value
        assert meta["started_ns"] == PROCESS_STARTED_NS and set(meta["git"]) == {"apexio"}
        row = [r for r in read_jsonl(tmp_path) if r["msg"] == "run trigger"][0]
        assert row["run"]["config"]["detectors"]["stall"]["window"] == 20  # nested structures kept in the JSONL
    finally:
        logging.getLogger().handlers.clear()


NS = 1_000_000  # 1 ms


def _rec(step, spans, t0=None, status="ok", detail="", kind="infer"):
    t0 = 0 if t0 is None else t0
    built = tuple(Span(item[0], step, item[1], item[2], **(item[3] if len(item) > 3 else {})) for item in spans)
    end = max((s.t1_ns for s in built), default=t0)
    return TraceRecord(
        trace_id=f"t-{step}", kind=kind, step=step, t0_ns=t0, t1_ns=end, spans=built, status=status, detail=detail
    )


def test_per_stage_stats_and_share():
    recs = [
        _rec(0, [("wire.parse", 0, 1 * NS, {}), ("policy.infer", 1 * NS, 5 * NS, {})]),
        _rec(1, [("wire.parse", 0, 1 * NS, {}), ("policy.infer", 1 * NS, 9 * NS, {})]),
        _rec(2, [("wire.parse", 0, 1 * NS, {}), ("policy.infer", 1 * NS, 7 * NS, {})]),
    ]
    tl = build_timeline(recs)
    assert tl.stages == ("wire.parse", "policy.infer", "unattributed")
    assert tl.per_stage["unattributed"].max == 0.0  # the two stages are back to back: no unattributed time
    assert tl.per_stage["wire.parse"].p50 == 1.0
    assert tl.per_stage["policy.infer"].p50 == 6.0
    assert tl.per_stage["policy.infer"].share > 0.75  # the dominant stage
    assert tl.num_traces == 3 and tl.step_range == (0, 2)


def test_slow_spike_and_slow_stage_anomalies():
    recs = [_rec(i, [("x", 0, 1 * NS, {})]) for i in range(10)]
    recs.append(_rec(10, [("x", 0, 90 * NS, {})]))
    tl = build_timeline(recs, slow_ms=50.0)
    kinds = {a.kind for a in tl.anomalies}
    assert "slow_spike" in kinds and "slow_stage" not in kinds
    spike = next(a for a in tl.anomalies if a.kind == "slow_spike")
    assert spike.stage == "x" and spike.step == 10 and spike.hint

    many = [_rec(i, [("y", 0, 80 * NS, {})]) for i in range(6)]
    tl2 = build_timeline(many, slow_ms=50.0)
    assert any(a.kind == "slow_stage" and a.stage == "y" for a in tl2.anomalies)


def test_stall_from_control_period():
    # 4 steps at a 10 ms beat, then a 200 ms gap -> stall
    ts = [0]
    for step in range(5):
        ts.append(ts[-1] + (200 * NS if step == 4 else 10 * NS))
    recs = [_rec(i, [("a", ts[i], ts[i] + 1 * NS, {})], t0=ts[i]) for i in range(len(ts))]
    tl = build_timeline(recs)
    stalls = [a for a in tl.anomalies if a.kind == "stall"]
    assert stalls and stalls[0].step == 5 and "usual" in stalls[0].detail


def test_step_gap_and_regression_and_error():
    recs = [_rec(i, [("a", 0, 1 * NS, {})], t0=i * NS) for i in range(4)]  # usual Δstep=1
    recs += [
        _rec(8, [("a", 0, 1 * NS, {})], t0=4 * NS),  # a jump
        _rec(6, [("a", 0, 1 * NS, {})], t0=5 * NS),  # a step back
        _rec(7, [("a", 0, 1 * NS, {"status": "error"})], t0=6 * NS, status="error", detail="boom"),
    ]
    tl = build_timeline(recs)
    kinds = [a.kind for a in tl.anomalies]
    assert "step_gap" in kinds and "step_regression" in kinds and "error" in kinds
    assert tl.gap_steps


def test_missing_stage_detected_against_majority():
    recs = [_rec(i, [("a", 0, 1 * NS, {}), ("b", 0, 1 * NS, {})]) for i in range(4)]
    recs += [_rec(i, [("a", 0, 1 * NS, {})]) for i in range(4, 8)]
    tl = build_timeline(recs)
    miss = [a for a in tl.anomalies if a.kind == "missing_stage"]
    assert miss and miss[0].stage == "b"


def test_idle_when_no_new_trace():
    recs = [_rec(i, [("a", i * NS, i * NS + 1, {})], t0=i * NS) for i in range(3)]
    tl = build_timeline(recs, now_ns=10_000 * NS, stall_s=1.0)
    assert any(a.kind == "idle" for a in tl.anomalies)


def test_render_text_is_plain_and_mentions_key_facts():
    recs = [_rec(i, [("policy.infer", 0, (1 + i) * NS, {})]) for i in range(20)]
    recs.append(_rec(20, [("policy.infer", 0, 90 * NS, {})]))
    tl = build_timeline(recs, slow_ms=50.0)
    out = render_text(tl, width=100)
    assert "\x1b[" not in out  # plain text (for export)
    assert "policy.infer" in out and "composite line" in out
    assert "slow_spike" in out and "↳" in out  # anomaly + what to look at
    assert "p95" in out


def test_render_ansi_has_color_and_empty_state():
    tl = build_timeline([])
    assert "the trace channel is empty" in render_ansi(tl, color=False)
    rec = _rec(0, [("a", 0, 1 * NS, {})])
    assert "\x1b[" in render_ansi(build_timeline([rec]), color=True)


def test_async_cadence_stall_without_step_gap_noise():
    # every request adds 6 steps, one per 66 ms; one takes 400 ms -> only that stall is reported, the usual Δstep=6 is
    # not a step_gap
    recs, t = [], 0
    for i in range(30):
        t += (400 if i == 20 else 66) * NS
        recs.append(_rec(100 + 6 * i, [("policy.infer", t, t + 30 * NS, {})], t0=t))
    tl = build_timeline(recs)
    assert [a.step for a in tl.anomalies if a.kind == "stall"] == [100 + 6 * 20]
    assert not [a for a in tl.anomalies if a.kind == "step_gap"]
    recs.append(_rec(100 + 6 * 29 + 60, [("policy.infer", t + 66 * NS, t + 96 * NS, {})], t0=t + 66 * NS))
    assert [a.kind for a in build_timeline(recs).anomalies if a.kind == "step_gap"] == [
        "step_gap"
    ]  # an irregular jump is still reported


def test_unattributed_time_is_a_lane():
    rec = _rec(0, [("wire.parse", 0, 1 * NS, {}), ("policy.infer", 4 * NS, 9 * NS, {})])  # 1..4 ms has no stage
    tl = build_timeline([rec])
    assert tl.points[0].stages["unattributed"] == 3.0


def test_main_loop_is_infer_even_when_other_kinds_dominate():
    infer = [_rec(i, [("a", i * NS, i * NS + 1, {})], t0=i * NS) for i in range(3)]
    decide = [
        _rec(1000 - i, [], t0=i * NS, kind="trigger.decide") for i in range(10)
    ]  # more of them, steps out of order
    tl = build_timeline(infer + decide)
    assert {p.kind for p in tl.points} == {"infer"}
    assert not [a for a in tl.anomalies if a.kind == "step_regression"]


def test_find_trace_prefers_main_loop():
    from apexio.stream.diagnostics import find_trace

    recs = [_rec(5, [], kind="infer"), _rec(5, [], kind="cognition_sys2.round")]
    assert find_trace(recs, 5) == (recs[0], True)
    assert find_trace(recs, 7) == (recs[0], False) and find_trace([], 1) == (None, False)


def test_replayed_session_is_not_idle_but_live_replay_uses_item_time():

    s = Stream(realtime_window_s=None)
    now = time.time_ns()
    for i in range(3):  # the times inside the records are long ago, the item times are "just now" (replay shift)
        s.put(
            "diagnostics.trace", i, _rec(i, [("a", i * NS, i * NS + 1, {})], t0=i * NS), timestamp_ns=now - (3 - i) * NS
        )
    assert not [a for a in timeline_from_stream(s).anomalies if a.kind == "idle"]  # offline: not judged
    assert not [a for a in timeline_from_stream(s, now_ns=now).anomalies if a.kind == "idle"]
    assert [a for a in timeline_from_stream(s, now_ns=now + 5_000 * NS).anomalies if a.kind == "idle"]


@pytest.fixture
def session(tmp_path):
    s = Stream(realtime_window_s=None)
    tr = build_tracer(s)
    for step in range(40):
        with tr.trace("infer", step=step):
            with tr.span("fe.recv"):
                pass
            with tr.span("policy.infer"):
                time.sleep(0.006 if step == 20 else 0.0005)
    d = tmp_path / "sess"
    r = StreamRecorder(s, d)
    r.drain()
    r.writer.close()
    return str(d)


def test_timeline_subcommand(capsys, session):
    assert inspect_main(["--session", session, "timeline", "--no-color", "--steps", "20"]) == 0
    out = capsys.readouterr().out
    assert "time · step composite line" in out
    assert "policy.infer" in out and "p95" in out


def test_timeline_json_and_export(capsys, tmp_path, session):
    out_file = tmp_path / "tl.txt"
    assert inspect_main(["--session", session, "timeline", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n"] == 40 and "policy.infer" in payload["stages"]

    assert inspect_main(["--session", session, "timeline", "--no-color", "--out", str(out_file)]) == 0
    body = out_file.read_text(encoding="utf-8")
    assert "policy.infer" in body and "\x1b[" not in body


def test_trace_and_why_subcommands(capsys, session):
    assert inspect_main(["--session", session, "trace", "--last", "5"]) == 0
    out = capsys.readouterr().out
    assert "infer" in out and "spans" in out

    assert inspect_main(["--session", session, "why", "--step", "20"]) == 0
    why = capsys.readouterr().out
    assert "policy.infer" in why
    assert "every channel at this step" in why
    assert "obs.state" not in why or "step" in why
