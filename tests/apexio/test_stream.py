"""Stream robustness: multiple writers out of order, session reset, isolation of serialization failures, concurrency
invariants.

Stream schema: recordings and peers of another major are refused; plugin writes.

The console's main view: only real records such as obs.frame, laid out by client step."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from conftest import free_port
from websockets.sync.server import serve

from apexio.console.timeline_view import StepTimelineView, StepWatermarkIndex
from apexio.stream import Command, Event, Stream, serialization
from apexio.stream.channel import Channel
from apexio.stream.store import SessionReader
from apexio.stream.transport import RemoteStream, StreamServer
from apexio.stream.types import (
    SCHEMA_VERSION,
    GoalRecord,
    ObsFrame,
    ObsImage,
    PolicyOutput,
    Report,
    Span,
    TraceRecord,
)


def test_default_retention_policy():
    s = Stream(realtime_window_s=15.0)
    dense = s.channel("obs.state")
    assert dense.max_age_ns == 15_000_000_000
    assert s.channel("obs.image.head").max_age_ns == 15_000_000_000  # wildcard
    sparse = s.channel("system.event")
    assert sparse.max_age_ns is None and sparse.max_items == 256
    assert s.channel("policy.vision").max_age_ns == 15_000_000_000
    assert s.spec_for("something.else").dense is True


def test_head_step_follows_obs_state(stream):
    assert stream.head_step() == 299


def test_match_and_put():
    s = Stream()
    s.put("obs.image.head", 0, b"x")
    s.put("obs.image.wrist", 0, b"y")
    assert s.match("obs.image.*") == ["obs.image.head", "obs.image.wrist"]
    assert s.latest("nope") is None


def test_put_latest_at_range():
    ch = Channel("x", max_age_s=None, max_items=1000)
    for s in range(0, 100, 2):
        ch.put(s, f"v{s}")
    assert ch.latest().step == 98
    assert ch.at(51).step == 50  # the latest at or before it
    assert ch.at(50).step == 50
    assert ch.at(-1) is None
    assert ch.at(51, tolerance=0) is None
    assert [i.step for i in ch.slice_steps(10, 20)] == [10, 12, 14, 16, 18, 20]
    assert ch.oldest_step() == 0 and ch.newest_step() == 98


def test_max_items_eviction_and_cursor_gap():
    ch = Channel("x", max_age_s=None, max_items=10)
    cur = ch.cursor("start")
    for s in range(25):
        ch.put(s, s)
    assert len(ch) == 10 and ch.oldest_step() == 15
    got = cur.poll()
    assert cur.gap is True  # reading too slowly → gap
    assert [i.step for i in got] == list(range(15, 25))
    assert cur.poll() == []


def test_max_age_eviction_uses_item_time():
    ch = Channel("x", max_age_s=1.0, max_items=10_000)
    for s in range(100):
        ch.put(s, s, timestamp_ns=s * 100_000_000)  # 10 Hz
    # newest t=9.9 s, window 1.0 s → only the last ~11 items with t ≥ 8.9 s stay
    assert 10 <= len(ch) <= 12
    assert ch.newest_step() == 99


def test_step_regression_resets_window():
    ch = Channel("x", max_age_s=None, max_items=100)
    cur = ch.cursor("start")
    for s in range(10):
        ch.put(s, s)
    cur.poll()
    ch.put(0, "new-session")  # the step goes back
    assert ch.generation == 1 and len(ch) == 1
    got = cur.poll()
    assert [i.value for i in got] == ["new-session"]


def test_cursor_now_start_and_wait():
    ch = Channel("x", max_age_s=None)
    ch.put(1, "a")
    now = ch.cursor("now")
    start = ch.cursor("start")
    assert now.poll() == [] and [i.value for i in start.poll()] == ["a"]

    def later():
        time.sleep(0.05)
        ch.put(2, "b")

    threading.Thread(target=later).start()
    t0 = time.monotonic()
    got = now.wait(2.0)
    assert [i.value for i in got] == ["b"] and time.monotonic() - t0 < 1.0
    assert now.wait(0.05) == []  # a timeout returns empty, no exception


def test_writer_never_blocked_by_slow_reader():
    ch = Channel("x", max_age_s=None, max_items=256)
    slow = ch.cursor("start", name="slow")  # never polls
    stop = threading.Event()
    seqs = []

    def fast_reader():
        cur = ch.cursor("start", name="fast")
        while not stop.is_set():
            seqs.extend(i.seq for i in cur.wait(0.05))

    t = threading.Thread(target=fast_reader)
    t.start()
    t0 = time.perf_counter()
    for s in range(50_000):
        ch.put(s, s)
    dt = time.perf_counter() - t0
    stop.set()
    t.join()
    assert dt < 3.0  # 50k writes, independent of the slow reader
    assert seqs == sorted(seqs)
    assert slow.lag() == 256
    infos = {c["name"]: c for c in ch.cursors_info()}
    assert infos["slow"]["lag"] == 256


def test_clock_going_backwards_keeps_time_index_monotonic():
    ch = Channel("x", max_age_s=1.0, max_items=1000)
    base = 10**18
    for i in range(20):
        ch.put(i, i, timestamp_ns=base + i * 10**8)
    ch.put(20, 20, timestamp_ns=base)  # the clock steps back
    for i in range(21, 40):
        ch.put(i, i, timestamp_ns=base + i * 10**8)
    assert ch._ts == sorted(ch._ts)
    assert ch.latest().step == 39 and ch.latest().timestamp_ns == base + 39 * 10**8
    assert ch.oldest_step() >= 29  # the 1 s window evicts by the monotonic index


def _wait(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


# ------------------------------------------------------------------ multi-writer channels
def test_multi_writer_cmd_step_interleave_loses_nothing():
    """trigger writes at the current step, the cognition_sys2 at an older event's step: interleaved steps must not be
    taken for a session reset that drops unconsumed commands."""
    s = Stream(realtime_window_s=None)
    cur = s.channel("control.command").cursor("now", name="applier")
    s.put("control.command", 100, Command(id="trg", issuer="trigger", kind="clear_goal"))
    s.put("control.command", 90, Command(id="brn", issuer="cognition_sys2", kind="set_goal"))
    got = cur.poll()
    assert [i.value.id for i in got] == ["trg", "brn"] and not cur.gap
    ch = s.channel("control.command")
    assert ch.generation == 0 and ch.out_of_order == 1
    assert ch.newest_step() == 100 and ch.oldest_step() == 90
    assert [i.value.id for i in ch.slice_steps(0, 10**9)] == ["trg", "brn"]  # by seq
    assert ch.at(95).value.id == "brn" and ch.at(100).value.id == "trg"


@pytest.mark.parametrize(
    "name", ["system.event", "control.command", "control.report", "cognition_sys2.task", "diagnostics.trace"]
)
def test_sparse_multi_writer_channels_are_unordered(name):
    assert Stream().channel(name).ordered is False


@pytest.mark.parametrize(
    "name",
    ["obs.state", "obs.image.head", "policy.output", "policy.vision", "control.goal", "control.lane", "control.action"],
)
def test_single_writer_channels_keep_session_reset(name):
    assert Stream().channel(name).ordered is True


def test_unordered_channel_eviction():
    ch = Channel("x", max_age_s=None, max_items=5, ordered=False)
    for st in (10, 3, 12, 7, 11, 2, 15):
        ch.put(st, st)
    assert [i.value for i in ch.slice_steps(0, 100)] == [12, 7, 11, 2, 15]  # evicted in write order


# ------------------------------------------------------------------ session reset
def test_previous_session_does_not_leak_into_new_session():
    ch = Channel("obs.state", max_age_s=None, max_items=1000)
    for st in range(100, 120):
        ch.put(st, f"old{st}")
    ch.put(5, "new5")  # the client restarts, the step is small again
    assert ch.generation == 1
    assert ch.at(200).value == "new5"  # must not return the old session's old110
    assert ch.at(3) is None
    assert ch.slice_steps(0, 10**9) == [ch.latest()]


# ------------------------------------------------------------------ serialization isolation
def test_object_array_rejected_at_pack_time():
    with pytest.raises(TypeError):
        serialization.packb(np.array([object()], dtype=object))


def test_unserializable_item_does_not_kill_ws_subscription():
    s = Stream(realtime_window_s=None)
    hub = StreamServer(s, "127.0.0.1", 0).start()
    try:
        r = RemoteStream(f"ws://127.0.0.1:{hub.port}", subscribe=["*"])
        try:
            reader = r.channel("policy.output").cursor("now", name="t")
            s.put("system.event", 1, Event(id="e1", kind="k", step=1))
            s.put("policy.output", 2, {"bad": object()})
            s.put("system.event", 3, Event(id="e3", kind="k", step=3))
            assert _wait(lambda: len(r.channel("system.event")) == 2)
            assert hub.skipped_items == 1 and r.gaps.get("policy.output") == 1
            assert reader.gap  # the hub side's gap reached the mirror reader
        finally:
            r.close()
    finally:
        hub.stop()


def test_recorder_skips_unserializable_item(tmp_path):
    from apexio.stream.record import StreamRecorder

    s = Stream(realtime_window_s=None)
    rec = StreamRecorder(s, tmp_path / "sess")
    s.put("system.event", 1, Event(id="a", kind="k", step=1))
    s.put("system.event", 2, {"bad": object()})
    s.put("system.event", 3, Event(id="b", kind="k", step=3))
    rec.drain()
    rec.stop()
    assert rec.skipped == {"system.event": 1}
    assert [i.value.id for i in SessionReader(tmp_path / "sess").iter("system.event")] == ["a", "b"]


# ------------------------------------------------------------------ concurrency invariants
def test_concurrent_multi_writers_every_reader_sees_every_item_in_seq_order():
    """3 writers (steps out of order) + 4 waiting readers: with enough capacity every reader gets exactly all items, seq
    strictly increasing."""
    ch = Channel("control.command", max_age_s=None, max_items=100_000, ordered=False)
    N, W = 3000, 3
    results = [[] for _ in range(4)]
    stop = threading.Event()

    def reader(out):
        cur = ch.cursor("start")
        while not stop.is_set() or cur.lag():
            out.extend(i.seq for i in cur.wait(0.02))

    def writer(k):
        rng = np.random.default_rng(k)
        for st in rng.integers(0, 1000, N):
            ch.put(int(st), k)

    rs = [threading.Thread(target=reader, args=(o,)) for o in results]
    ws = [threading.Thread(target=writer, args=(k,)) for k in range(W)]
    for t in rs + ws:
        t.start()
    for t in ws:
        t.join()
    stop.set()
    for t in rs:
        t.join()
    for out in results:
        assert out == list(range(N * W))
    assert ch.generation == 0


def test_remote_stream_same_shape_reads_for_unordered_channels():
    s = Stream(realtime_window_s=None)
    hub = StreamServer(s, "127.0.0.1", 0).start()
    try:
        r = RemoteStream(f"ws://127.0.0.1:{hub.port}", subscribe=["control.command"])
        try:
            r.put("control.command", 50, Command(id="a", issuer="cognition_sys2", kind="hold"))
            r.put("control.command", 40, Command(id="b", issuer="cognition_sys2", kind="release"))
            assert _wait(lambda: len(s.channel("control.command")) == 2 and len(r.channel("control.command")) == 2)
            assert [i.value.id for i in s.channel("control.command").slice_steps(0, 100)] == ["a", "b"]
            assert [i.value.id for i in r.channel("control.command").slice_steps(0, 100)] == ["a", "b"]
        finally:
            r.close()
    finally:
        hub.stop()


def test_new_recordings_are_written_as_the_current_major(tmp_path):
    from apexio.stream.store import SessionWriter

    writer = SessionWriter(tmp_path / "s")
    writer.close()
    assert SessionReader(tmp_path / "s").meta()["format"] == SCHEMA_VERSION[0]


def test_reader_refuses_another_format(tmp_path):
    for meta in ('{"format": 1}', "{}"):
        (tmp_path / "session.json").write_text(meta)
        with pytest.raises(ValueError, match="recording format"):
            SessionReader(tmp_path)


def test_writer_refuses_a_directory_of_another_format(tmp_path):
    from apexio.stream.store import SessionWriter

    (tmp_path / "session.json").write_text('{"format": 1}')
    with pytest.raises(ValueError, match="format 1 recording"):
        SessionWriter(tmp_path)
    assert '"format": 1' in (tmp_path / "session.json").read_text()  # the old stamp is left alone


def test_client_refuses_a_hub_of_another_major():
    port = free_port()

    def old_hub(conn):  # a hub whose sub reply carries no schema
        for raw in conn:
            msg = serialization.unpackb(raw)
            conn.send(serialization.packb({"op": "reply", "id": msg["id"], "ok": True, "result": ["evt"]}))

    server = serve(old_hub, "127.0.0.1", port)

    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(ConnectionError, match="schema"):
            RemoteStream(f"ws://127.0.0.1:{port}", subscribe=["system.event"], reconnect=False)
    finally:
        server.shutdown()


def test_plugin_writes_ext_and_events_with_step_minus_one():
    s = Stream(realtime_window_s=None)
    s.put("obs.state", 42, None)
    hub = StreamServer(s, "127.0.0.1", 0).start()
    remote = RemoteStream(f"ws://127.0.0.1:{hub.port}", subscribe=["system.event"], reconnect=False)
    try:
        remote.rpc("put", ch="ext.door.open", step=-1, value={"open": True})
        remote.rpc(
            "put",
            ch="system.event",
            step=-1,
            value=Event(id="d1", kind="review", step=-1, payload={"source": "esp32_door"}),
        )
        assert _wait(lambda: s.has("ext.door.open") and s.has("system.event"))
        assert s.latest("ext.door.open").step == 42 and s.latest("ext.door.open").value == {"open": True}
        assert s.latest("system.event").step == 42 and s.latest("system.event").value.payload["source"] == "esp32_door"
        with pytest.raises(RuntimeError, match="not writable"):
            remote.rpc("put", ch="obs.state", step=-1, value=None)
    finally:
        remote.close()
        hub.stop()


def test_trigger_and_console_can_publish_the_trigger_config_through_the_hub():
    s = Stream(realtime_window_s=None)
    hub = StreamServer(s, "127.0.0.1", 0).start()
    remote = RemoteStream(f"ws://127.0.0.1:{hub.port}", subscribe=["meta.*"], reconnect=False)
    try:
        remote.rpc("put", ch="meta.trigger_config", step=0, value={"state_threshold": 3.0})
        assert _wait(lambda: s.has("meta.trigger_config"))
        assert s.latest("meta.trigger_config").value == {"state_threshold": 3.0}
    finally:
        remote.close()
        hub.stop()


MS = 1_000_000


def _act(k: int) -> dict:
    return {"raw_action": np.array([k, k + 0.5], np.float32)}


def _req(s: Stream, head: int, n: int, t: int, *, executed=None, horizon: int = 5, cam=True):
    """One request: history = head-n+1..head, received by control at t; the chunk covers head..head+horizon-1."""
    for step in range(head - n + 1, head + 1):
        ex = None if executed is None else executed.get(step)
        s.put(
            "obs.frame",
            step,
            ObsFrame(
                client_timestamp_ns=1000 + step * 66 * MS,
                state=np.full(3, step, np.float32),
                executed=ex,
                cameras=("head",) if (cam and step == head) else (),
                request_id=f"r{head}",
                request_step=head,
            ),
            timestamp_ns=t,
        )
    s.put("obs.image.head", head, ObsImage(camera="head", jpeg=b"\xff\xd8" + bytes([head % 256])), timestamp_ns=t)
    t1 = t + 200 * MS
    s.put(
        "diagnostics.trace",
        head,
        TraceRecord(
            trace_id=f"tr{head}",
            kind="infer",
            step=head,
            t0_ns=t,
            t1_ns=t1,
            spans=(Span("policy.infer", head, t, t1),),
            meta={"frames_new": n},
        ),
        timestamp_ns=t1,
    )
    chunk = {"chunk": {"start_step": head, "actions": [_act(head * 100 + k) for k in range(horizon)]}}
    s.put(
        "policy.output",
        head,
        PolicyOutput(request_step=head, goal_id="g", goal_epoch=1, chunk=chunk, progress=0.1),
        timestamp_ns=t1,
    )
    return t1


def test_known_step_is_a_step_function():
    s = Stream(realtime_window_s=None)
    _req(s, 10, 3, 100 * MS)
    _req(s, 15, 5, 500 * MS)
    k = StepWatermarkIndex()
    for it in s.channel("obs.frame").slice_steps(0, 10**9):  # as the view feeds it: in arrival order
        k.add(it)
    assert k.at(50 * MS) is None and k.at(100 * MS) == 10 and k.at(499 * MS) == 10 and k.at(500 * MS) == 15


def test_ruler_is_exactly_the_reported_frames():
    s = Stream(realtime_window_s=None)
    s.put("control.goal", 0, GoalRecord(epoch=1, goal_id="g", text="before", issuer="client"), timestamp_ns=1)
    _req(s, 10, 4, 100 * MS)
    _req(s, 15, 5, 500 * MS)
    _req(s, 25, 5, 900 * MS)  # 16..20 never reported: a gap
    s.put("system.event", 12, Event(id="e", kind="k", step=12, severity=1), timestamp_ns=600 * MS)
    s.put("control.command", 12, Command(id="c", issuer="trigger", kind="clear_goal"), timestamp_ns=600 * MS)
    s.put("control.report", 15, Report(cmd_id="c", status="ok"), timestamp_ns=950 * MS)
    d = StepTimelineView(s).build()
    r = d["ruler"]
    assert r["step"] == [7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25]
    assert r["ts"][0] == 1000 + 7 * 66 * MS and r["req"][4] == 15
    assert r["exec"] == [None] * 14  # no executed_action reported
    assert d["events"][0]["step"] == 12 and d["events"][0]["known"] == 15
    assert d["reports"][0]["known"] == 25
    assert d["goals"][0]["carry"] and d["goals"][0]["text"] == "before"


def test_executed_action_is_matched_byte_exact_only():
    s = Stream(realtime_window_s=None)
    _req(s, 10, 3, 100 * MS)
    sent = _act(10 * 100 + 2)["raw_action"]  # the 3rd action of chunk@10
    close = np.nextafter(sent, np.float32(np.inf)).astype(np.float32)  # off by 1 ulp only
    assert not np.array_equal(close, sent)
    _req(s, 13, 3, 400 * MS, executed={12: sent, 13: close})
    v = StepTimelineView(s)
    r = v.build()["ruler"]
    i12, i13 = r["step"].index(12), r["step"].index(13)
    assert r["exec"][i12] == [10, 2]
    assert r["exec"][i13] == [None, None]  # 1 ulp off does not count either
    x = v.inspect(12)
    # pylint cannot tell that the value is not None here
    assert x["frame"]["executed_from"]["chunk_step"] == 10 and x["carried_by"]["req_step"] == 13
    assert [c["chunk_step"] for c in x["chunks"]] == [10]


def test_inspect_and_frames_never_fabricate():
    s = Stream(realtime_window_s=None)
    _req(s, 10, 3, 100 * MS)
    _req(s, 20, 3, 500 * MS)
    v = StepTimelineView(s)
    assert v.inspect(15)["frame"] is None  # not reported
    assert v.inspect(15)["request"] is None
    # pylint cannot tell that the value is not None here
    assert v.inspect(20)["request"]["trace"] == "tr20"
    assert v.frame_at("head", 15).step == 10 and v.frame_at("head", 5) is None


def test_new_client_session_on_head_regression():
    s = Stream(realtime_window_s=None)
    v = StepTimelineView(s)
    _req(s, 1000, 3, 100 * MS)
    assert v.build()["head_step"] == 1000 and v.session == 0
    _req(s, 20, 3, 900 * MS)
    d = v.build()
    assert v.session == 1 and d["ruler"]["step"] == [18, 19, 20]
    assert [q["step"] for q in d["requests"]] == [20]


def test_wake_labels_split_vision_surprise_from_clock_watch():
    from apexio.console.timeline_view import _evt_label

    def label(**p):
        return _evt_label("review", p)

    assert (
        label(reason="surprise", signal="vision", phase="onset", vision_error=0.83, gate="yes")
        == "vis_surprise 0.83 onset yes"
    )
    assert label(reason="surprise", signal="vision", phase="settle", gate="unsure") == "vis_surprise settle unsure"
    assert label(reason="surprise", signal="state", state_error=9.1) == "state_surprise 9.10"
    assert label(reason="watch", gate="yes") == "watch yes"


def test_surprise_onsets_are_listed_apart_from_events():
    s = Stream(realtime_window_s=None)
    _req(s, 10, 3, 100 * MS)
    _req(s, 15, 5, 500 * MS)
    s.put(
        "trigger.surprise",
        11,
        {"vision_error": 0.9, "reason": "surprise", "signal": "vision", "phase": "onset"},
        timestamp_ns=310 * MS,
    )
    facts = {"state_error": 9.1, "reason": "surprise", "signal": "state"}
    s.put("trigger.surprise", 13, facts, timestamp_ns=330 * MS)
    s.put("system.event", 13, Event(id="e", kind="review", step=13, payload=facts), timestamp_ns=331 * MS)
    d = StepTimelineView(s).build()
    assert [(x["step"], x["signal"], x["label"], x["known"]) for x in d["surprises"]] == [
        (11, "vision", "vis_surprise 0.90 onset", 10),
        (13, "state", "state_surprise 9.10", 10),
    ]
    assert [e["label"] for e in d["events"]] == ["state_surprise 9.10"]


def test_signals_are_listed_without_gate_copies():
    s = Stream(realtime_window_s=None)
    _req(s, 10, 3, 100 * MS)
    s.put("trigger.signal", 10, {"vision_error": 0.45, "progress": 0.2}, timestamp_ns=310 * MS)
    s.put("trigger.signal", 10, {"state_error": 3.0}, timestamp_ns=311 * MS)
    s.put("trigger.signal", 10, {"progress": 0.3}, timestamp_ns=312 * MS)  # nothing to plot
    s.put("trigger.signal", 10, {"vision_error": 0.9, "reason": "surprise", "gate": "yes"}, timestamp_ns=320 * MS)
    assert StepTimelineView(s).build()["signals"] == [
        {"step": 10, "vision_error": 0.45},
        {"step": 10, "state_error": 3.0},
    ]
