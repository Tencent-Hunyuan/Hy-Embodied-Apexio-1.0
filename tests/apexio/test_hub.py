"""The relay hub: control's stream mirrored and served; writes are checked at the hub and land in control's stream.

ws transport hardening: reconnect after a hub restart, goal / mux re-seeded, a put while disconnected raises,
per-message fault tolerance."""

from __future__ import annotations

import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from conftest import fill_stream

from apexio.hub.config import HubConfig, RecordingConfig
from apexio.hub.server import StreamHub
from apexio.stream import Command, Event, GoalRecord, LaneRecord, ObsState, Stream, serialization
from apexio.stream.record import StreamRecorder
from apexio.stream.replay import load_session
from apexio.stream.store import SessionReader
from apexio.stream.transport import RemoteStream, StreamServer


def _until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_hub_relays_reads_and_checked_writes(tmp_path):
    control = Stream(realtime_window_s=None)
    upstream = StreamServer(control, "127.0.0.1", 0).start()
    hub = StreamHub(
        f"ws://127.0.0.1:{upstream.port}",
        HubConfig(port=0, tokens={"op": ["operator"]}, recording=RecordingConfig(dir=str(tmp_path / "rec"))),
    ).start()
    url = f"ws://127.0.0.1:{hub.port}"
    client = None
    try:
        client = RemoteStream(url, subscribe=["obs.state", "system.event"], since="start", token="op")
        control.put("obs.state", 5, ObsState(np.zeros(2)))
        _until(lambda: client.latest("obs.state") is not None)
        assert client.latest("obs.state").step == 5 and upstream.n_connections == 1  # control serves the hub only

        client.put("system.event", -1, Event("e1", "review", -1, payload={"source": "door"}))  # a device without a step
        _until(lambda: control.latest("system.event") is not None)
        assert control.latest("system.event").value.step == 5  # control's head step
        _until(lambda: client.latest("system.event") is not None)  # and back through the mirror

        client.rpc("put", ch="control.command", step=5, value=Command("c1", "operator", "hold"))
        _until(lambda: control.latest("control.command") is not None)
        with pytest.raises(RuntimeError, match="not writable"):
            client.rpc("put", ch="obs.state", step=6, value=ObsState(np.ones(2)))
        with pytest.raises(ConnectionError, match="unauthorized"):
            RemoteStream(url, subscribe=["system.event"], since="now", token="nope")
        with pytest.raises(RuntimeError, match="not permitted"):
            client.rpc("put", ch="control.command", step=5, value=Command("c2", "cognition_sys2", "hold"))
        assert [it.value.id for it in control.channel("control.command").slice_steps(0, 10)] == ["c1"]
        assert hub.counters()["hub_rejected_puts"] == 2
    finally:
        if client is not None:
            client.close()
        hub.stop()
        upstream.stop()
    assert list((tmp_path / "rec").rglob("obs.state*"))  # recorded by the hub


def _wait(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def hub():
    s = Stream(realtime_window_s=None)
    h = StreamServer(s, "127.0.0.1", 0).start()
    made = [h]

    def restart(stream=None):
        made[-1].stop()
        nh = StreamServer(stream or s, "127.0.0.1", made[0].port).start()
        made.append(nh)
        return nh

    yield s, h, restart
    made[-1].stop()


def test_a_client_started_before_the_hub_listens_waits_for_it():
    from conftest import free_port

    port, s = free_port(), Stream(realtime_window_s=None)
    late = []
    starter = threading.Timer(0.6, lambda: late.append(StreamServer(s, "127.0.0.1", port).start()))
    starter.start()
    try:
        r = RemoteStream(f"ws://127.0.0.1:{port}", subscribe=["system.event"], connect_timeout_s=5.0)
        assert r.connected and late
        r.close()
    finally:
        starter.join()
        for h in late:
            h.stop()
    t0 = time.monotonic()
    with pytest.raises(ConnectionRefusedError):  # nobody comes: it gives up after connect_timeout_s
        RemoteStream(f"ws://127.0.0.1:{free_port()}", subscribe=["system.event"], connect_timeout_s=0.5)
    assert 0.4 < time.monotonic() - t0 < 3.0


def test_stop_closes_active_connections(hub):
    s, h, _ = hub
    r = RemoteStream(f"ws://127.0.0.1:{h.port}", subscribe=["*"], reconnect=False)
    assert _wait(lambda: h.n_connections == 1)
    h.stop()
    assert _wait(lambda: r.closed)
    s.put("system.event", 1, Event(id="late", kind="k", step=1))
    time.sleep(0.1)
    assert len(r.channel("system.event")) == 0  # a stopped hub pushes nothing more
    with pytest.raises(ConnectionError):
        r.put("system.event", 1, Event(id="x", kind="k", step=1))
    r.close()


def test_reconnect_does_not_replay_what_the_mirror_holds(hub):
    s, h, restart = hub
    for i in range(3):
        s.put("system.event", i, Event(id=f"e{i}", kind="say", step=i))
    r = RemoteStream(f"ws://127.0.0.1:{h.port}", subscribe=["system.event"], since="start")
    try:
        assert _wait(lambda: len(r.channel("system.event")) == 3)
        restart()
        assert _wait(lambda: r.reconnects == 1)
        s.put("system.event", 3, Event(id="e3", kind="say", step=3))
        assert _wait(lambda: len(r.channel("system.event")) == 4)
        assert [it.value.id for it in r.channel("system.event").slice_steps(0, 9)] == ["e0", "e1", "e2", "e3"]
    finally:
        r.close()


def test_since_now_seeds_latest_goal_and_mux(hub):
    s, h, _ = hub
    s.put("control.goal", 5, GoalRecord(epoch=1, goal_id="g1", text="old"))
    s.put("control.goal", 9, GoalRecord(epoch=2, goal_id="g2", text="wipe", issuer="operator"))
    s.put("control.lane", 9, LaneRecord(source="hold", issuer="operator"))
    s.put("system.event", 9, Event(id="old", kind="k", step=9))
    r = RemoteStream(
        f"ws://127.0.0.1:{h.port}", subscribe=["control.goal", "control.lane", "system.event"], since="now"
    )
    try:
        assert _wait(lambda: r.latest("control.goal") is not None and r.latest("control.lane") is not None)
        assert r.latest("control.goal").value.epoch == 2 and len(r.channel("control.goal")) == 1
        assert r.latest("control.lane").value.source == "hold"
        assert len(r.channel("system.event")) == 0  # channels that are not seeded stay since=now
    finally:
        r.close()


def test_hub_restart_same_port_reconnects_and_resubscribes(hub):
    s, h, restart = hub
    s.put("control.goal", 1, GoalRecord(epoch=1, goal_id="g1", text="wipe"))
    r = RemoteStream(
        f"ws://127.0.0.1:{h.port}",
        subscribe=["control.goal", "control.lane", "system.event", "control.command"],
        since="now",
        max_backoff_s=0.2,
    )
    try:
        assert _wait(lambda: r.latest("control.goal") is not None)
        reader = r.channel("system.event").cursor("now", name="t")
        h.stop()
        assert _wait(lambda: not r.connected)
        with pytest.raises(ConnectionError):  # a write while disconnected is not dropped silently
            r.put("control.command", 1, Command(id="lost", issuer="cognition_sys2", kind="hold"))
        with pytest.raises(ConnectionError):
            r.rpc("stats")
        # the goal changes while disconnected
        s.put("control.goal", 3, GoalRecord(epoch=2, goal_id=None, text=None, issuer="trigger"))
        restart()
        assert _wait(lambda: r.connected)
        assert _wait(lambda: r.latest("control.goal").value.epoch == 2)  # the re-seed on reconnect brings it
        assert r.reconnects == 1 and not r.closed
        assert reader.gap  # items may have been lost while disconnected: a mirror reader must know
        r.put("control.command", 4, Command(id="after", issuer="cognition_sys2", kind="hold"))
        assert _wait(lambda: any(i.value.id == "after" for i in s.channel("control.command").slice_steps(0, 100)))
        s.put("system.event", 5, Event(id="e5", kind="k", step=5))
        assert _wait(lambda: len(r.channel("system.event")) == 1)
        assert "lost" not in {i.value.id for i in s.channel("control.command").slice_steps(0, 100)}
    finally:
        r.close()


def test_reconnect_does_not_duplicate_unchanged_seed(hub):
    s, h, restart = hub
    s.put("control.goal", 1, GoalRecord(epoch=1, goal_id="g1", text="wipe"))
    s.put("control.lane", 1, LaneRecord(source="policy", issuer="init"))
    r = RemoteStream(
        f"ws://127.0.0.1:{h.port}", subscribe=["control.goal", "control.lane"], since="now", max_backoff_s=0.2
    )
    try:
        assert _wait(lambda: len(r.channel("control.goal")) == 1 and len(r.channel("control.lane")) == 1)
        restart()
        assert _wait(lambda: r.reconnects == 1)
        time.sleep(0.2)
        assert len(r.channel("control.goal")) == 1 and len(r.channel("control.lane")) == 1 and r.seed_dups == 2
    finally:
        r.close()


def test_close_while_reconnecting_returns_promptly(hub):
    _, h, _ = hub
    r = RemoteStream(f"ws://127.0.0.1:{h.port}", subscribe=["*"], max_backoff_s=0.2, connect_timeout_s=0.5)
    h.stop()
    assert _wait(lambda: not r.connected)
    t0 = time.time()
    r.close()
    assert time.time() - t0 < 2.0 and r.closed


def test_bad_messages_do_not_drop_connection(hub):
    s, h, _ = hub
    r = RemoteStream(f"ws://127.0.0.1:{h.port}", subscribe=["system.event"], reconnect=False)
    try:
        r._send({"op": "put", "ch": "system.event", "step": "abc", "value": 1})
        with r._send_lock:
            r._conn.send(b"\xc1garbage")
        with pytest.raises(RuntimeError, match="not writable"):
            r.rpc("put", ch="obs.state", step=1, value=1)
        s.put("system.event", 2, Event(id="ok", kind="k", step=2))
        with pytest.raises(RuntimeError, match="unknown op"):
            r.rpc("range", ch="system.event")
        s.put("system.event", 3, Event(id="ok2", kind="k", step=3))
        assert _wait(lambda: len(r.channel("system.event")) == 2) and not r.closed
        assert h.bad_messages >= 2 and h.rejected_puts == 2  # a non-contract type + a read-only channel
    finally:
        r.close()


def test_trace_writable_by_default(hub):
    from apexio.stream import TraceRecord

    s, h, _ = hub
    r = RemoteStream(f"ws://127.0.0.1:{h.port}", subscribe=[])
    try:
        r.put("diagnostics.trace", 3, TraceRecord(trace_id="t", kind="cognition_sys2.round", step=3, t0_ns=1, t1_ns=2))
        assert _wait(lambda: s.has("diagnostics.trace") and len(s.channel("diagnostics.trace")) == 1)
    finally:
        r.close()


def test_cursor_since_latest():
    s = Stream()
    assert s.channel("control.goal").cursor("latest").poll() == []
    s.put("control.goal", 1, "a")
    s.put("control.goal", 2, "b")
    assert [i.value for i in s.channel("control.goal").cursor("latest").poll()] == ["b"]


def test_put_rejects_non_contract_values(hub):
    s, h, _ = hub
    r = RemoteStream(f"ws://127.0.0.1:{h.port}", subscribe=["system.event"], reconnect=False)
    try:
        for ch, bad in (
            ("control.command", {"issuer": "operator", "kind": "estop_release"}),
            ("system.event", "garbage"),
            ("diagnostics.trace", 1),
        ):
            with pytest.raises(RuntimeError, match="expects"):
                r.rpc("put", ch=ch, step=1, value=bad)
        assert not s.has("control.command") or len(s.channel("control.command")) == 0
        assert h.rejected_puts == 3
    finally:
        r.close()


def test_step_minus_one_stamps_head_step():
    s = Stream(realtime_window_s=None)
    s.put("obs.state", 41, 0)
    h = StreamServer(s, "127.0.0.1", 0).start()
    r = RemoteStream(f"ws://127.0.0.1:{h.port}", subscribe=["system.event"], reconnect=False)
    try:
        r.rpc("put", ch="ext.door.state", step=-1, value={"open": True})
        r.rpc(
            "put", ch="system.event", step=-1, value=Event(id="d", kind="review", step=-1, payload={"source": "door"})
        )
        assert s.latest("ext.door.state").step == 41
        assert s.latest("system.event").step == s.latest("system.event").value.step == 41
    finally:
        r.close()
        h.stop()


def test_token_scopes_cmd_issuer(monkeypatch):
    s = Stream(realtime_window_s=None)
    h = StreamServer(
        s,
        "127.0.0.1",
        0,
        tokens={"op-secret": ["operator", "cognition_sys2"], "cognition_sys2-secret": ["cognition_sys2"]},
    ).start()
    url = f"ws://127.0.0.1:{h.port}"
    cognition_sys2 = RemoteStream(url, subscribe=["control.command"], reconnect=False, token="cognition_sys2-secret")
    op = RemoteStream(url, subscribe=["control.command"], reconnect=False, token="op-secret")
    try:

        def cmd(i, issuer):
            return Command(id=i, issuer=issuer, kind="estop_release")

        for who, issuer, ok in (
            (cognition_sys2, "operator", False),
            (cognition_sys2, "cognition_sys2", True),
            (op, "operator", True),
        ):
            if ok:
                who.rpc("put", ch="control.command", step=1, value=cmd(f"{issuer}-ok", issuer))
            else:
                with pytest.raises(RuntimeError, match="not permitted"):
                    who.rpc("put", ch="control.command", step=1, value=cmd(f"{issuer}-bad", issuer))
        assert sorted(i.value.id for i in s.channel("control.command").slice_steps(0, 9)) == [
            "cognition_sys2-ok",
            "operator-ok",
        ]
        monkeypatch.setenv("APEXIO_STREAM_TOKEN", "op-secret")
        env = RemoteStream(url, subscribe=["control.command"], reconnect=False)
        try:
            env.rpc("put", ch="control.command", step=1, value=cmd("env-ok", "operator"))
        finally:
            env.close()
    finally:
        for r in (cognition_sys2, op):
            r.close()
        h.stop()


def test_a_hub_with_tokens_serves_only_connections_that_present_one(monkeypatch):
    """Not only commands: an event wakes the cognition_sys2 as an operator's words do, and every channel shows the
    robot's cameras or state."""
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    monkeypatch.delenv("APEXIO_STREAM_TOKEN", raising=False)
    s = Stream(realtime_window_s=None)
    s.put("system.event", 1, Event(id="seen", kind="k", step=1))
    h = StreamServer(s, "127.0.0.1", 0, tokens={"device": [], "op-secret": ["operator"]}).start()
    url = f"ws://127.0.0.1:{h.port}"
    try:
        for token in (None, "guess"):
            with pytest.raises(ConnectionError, match="unauthorized"):
                RemoteStream(url, subscribe=["*"], token=token)
        with connect(url) as raw:  # no sub at all: nothing is written, nothing is told
            put = {"op": "put", "ch": "system.event", "step": 1, "value": Event(id="forged", kind="user_input", step=1)}
            raw.send(serialization.packb(put))
            for op in ({**put, "id": 1}, {"op": "stats", "id": 2}):
                raw.send(serialization.packb(op))
                assert serialization.unpackb(raw.recv(timeout=5))["error"].startswith("unauthorized")
            raw.send(serialization.packb({"op": "sub", "id": 3, "patterns": ["*"], "token": "guess"}))
            assert serialization.unpackb(raw.recv(timeout=5))["error"].startswith("unauthorized")
            with pytest.raises(ConnectionClosed):  # a wrong token ends the connection, with no item sent
                raw.recv(timeout=5)
        assert [i.value.id for i in s.channel("system.event").slice_steps(0, 9)] == ["seen"] and h.rejected_puts == 2
        device = RemoteStream(
            url, subscribe=["system.event"], reconnect=False, token="device"
        )  # a token with no issuers
        try:
            assert _wait(lambda: len(device.channel("system.event")) == 1)
            device.rpc("put", ch="system.event", step=1, value=Event(id="door", kind="review", step=1))
            with pytest.raises(RuntimeError, match="not permitted"):
                device.rpc("put", ch="control.command", step=1, value=Command(id="c", issuer="operator", kind="hold"))
        finally:
            device.close()
    finally:
        h.stop()
    with pytest.raises(ValueError, match="empty"):
        StreamServer(s, "127.0.0.1", 0, tokens={"": ["operator"]})


def test_a_refused_token_is_not_retried():
    """A hub that comes back with other tokens: the client stops instead of knocking every 2 s."""
    s = Stream(realtime_window_s=None)
    h = StreamServer(s, "127.0.0.1", 0, tokens={"old": []}).start()
    port = h.port
    r = RemoteStream(f"ws://127.0.0.1:{port}", subscribe=["system.event"], token="old", max_backoff_s=0.1)
    try:
        h.stop()
        h = StreamServer(s, "127.0.0.1", port, tokens={"new": []}).start()
        assert _wait(lambda: r.closed, 5.0) and r.reconnects == 0
        time.sleep(0.3)
        assert h.n_connections == 0
    finally:
        r.close()
        h.stop()


def _record(tmp_path, n=60, **kw):
    src = fill_stream(n)
    rec = StreamRecorder(src, tmp_path / "sess", meta={"note": "t"}, **kw)
    rec.drain()
    rec.writer.close()
    return src, tmp_path / "sess"


def test_record_roundtrip(tmp_path):
    src, path = _record(tmp_path)
    r = SessionReader(path)
    assert set(r.channels()) == set(src.channels()) - {"policy.vision"}  # features are opt-in
    for name in r.channels():
        a = src.channel(name).slice_steps(0, 10**9)
        b = list(r.iter(name))
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert (x.step, x.timestamp_ns) == (y.step, y.timestamp_ns)
    a = src.channel("obs.state").at(7).value.state
    b = [i for i in r.iter("obs.state") if i.step == 7][0].value.state
    assert np.array_equal(a, b)
    j = [i for i in r.iter("obs.image.head") if i.step == 5][0].value.jpeg
    assert j == src.channel("obs.image.head").at(5).value.jpeg


def test_load_session_reproduces_values(tmp_path):
    src, path = _record(tmp_path)
    dst = load_session(path)
    for c in src.channels():
        assert [(i.step, i.timestamp_ns) for i in dst.channel(c).slice_steps(0, 10**9)] == [
            (i.step, i.timestamp_ns) for i in src.channel(c).slice_steps(0, 10**9)
        ]
    assert dst.head_step() == src.head_step()


def test_inspect_cli_offline(tmp_path):
    _, path = _record(tmp_path)
    for args in (["channels"], ["tail", "obs.state"], ["at", "obs.state", "3"], ["lag"]):
        p = subprocess.run(
            [sys.executable, "-m", "apexio.cli", "inspect", "--session", str(path), *args],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert p.returncode == 0, (args, p.stderr)
        assert p.stdout.strip()


def test_recorder_reports_gap_when_reader_too_slow(tmp_path):

    s = Stream(realtime_window_s=None)
    ch = s.channel("obs.state")
    ch.max_items = 10
    rec = StreamRecorder(s, tmp_path / "s")
    rec._attach_new()
    for i in range(50):
        s.put("obs.state", i, i)
    rec.drain()
    assert rec.gaps.get("obs.state") == 1
    rec.writer.close()


def test_features_opt_in_are_int8_and_readable(tmp_path):
    from apexio.stream import VisionFeature

    rng = np.random.default_rng(0)
    comp = rng.standard_normal((288, 1024)).astype(np.float16)
    comp[3] = 0  # all-zero row: scale must not divide by 0
    bad = comp.copy()
    bad[0, 0] = np.nan  # non-finite stays lossless
    s = Stream(realtime_window_s=None)
    for step, c in enumerate((comp, bad)):
        s.put("policy.vision", step, VisionFeature("pred", "all", step, step, c, np.arange(288)))
    rec = StreamRecorder(s, tmp_path / "s", features=True)
    rec.drain()
    rec.writer.close()
    a, b = [i.value.features for i in SessionReader(tmp_path / "s").iter("policy.vision")]
    assert a.dtype == np.float16 and a.shape == comp.shape
    rel = np.abs(a.astype(np.float32) - comp).max(-1) / np.maximum(np.abs(comp).max(-1).astype(np.float32), 1e-6)
    assert rel.max() < 1 / 100 and not a[3].any()  # <= half an int8 step per row
    assert np.array_equal(b, bad, equal_nan=True)
    assert (
        tmp_path / "s" / "policy.vision.mpk"
    ).stat().st_size < 1.6 * comp.nbytes  # int8 item ~0.5x + the lossless NaN item 1x
    off = StreamRecorder(s, tmp_path / "off")
    off.drain()
    off.writer.close()
    assert "policy.vision" not in SessionReader(tmp_path / "off").channels()


def test_recorder_shrinks_images_on_disk_only(tmp_path):
    import cv2

    from apexio.stream import ObsImage

    def jpg(h, w):
        return cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8))[1].tobytes()

    s = Stream(realtime_window_s=None)
    for cam, (h, w) in {
        "head": (400, 640),
        "left_wrist": (316, 384),
        "right_wrist": (480, 640),
        "tiny": (24, 32),
    }.items():
        s.put(f"obs.image.{cam}", 0, ObsImage(camera=cam, jpeg=jpg(h, w), shape=(h, w, 3)))
    for name, side in (("s384", 384), ("raw", 0)):
        rec = StreamRecorder(s, tmp_path / name, image_long_side=side)
        rec.drain()
        rec.writer.close()
    got = {
        c: next(SessionReader(tmp_path / "s384").iter(f"obs.image.{c}")).value for c in ("head", "left_wrist", "tiny")
    }
    assert got["head"].shape == (240, 384, 3) and cv2.imdecode(np.frombuffer(got["head"].jpeg, np.uint8), 1).shape == (
        240,
        384,
        3,
    )
    assert got["left_wrist"].shape == (316, 384, 3) and got["tiny"].shape == (24, 32, 3)  # at most 384: untouched
    assert next(SessionReader(tmp_path / "s384").iter("obs.image.right_wrist")).value.shape == (
        288,
        384,
        3,
    )  # wrist: same rule
    assert next(SessionReader(tmp_path / "raw").iter("obs.image.head")).value.shape == (400, 640, 3)
    assert s.channel("obs.image.head").at(0).value.shape == (400, 640, 3)  # the live stream is not touched
