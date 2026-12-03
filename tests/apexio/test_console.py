"""Console pushes: the first is the whole timeline, later ones only the rows that are new or changed
(``StepTimelineView.delta``). A page that merges them holds exactly ``StepTimelineView.build()``: checked with a Python copy of the
merge on every push, and with the frontend's own ``merge`` under node on the same messages.

The console backend: the live side panel carries only the fields the frontend shows; Operator is the only write path."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import make_jpeg

from apexio.console.operator_bridge import OperatorBridge
from apexio.console.status_panel import LiveStatusPanel
from apexio.console.timeline_view import LISTS, RULER, StepTimelineView
from apexio.stream import Command, Event, GoalRecord, ObsFrame, PolicyOutput, Report, Stream
from apexio.stream.types import (
    ActionRecord,
    LaneRecord,
    ObsImage,
    ObsState,
    Span,
    TaskRecord,
    Telemetry,
    TraceRecord,
)

APP_JS = Path(__file__).resolve().parents[2] / "packages/apexio/apexio/console/static/app.js"
T0, DT = 10**18, 66_666_667


def _action(step, k):
    return np.array([step, k, 0.5], dtype=np.float32)


def _frame(s, step, *, t=None, req=None, executed=None, revision=0):
    t = T0 + step * DT if t is None else t
    s.put(
        "obs.frame",
        step,
        ObsFrame(
            client_timestamp_ns=t - 1000,
            state=np.zeros(2, np.float32),
            executed=executed,
            cameras=("head",),
            request_id="r",
            request_step=step if req is None else req,
            revision=revision,
        ),
        timestamp_ns=t,
    )


def _chunk(s, step, *, t=None):
    t = T0 + step * DT + 1 if t is None else t
    actions = [{"raw_action": _action(step, k).tolist(), "fields": {}} for k in range(3)]
    s.put(
        "policy.output",
        step,
        PolicyOutput(
            request_step=step,
            goal_id="g",
            goal_epoch=1,
            progress=step / 100,
            chunk={"chunk": {"actions": actions, "start_step": step}},
            latency_ms=5.0,
        ),
        timestamp_ns=t,
    )
    s.put(
        "diagnostics.trace",
        step,
        TraceRecord(f"t{step}", "infer", step, t - 5_000_000, t, spans=(Span("policy.infer", step, t - 4_000_000, t),)),
        timestamp_ns=t,
    )
    s.put("trigger.signal", step, {"state_error": float(step), "vision_error": 0.1}, timestamp_ns=t)


def _step(s, step):
    """One control step: the frame reports the action the previous chunk planned for it, then its own chunk."""
    _frame(s, step, executed=_action(step - 1, 1) if step else None)
    _chunk(s, step)


def scenario(s):
    """Feed ``s`` in batches (a generator: the caller pushes after each): growth, eviction from the front, rows that
    change after they were sent, and a new client session."""
    s.put("control.goal", 0, GoalRecord(1, "g", "wipe", issuer="operator"), timestamp_ns=T0 - 10)
    yield "empty"
    for step in range(0, 6):
        _step(s, step)
    s.put(
        "system.event",
        5,
        Event("e1", "review", 5, payload={"reason": "progress", "progress": 0.9}),
        timestamp_ns=T0 + 5 * DT + 2,
    )
    s.put(
        "control.command", 5, Command("c1", "cognition_sys2", "hold", {}, based_on_step=5), timestamp_ns=T0 + 5 * DT + 3
    )
    s.put("control.report", 5, Report("c1", "ok"), timestamp_ns=T0 + 5 * DT + 4)
    yield "first rows"
    _step(s, 6)
    yield "one step"
    _frame(s, 6, t=T0 + 6 * DT + 9, executed=_action(5, 1), revision=1)  # the newest step, revised
    yield "revision"
    # an event stamped after frame 7 reaches the console before that frame does: its `known` moves from 6 to 7
    s.put("system.event", 7, Event("e2", "say", 7, text="later"), timestamp_ns=T0 + 7 * DT + 5)
    s.put(
        "trigger.surprise",
        7,
        {"reason": "surprise", "signal": "state", "state_error": 9.0},
        timestamp_ns=T0 + 7 * DT + 5,
    )
    yield "event ahead of its frame"
    _frame(s, 7, executed=_action(6, 1))
    yield "the frame it waited for"
    # frame 8 reports an action of a chunk that arrives only with the next batch (sent before the frame was received)
    _chunk(s, 7)
    _frame(s, 8, executed=_action(8, 0), t=T0 + 8 * DT + 20)
    yield "frame ahead of its chunk"
    _chunk(s, 8)
    yield "the chunk it waited for"
    for step in range(9, 60):  # past max_steps / max_items: rows leave the front
        _step(s, step)
        if step % 7 == 0:
            s.put(
                "control.goal",
                step,
                GoalRecord(step, "g", f"goal {step}", issuer="cognition_sys2"),
                timestamp_ns=T0 + step * DT + 2,
            )
            s.put(
                "control.command", step, Command(f"c{step}", "operator", "release", {}), timestamp_ns=T0 + step * DT + 3
            )
        if step % 4 == 0:
            yield f"step {step}"
    yield "caught up"
    yield "nothing new"
    t = T0 + 60 * DT
    s.put(
        "obs.frame",
        0,
        ObsFrame(
            client_timestamp_ns=t,
            state=np.zeros(2, np.float32),
            executed=None,
            cameras=(),
            request_id="n",
            request_step=0,
            revision=0,
        ),
        timestamp_ns=t,
    )  # the client step goes back: a new session
    _chunk(s, 0, t=t + 1)
    yield "new session"
    _frame(s, 1, t=t + DT, executed=_action(0, 1))
    _chunk(s, 1, t=t + DT + 1)
    yield "its second step"


def merge(d, delta):
    """The frontend's ``merge`` (app.js), in Python."""
    for name, p in delta.items():
        if not isinstance(p, dict) or "rows" not in p:
            d[name] = p
        elif name == "ruler":
            for i, column in enumerate(RULER):
                d["ruler"][column] = d["ruler"][column][p["drop"] :][: p["keep"]] + [r[i] for r in p["rows"]]
        else:
            d[name] = d[name][p["drop"] :][: p["keep"]] + p["rows"]
    return d


def _wire(obj):
    return json.loads(json.dumps(obj, default=str))


def _pushes():
    """[(label, the push as it goes over the wire, what the page must hold after it)]."""
    s = Stream(realtime_window_s=None)
    view, sent, out = StepTimelineView(s, max_steps=20, max_items=12), {}, []
    for label in scenario(s):
        push = _wire(view.delta(sent))
        out.append((label, push, _wire(view.build())))
    return out


def test_merged_pushes_equal_the_whole_timeline():
    page, kinds = None, {}
    for label, push, want in _pushes():
        page = push["stream"] if "stream" in push else merge(page, push["delta"])
        kinds[label] = push
        assert {**page, "now": 0} == {**want, "now": 0}, label
    assert "stream" in kinds["empty"] and "stream" in kinds["new session"]  # whole timeline: first push, new session
    one = kinds["one step"]["delta"]
    assert one["ruler"] == {"drop": 0, "keep": 6, "rows": [[6, T0 + 6 * DT - 1000, T0 + 6 * DT, 6, 0, 1, [5, 1]]]}
    assert len(one["chunks"]["rows"]) == 1 and "events" not in one and "goals" not in one
    assert kinds["revision"]["delta"]["ruler"]["keep"] == 6  # only the revised row is resent
    assert kinds["the frame it waited for"]["delta"]["events"]["rows"][0]["known"] == 7
    assert kinds["the chunk it waited for"]["delta"]["ruler"]["rows"] == [
        [8, T0 + 8 * DT + 20 - 1000, T0 + 8 * DT + 20, 8, 0, 1, [8, 0]]
    ]
    assert kinds["caught up"]["delta"]["ruler"]["drop"] > 0  # the buffer is full: old rows leave
    assert set(kinds["nothing new"]["delta"]) == {"session", "now", "head_step", "t_start"}
    assert set(LISTS) <= set(kinds["empty"]["stream"])


def test_a_match_outlives_its_chunk():
    """A frame keeps the chunk its executed action came from after that chunk left the (shorter) chunk buffer."""
    s = Stream(realtime_window_s=None)
    view = StepTimelineView(s, max_steps=50, max_items=5)
    for step in range(3):
        _step(s, step)
    assert view.build()["ruler"]["exec"][:3] == [None, [0, 1], [1, 1]]
    for step in range(3, 30):
        _step(s, step)
    out = view.build()
    assert out["ruler"]["exec"][:3] == [None, [0, 1], [1, 1]] and len(out["chunks"]) == 5
    # pylint cannot tell that the value is not None here
    assert view.inspect(29)["frame"]["executed_from"] == {"chunk_step": 28, "index": 1, "ambiguous": 1}
    # pylint cannot tell that the value is not None here
    assert view.inspect(2)["frame"]["executed_from"]["chunk_step"] is None  # asked now: that chunk is gone


def test_the_frontend_merge_agrees(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: the frontend's merge is not run")
    pushes = _pushes()
    (tmp_path / "pushes.json").write_text(json.dumps([p for _, p, _ in pushes]))
    script = """
      const fs = require("fs");
      const src = fs.readFileSync(process.argv[1], "utf8").split("merge:begin")[1].split("/* merge:end */")[0];
      const merge = new Function(src.slice(src.indexOf("*/") + 2) + "; return merge;")();
      let page = null;
      const pages = JSON.parse(fs.readFileSync(process.argv[2], "utf8")).map(
        (o) => JSON.parse(JSON.stringify(page = o.stream || merge(page, o.delta))));
      console.log(JSON.stringify(pages));
    """
    run = subprocess.run(
        [node, "-e", script, str(APP_JS), str(tmp_path / "pushes.json")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run.returncode == 0, run.stderr

    # a browser reads every number as a double (ns stamps too)
    def doubles(text):
        return json.loads(text, parse_int=float)

    pages = doubles(run.stdout)
    assert len(pages) == len(pushes)
    for page, (label, _, want) in zip(pages, pushes):
        assert {**page, "now": 0} == {**doubles(json.dumps(want)), "now": 0}, label


def test_a_connection_gets_the_timeline_once_then_deltas():
    import asyncio
    import socket

    from websockets.asyncio.client import connect

    from apexio.console.server import ConsoleServer

    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    s = Stream(realtime_window_s=None)
    for step in range(3):
        _step(s, step)
    server = ConsoleServer(LiveStatusPanel(s), OperatorBridge(s), host="127.0.0.1", port=port, poll_s=0.02)

    async def run():
        ready, stop = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(server.serve_async(ready, stop))
        await ready.wait()
        pushes = []
        for _ in range(2):  # each connection starts from the whole timeline
            async with connect(f"ws://127.0.0.1:{port}/ws", max_size=None, proxy=None) as ws:
                first = json.loads(await asyncio.wait_for(ws.recv(), 5))
                _step(s, 3 + len(pushes))
                later = json.loads(await asyncio.wait_for(ws.recv(), 5))
                while "ruler" not in later.get("delta", {}):
                    later = json.loads(await asyncio.wait_for(ws.recv(), 5))
                pushes.append((first, later))
        stop.set()
        await task
        return pushes

    (first, later), (again, _) = asyncio.run(run())
    assert first["stream"]["ruler"]["step"] == [0, 1, 2] and "live" in first and "live" in later
    assert [r[0] for r in later["delta"]["ruler"]["rows"]] == [3] and "stream" not in later
    assert again["stream"]["ruler"]["step"] == [0, 1, 2, 3]


def _stream(n=30, *, dim=4):
    s = Stream(realtime_window_s=None)
    t0 = time.time_ns() - n * 66_666_667
    for step in range(n):
        t = t0 + step * 66_666_667
        s.put("obs.state", step, ObsState(state=np.arange(dim, dtype=np.float32), source="policy"), timestamp_ns=t)
        for cam in ("head", "left_wrist"):
            s.put(
                f"obs.image.{cam}", step, ObsImage(camera=cam, jpeg=make_jpeg(step), shape=(24, 32, 3)), timestamp_ns=t
            )
        s.put("diagnostics.telemetry", step, Telemetry(values={"gil_lag_p99_ms": 1.5}), timestamp_ns=t)
        s.put(
            "policy.output",
            step,
            PolicyOutput(request_step=step, goal_id="g1", goal_epoch=1, progress=step / n),
            timestamp_ns=t,
        )
        s.put(
            "control.action",
            step,
            ActionRecord(source="policy", selected="policy", start_step=step, num_actions=15),
            timestamp_ns=t,
        )
        if step == 0:
            s.put("control.lane", 0, LaneRecord(source="policy", issuer="init", reason="default"), timestamp_ns=t)
            s.put("cognition_sys2.task", 0, TaskRecord("t1", "keep tidy"), timestamp_ns=t)
        if step in (3, 20):  # trigger writes trigger.signal for every new value, below the threshold too
            s.put("trigger.signal", step, {"vision_error": 0.42 if step == 3 else 0.11, "cam": "head"}, timestamp_ns=t)
    return s


def test_live_snapshot_has_what_the_sidebar_shows():
    s = _stream()
    p = LiveStatusPanel(s, task_mode="event", source="ws://hub")
    L = p.live_snapshot()
    assert L["cameras"] == ["head", "left_wrist"]
    assert L["policy"] == {"present": True, "step": 29, "vision_error": 0.11, "state_error": None}
    assert L["diagnostics"]["telemetry"]["values"] == {"gil_lag_p99_ms": 1.5}
    ctl = L["control"]
    assert ctl["task"]["text"] == "keep tidy" and ctl["lane"]["source"] == "policy"
    assert ctl["action"] == {"source": "policy", "selected": "policy", "start_step": 29}
    assert any(c["name"] == "obs.state" for c in L["channels"])
    assert p.session() == {"source": "ws://hub", "task_mode": "event", "head_step": 29}
    assert p.frame_bytes("head") and p.frame_bytes("nope") is None


def test_panel_survives_empty_stream():
    L = LiveStatusPanel(Stream(realtime_window_s=None)).live_snapshot()
    assert L["cameras"] == [] and L["policy"]["present"] is False
    assert L["control"] == {"task": None, "lane": None, "action": None} and L["diagnostics"]["telemetry"] is None


def test_operator_passthrough_event_and_clear():
    s = _stream(3)
    out = OperatorBridge(s, task_mode="passthrough").submit("pick the cup")
    assert out["via"] == "control.command" and out["kind"] == "set_goal"
    assert s.latest("control.command").value.kind == "set_goal"

    out = OperatorBridge(s, task_mode="event").submit("look left")
    assert out["via"] == "system.event" and out["kind"] == "user_input"
    ev = s.latest("system.event").value
    assert ev.kind == "user_input" and ev.payload["utterance"] == "look left" and ev.text

    out = OperatorBridge(s).submit("null")
    assert out["kind"] == "clear_goal"
    assert s.latest("control.command").value.kind == "clear_goal"
    with pytest.raises(ValueError):
        OperatorBridge(s, task_mode="cognition_sys2")


def test_operator_control_commands():
    s = _stream(3)
    op = OperatorBridge(s)
    out = op.control("hold")
    c = s.latest("control.command").value
    assert out["kind"] == "hold" and c.kind == "hold" and c.issuer == "operator" and c.id == out["cmd_id"]
    for k in ("release", "estop", "estop_release"):
        assert op.control(k)["kind"] == k
    with pytest.raises(ValueError):
        op.control("override")


def test_operator_trigger_config_merges_and_rejects_bad_values():
    s = _stream(3)
    op, p = OperatorBridge(s), LiveStatusPanel(s)
    assert p.live_snapshot()["trigger_config"] is None
    op.trigger_config({"state_threshold": "5"})
    assert op.trigger_config({"vision_threshold": 1.2}) == {"state_threshold": 5.0, "vision_threshold": 1.2}
    assert p.live_snapshot()["trigger_config"] == {"state_threshold": 5.0, "vision_threshold": 1.2}
    for bad in ({"nope": 1}, {"state_threshold": 0}, {"state_threshold": "nan"}, {"state_threshold": "inf"}):
        with pytest.raises(ValueError):
            op.trigger_config(bad)
    assert s.latest("meta.trigger_config").value == {"state_threshold": 5.0, "vision_threshold": 1.2}


def test_evt_lane_label_names_the_signal_that_woke_the_cognition_sys2():
    from apexio.console.timeline_view import _evt_label

    assert _evt_label("review", {"reason": "surprise", "vision_error": 0.834}) == "vis_surprise 0.83"
    assert _evt_label("review", {"reason": "surprise", "state_error": 9.12, "progress": 0.5}) == "state_surprise 9.12"
    assert _evt_label("review", {"reason": "progress", "progress": 0.91}) == "progress 0.91"
    assert _evt_label("review", {"reason": "arrived", "held": True}) == "arrived"
    assert _evt_label("review", {}) == "review"
    assert _evt_label("user_input", {"utterance": "hi"}) == "user_input"
    assert _evt_label("presence", {"mark": "enter"}) == "person in"
    assert _evt_label("presence", {"mark": "leave"}) == "person out"


def test_operator_records_presence_marks_as_events():
    """Person in / out: writes an event only (does not wake the cognition_sys2), at the head step when written, timed by
    the wall clock at which the hub got it."""
    s = _stream(5)
    op = OperatorBridge(s, task_mode="event")
    assert s.head_step() == 4
    out = op.presence("enter")
    ev = s.latest("system.event").value
    assert out["kind"] == "presence" and out["mark"] == "enter" and out["step"] == 4
    assert ev.kind == "presence" and ev.payload == {"mark": "enter", "issuer": "operator"}
    assert ev.step == 4 and "entered" in ev.text
    assert s.latest("control.command") is None  # no command written
    assert s.latest("cognition_sys2.task").value.status == "active"  # the task status is unchanged
    assert s.latest("system.event").timestamp_ns > 0

    op.presence("leave")
    again = s.latest("system.event").value
    assert again.id != ev.id and "left" in again.text
    with pytest.raises(ValueError):
        op.presence("wave")


def test_asr_sends_data_url_and_validates_input():
    from types import SimpleNamespace

    from apexio.console.asr import ASRClient

    seen = {}

    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" put the cup to the right of the sink. "))]
        )

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    asr = ASRClient()
    assert asr.transcribe("AAAA", "audio/webm;codecs=opus", client=fake) == {
        "text": "put the cup to the right of the sink."
    }
    assert seen["messages"][0]["content"][0]["input_audio"]["data"] == "data:audio/webm;base64,AAAA"
    assert "error" in asr.transcribe("", client=fake)
    assert "error" in asr.transcribe("AAAA", "text/html", client=fake)


def test_tts_speaks_only_new_cognition_sys2_say_once():
    from apexio.console.tts import TTSSynthesizer

    s = Stream(realtime_window_s=None)
    played = []
    sp = TTSSynthesizer(s, speaker=played.append)
    now = time.time_ns()
    s.put("system.event", 1, Event("old", "say", 1, text="an old line from the replay"), timestamp_ns=sp.t0 - 1)
    s.put("system.event", 2, Event("a", "say", 2, text="a cup by the sink"), timestamp_ns=now)
    s.put("system.event", 3, Event("a", "say", 3, text="a cup by the sink"), timestamp_ns=now)
    s.put("system.event", 4, Event("r", "review", 4, text="not a say"), timestamp_ns=now)
    s.put("system.event", 5, Event("b", "say", 5, text=""), timestamp_ns=now)
    for it in sp.cursor.poll():
        sp.handle(it)
    assert played == ["a cup by the sink"]
    sp.t0 = 0
    assert not sp.handle(
        type("It", (), {"value": Event("c", "say", 6, text="backlog"), "timestamp_ns": now - int(60e9)})()
    )


def test_voice_audio_mode_sends_recording_to_cognition_sys2_without_asr(monkeypatch):
    import asyncio

    from apexio.console import server as srv

    asr_fail = type("A", (), {"transcribe": lambda self, *a: pytest.fail("audio mode must not call ASR")})()
    s = _stream(3)
    server = srv.ConsoleServer(
        LiveStatusPanel(s), OperatorBridge(s, task_mode="event"), asr_client=asr_fail, voice_audio=True
    )
    sent = []
    conn = type("Conn", (), {"send": lambda self, m: asyncio.sleep(0, sent.append(json.loads(m)))})()
    asyncio.run(server._asr(conn, {"req": 7, "audio": "QUFBQQ==", "mime": "audio/webm;codecs=opus"}))
    ev = s.latest("system.event").value
    assert sent[0]["req"] == 7 and sent[0]["result"]["sent"]["id"] == ev.id
    assert ev.kind == "user_input" and ev.payload == {"utterance": "", "audio": "QUFBQQ==", "mime": "audio/webm"}
    with pytest.raises(ValueError):
        OperatorBridge(s).submit_audio("QUFBQQ==", "audio/webm")  # passthrough has no cognition_sys2 to listen


def test_slow_asr_does_not_block_control_ops(monkeypatch):
    import asyncio
    import socket

    from websockets.asyncio.client import connect

    from apexio.console import server as srv

    slow_asr = type("A", (), {"transcribe": lambda self, audio, mime: (time.sleep(0.5), {"text": "hi"})[1]})()
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    s = _stream(3)
    server = srv.ConsoleServer(
        LiveStatusPanel(s), OperatorBridge(s), host="127.0.0.1", port=port, poll_s=0.05, asr_client=slow_asr
    )

    async def run():
        ready, stop = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(server.serve_async(ready, stop))
        await ready.wait()
        async with connect(f"ws://127.0.0.1:{port}/ws", max_size=None, proxy=None) as ws:
            await ws.send(json.dumps({"op": "asr", "req": 1, "audio": "AAAA", "mime": "audio/webm"}))
            await ws.send(json.dumps({"op": "ping", "req": 2}))
            order = []
            while len(order) < 2:
                m = json.loads(await asyncio.wait_for(ws.recv(), 5))
                if m.get("op") == "reply":
                    order.append((m["req"], m["result"]))
        stop.set()
        await task
        return order

    assert asyncio.run(run()) == [(2, {"pong": True}), (1, {"text": "hi"})]


def test_a_replay_refuses_commands_and_says_it_is_one():
    import asyncio
    import socket
    import urllib.request

    from websockets.asyncio.client import connect

    from apexio.console import server as srv

    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    s = _stream(3)
    server = srv.ConsoleServer(
        LiveStatusPanel(s), OperatorBridge(s), host="127.0.0.1", port=port, poll_s=0.05, replay=True
    )

    async def run():
        ready, stop = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(server.serve_async(ready, stop))
        await ready.wait()
        meta = await asyncio.to_thread(lambda: json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta")))
        async with connect(f"ws://127.0.0.1:{port}/ws", max_size=None, proxy=None) as ws:
            await ws.send(json.dumps({"op": "control", "req": 1, "kind": "estop"}))
            while (m := json.loads(await asyncio.wait_for(ws.recv(), 5))).get("op") != "reply":
                pass
        stop.set()
        await task
        return meta["mode"], m["result"]

    mode, result = asyncio.run(run())
    assert mode == "replay" and "recorded session" in result["error"]
    assert s.latest("control.command") is None


def test_static_files_stay_inside_the_static_dir(tmp_path):
    """A sibling directory whose name starts like the static dir's (``static2``) is outside it."""
    from types import SimpleNamespace

    from apexio.console.server import ConsoleServer

    for name, text in (("static/app.js", "ok"), ("static2/secret.txt", "secret")):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    s = Stream()
    server = ConsoleServer(LiveStatusPanel(s), OperatorBridge(s), static_dir=tmp_path / "static")

    def get(path):
        return server.process_request(None, SimpleNamespace(path=path))

    assert get("/static/app.js").body == b"ok"
    assert get("/static/../static2/secret.txt").status_code == 404


def test_the_console_tunes_the_thresholds_the_trigger_reads():
    from apexio.trigger.engine import TUNABLE

    assert OperatorBridge.TRIGGER_KEYS == TUNABLE  # written twice: console and trigger may not import each other
