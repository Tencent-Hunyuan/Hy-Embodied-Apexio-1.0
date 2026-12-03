"""Business-level tests for the new loop; fake models, real stream and executor."""

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import goal, input_event, make_jpeg, quiet, surprise, vision

from apexio.cognition_sys2.decider import Decision, parse_decision
from apexio.cognition_sys2.supervisor import CognitionSys2Supervisor
from apexio.stream import Command, Event, Item, ObsImage, PolicyOutput, StateSequence, Stream, TaskRecord, VisionFeature
from apexio.trigger.engine import TriggerEngine
from apexio.trigger.gate import VisualWakeGate
from apexio.trigger.signals import DiscrepancyTracker


def pump(fn, predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        fn()
        if predicate():
            return
        time.sleep(0.002)
    raise AssertionError("loop did not reach expected state")


@pytest.mark.parametrize("answer,wakes", [("no", False), ("yes", True), ("unsure", True)])
def test_gate_has_only_attention_authority(answer, wakes):
    s = Stream()  # observation: no goal
    engine = TriggerEngine(s, lambda *_: answer, cooldown_s=0)
    try:
        quiet(s, engine)
        vision(s, 14, 0.9)
        engine.step()
        pump(engine.step, lambda: engine.pending is None)
        assert (s.latest("system.event") is not None) == wakes
        assert s.latest("control.command") is None
        assert s.latest("trigger.signal").value["gate"] == answer
        produced = s.latest("trigger.surprise")  # recorded whatever the gate says
        assert produced.step == 14 and produced.value["signal"] == "vision" and "gate" not in produced.value
    finally:
        engine.close()


def test_gate_timeout_wakes_cognition_sys2_without_stopping_robot():
    def failed(*_):
        raise TimeoutError()

    s = Stream()
    engine = TriggerEngine(s, failed)
    try:
        quiet(s, engine)
        vision(s, 14, 0.9)
        engine.step()
        pump(engine.step, lambda: engine.pending is None)
        payload = s.latest("system.event").value.payload
        assert payload["gate_error"] == "TimeoutError" and payload["gate"] == "unsure"
        assert s.latest("control.command") is None
    finally:
        engine.close()


def test_slow_gate_does_not_block_processing_and_old_result_is_ignored():
    release = threading.Event()
    s = Stream()
    engine = TriggerEngine(s, lambda *_: (release.wait(2), "yes")[1], cooldown_s=0, watch_every_s=float("inf"))
    try:
        quiet(s, engine)
        vision(s, 14, 0.9)
        engine.step()
        for step in range(28, 140, 14):  # the same change keeps going: one call
            vision(s, step, 0.9)
            engine.step()
        assert engine.calls == 1
        goal(s)  # control changed while the gate thinks
        engine.step()
        release.set()
        pump(engine.step, lambda: engine.pending is None)
        assert s.latest("system.event") is None
    finally:
        release.set()
        engine.close()


def test_change_is_asked_at_onset_and_once_after_it_settles(monkeypatch):
    import apexio.trigger.engine as module

    now = [10.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    s, asked = Stream(), []
    t = time.time_ns()
    for k, age in enumerate((5, 2, 1)):  # head frames arrive every ~1.3 s
        s.put("obs.image.head", k, ObsImage("head", make_jpeg(k)), timestamp_ns=t - age * 10**9)
    engine = TriggerEngine(
        s, lambda ask, frames: asked.append((ask, frames)) or "no", cooldown_s=0, watch_region="the sink"
    )
    try:
        quiet(s, engine)
        vision(s, 14, 0.9)
        engine.step()
        pump(engine.step, lambda: engine.pending is None)
        assert asked[0][0] == {"region": "the sink", "goal": None}
        assert len(asked[0][1]) == 2 * 2  # from 3 s before the onset: not the 5 s one
        now[0] = 11
        vision(s, 28, 0.9)
        engine.step()
        now[0] = 12.9
        engine.step()
        assert len(asked) == 1
        now[0] = 13
        engine.step()  # 2 s without change: change check
        pump(engine.step, lambda: engine.pending is None)
        now[0] = 30
        engine.step()
        triggers = [x.value["phase"] for x in s.channel("trigger.signal").slice_steps(0, 100) if "gate" in x.value]
        assert triggers == ["onset", "change"] and s.latest("system.event") is None
    finally:
        engine.close()


def test_cognition_sys2_hold_during_a_change_does_not_cancel_the_settle_check(monkeypatch):
    """10-10 live: the cognition_sys2 idled (re-hold) while the person was leaving, which dropped the 'person left'
    check."""
    import apexio.trigger.engine as module
    from apexio.stream import LaneRecord

    now = [10.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    s = Stream()
    s.put("control.lane", 0, LaneRecord("hold", issuer="cognition_sys2", cmd_id="c1"))
    engine = TriggerEngine(s, lambda *_: "yes", cooldown_s=0)
    try:
        quiet(s, engine)
        vision(s, 14, 0.9)
        engine.step()
        pump(engine.step, lambda: engine.pending is None)  # onset: person arrives
        s.put("control.lane", 1, LaneRecord("hold", issuer="cognition_sys2", cmd_id="c2"))
        engine.step()  # cognition_sys2 idles: new hold command
        now[0] = 14
        engine.step()
        pump(engine.step, lambda: engine.pending is None)
        now[0] = 30
        engine.step()
        assert [e.payload["phase"] for e in (x.value for x in s.channel("system.event").slice_steps(0, 100))] == [
            "onset",
            "change",
        ]
    finally:
        engine.close()


def test_sub_task_scene_is_watched_on_a_clock(monkeypatch):
    import apexio.trigger.engine as module
    from apexio.trigger.engine import WORK_REGION

    now = [10.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    s, asked = Stream(), []
    goal(s)
    s.put("obs.image.head", 1, ObsImage("head", make_jpeg(1)))
    engine = TriggerEngine(s, lambda ask, frames: asked.append(ask) or "yes", cooldown_s=0, watch_every_s=3)
    try:
        engine.step()
        pump(engine.step, lambda: engine.pending is None)
        assert asked == [{"region": WORK_REGION, "goal": "clean"}]
        payload = s.latest("system.event").value.payload
        assert (payload["reason"], payload["gate"]) == ("watch", "yes")
        now[0] = 12.9
        engine.step()
        assert len(asked) == 1
        now[0] = 13
        engine.step()
        pump(engine.step, lambda: engine.pending is None)
        assert len(asked) == 2
    finally:
        engine.close()


def test_state_deviation_reaches_cognition_sys2_without_the_gate():
    s = Stream()
    goal(s)
    engine = TriggerEngine(s, lambda *_: pytest.fail("no gate for state"), cooldown_s=0, watch_every_s=float("inf"))
    try:
        surprise(s)
        engine.step()
        payload = s.latest("system.event").value.payload
        assert (payload["reason"], payload["signal"]) == ("surprise", "state") and engine.calls == 0
    finally:
        engine.close()


def test_console_can_retune_thresholds_live():
    s = Stream()
    goal(s)
    engine = TriggerEngine(s, None, watch_every_s=float("inf"))
    try:
        s.put("meta.trigger_config", 0, {"state_threshold": 3, "vision_threshold": -1, "observe_vision_margin": "x"})
        engine.step()
        assert engine.config() == {"state_threshold": 3.0, "vision_threshold": 0.8, "observe_vision_margin": 0.05}
        engine.publish_config()
        assert s.latest("meta.trigger_config").value == {**engine.config(), "signals": ["progress", "state", "vision"]}
    finally:
        engine.close()


def test_completion_candidate_bypasses_gate_and_needs_a_rise_each_time():
    s = Stream()
    goal(s)
    engine = TriggerEngine(
        s,
        lambda *_: pytest.fail("completion must go to cognition_sys2"),
        cooldown_s=0,
        progress_warmup_steps=0,
        watch_every_s=float("inf"),
    )
    try:
        for step, p in enumerate(
            (0.99, 0.99, 0.3, 0.99, 0.99, 0.3, 0.99), 1
        ):  # high from the start (after warm-up): the policy thinks it is done, reported once
            s.put("policy.output", step, PolicyOutput(step, "g", 1, progress=p))
            engine.step()
        assert [e.step for e in s.channel("system.event").slice_steps(0, 20)] == [1, 4, 7]
        goal(s, epoch=2)  # a new goal can report again
        s.put("policy.output", 8, PolicyOutput(8, "g", 2, progress=0.99))
        engine.step()
        s.put("policy.output", 9, PolicyOutput(9, "g", 2, progress=0.99))
        engine.step()
        assert [e.step for e in s.channel("system.event").slice_steps(0, 20)] == [1, 4, 7, 8]
        assert s.latest("control.command") is None
    finally:
        engine.close()


def test_observation_without_goal_reports_deviations_but_not_progress():
    from apexio.stream import LaneRecord

    s = Stream()
    s.put("control.lane", 0, LaneRecord("hold", issuer="cognition_sys2"))  # after idle: no goal, cognition_sys2 hold
    engine = TriggerEngine(s, cooldown_s=0)
    try:
        for step, p in ((1, 0.3), (2, 0.99)):
            s.put("policy.output", step, PolicyOutput(step, None, 0, progress=p))
            engine.step()
        assert s.latest("system.event") is None  # no sub-task, no completion
        surprise(s, epoch=0, step=3)
        engine.step()
        assert s.latest("system.event").value.payload["reason"] == "surprise"
        s.put("control.lane", 0, LaneRecord("prepare", issuer="cognition_sys2"))
        engine.step()  # preparation does not compare predictions
        surprise(s, epoch=0, step=10)
        engine.step()
        assert len(s.channel("system.event").slice_steps(0, 100)) == 1
    finally:
        engine.close()


def test_infinite_thresholds_record_signals_but_never_wake():
    s = Stream()
    goal(s)
    inf = float("inf")
    engine = TriggerEngine(
        s,
        lambda *_: pytest.fail("nothing to gate"),
        cooldown_s=0,
        state_threshold=inf,
        vision_threshold=inf,
        observe_vision_margin=inf,
        progress_threshold=inf,
        watch_every_s=inf,
    )
    try:
        surprise(s)
        engine.step()
        for step, p in ((3, 0.3), (4, 0.99)):
            s.put("policy.output", step, PolicyOutput(step, "g", 1, progress=p))
            engine.step()
        assert s.latest("system.event") is None
        assert len(s.channel("trigger.signal").slice_steps(0, 10)) >= 2
    finally:
        engine.close()


def test_progress_is_ignored_during_warmup_after_goal_start():
    s = Stream()
    goal(s)  # the goal takes effect at step 0
    engine = TriggerEngine(s, cooldown_s=0, progress_warmup_steps=60)
    try:
        for step, p in ((10, 0.3), (30, 0.99), (59, 0.99)):  # values inside the warm-up do not count
            s.put("policy.output", step, PolicyOutput(step, "g", 1, progress=p))
            engine.step()
        assert s.latest("system.event") is None
        for step, p in ((61, 0.99), (62, 0.99), (63, 0.3), (64, 0.99)):
            s.put("policy.output", step, PolicyOutput(step, "g", 1, progress=p))
            engine.step()
        assert [e.step for e in s.channel("system.event").slice_steps(0, 100)] == [61, 64]
    finally:
        engine.close()


def test_pairing_ignores_wrong_dimensions_and_matches_visual_targets():
    signal = DiscrepancyTracker()
    signal.ingest(Item(0, 1, 0, PolicyOutput(1, "g", 1, predicted_state=StateSequence((2,), np.zeros((1, 3))))))
    assert (
        signal.ingest(Item(1, 2, 0, PolicyOutput(2, "g", 1, realized_state=StateSequence((2,), np.ones((1, 2)))))) == {}
    )
    pred = VisionFeature("pred", "head", 1, 5, np.ones((2, 2)), np.arange(2))
    real = VisionFeature("realized", "head", 5, 5, -np.ones((2, 2)), np.arange(2))
    assert signal.ingest(Item(2, 1, 0, pred)) == {}
    assert signal.ingest(Item(3, 5, 0, real))["vision_error"] == pytest.approx(2)


def test_vision_pairs_next_frame_prediction_with_next_request_head():
    """G2: predictions target head+5, realized features only exist at request heads every 14 steps."""
    signal = DiscrepancyTracker()

    def feat(kind, step, target, x):
        return VisionFeature(kind, "all", step, target, np.full((2, 2), x), np.arange(2))

    assert signal.ingest(Item(0, 0, 0, feat("pred", 0, 5, 1.0))) == {}
    assert signal.ingest(Item(1, 14, 0, feat("pred", 14, 19, 1.0))) == {}  # not yet due for step 14
    assert signal.ingest(Item(2, 14, 0, feat("realized", 14, 14, -1.0)))["vision_error"] == pytest.approx(2)
    assert signal.ingest(Item(3, 40, 0, feat("realized", 40, 40, 1.0))) == {}  # pred(19) is 21 steps late


def test_observation_uses_lower_vision_threshold_than_a_running_sub_task():
    from apexio.stream import GoalRecord, LaneRecord

    s = Stream()
    s.put("control.goal", 0, GoalRecord(1, None, None))
    s.put("control.lane", 0, LaneRecord("hold"))
    engine = TriggerEngine(s, cooldown_s=0, vision_threshold=0.8, observe_vision_margin=0.5)
    try:
        quiet(s, engine)
        vision(s, 14, 0.55)
        engine.step()
        assert (
            s.latest("system.event").value.payload["signal"] == "vision"
        )  # observation: 0.55 wakes the cognition_sys2
        s.put("control.goal", 1, GoalRecord(2, "g", "clean"))
        s.put("control.lane", 1, LaneRecord("policy"))
        engine.step()
        n = len(s.channel("system.event").slice_steps(0, 100))
        vision(s, 28, 0.55)
        engine.step()
        assert len(s.channel("system.event").slice_steps(0, 100)) == n  # sub-task: robot motion level
        vision(s, 42, 0.85)
        engine.step()
        assert len(s.channel("system.event").slice_steps(0, 100)) == n + 1
    finally:
        engine.close()


def test_observation_threshold_follows_the_quiet_level():
    """11-08 apexio: after a sink job the still level at home rose to ~0.51, over the old absolute 0.5."""
    from apexio.trigger.engine import BASELINE_MIN

    s = Stream()
    engine = TriggerEngine(s, cooldown_s=0, observe_vision_margin=0.05)
    try:
        vision(s, 1, 0.9)
        engine.step()
        assert s.latest("system.event") is None  # no baseline yet: no wake
        for step in range(2, BASELINE_MIN + 2):
            vision(s, step, 0.51)
            engine.step()
        vision(s, BASELINE_MIN + 20, 0.54)
        engine.step()
        assert s.latest("system.event") is None  # within the margin
        vision(s, BASELINE_MIN + 40, 0.58)
        engine.step()
        assert s.latest("system.event").value.payload["signal"] == "vision"  # a person: over it
    finally:
        engine.close()


def test_observation_margin_grows_with_quiet_noise():
    """11-09 qwen run: quiet vision_error wandered 0.34-0.44, so p20 + 0.05 woke the cognition_sys2 on every 2-sigma
    spike."""
    from apexio.trigger.engine import BASELINE_MIN

    s = Stream()
    engine = TriggerEngine(s, cooldown_s=0, observe_vision_margin=0.05)
    try:
        for step in range(1, BASELINE_MIN + 1):
            vision(s, step, 0.35 + 0.10 * (step % 5) / 4)
            engine.step()  # 0.35..0.45, p50-p20 = 0.025
        vision(s, BASELINE_MIN + 20, 0.44)
        engine.step()
        assert s.latest("system.event") is None  # over p20 + 0.05, inside the noise
        vision(s, BASELINE_MIN + 40, 0.65)
        engine.step()
        assert s.latest("system.event").value.payload["signal"] == "vision"
    finally:
        engine.close()


def test_vision_threshold_follows_robot_motion_without_a_goal():
    """G2: without a goal only measured motion lifts vision_error; a sub-task keeps the fixed threshold even when still
    (replay: its tight quiet level woke the cognition_sys2 on noise every ~4 s after a finished move to home)."""
    from apexio.stream import ObsState
    from apexio.trigger.engine import BASELINE_MIN

    for with_goal in (False, True):
        s = Stream()
        if with_goal:
            goal(s)
        engine = TriggerEngine(s, cooldown_s=0, settle_s=0, vision_threshold=0.8, observe_vision_margin=0.05)
        try:
            for step in range(1, BASELINE_MIN + 21):  # the first 14 steps have no 1 s lookback
                s.put("obs.state", step, ObsState(np.zeros(3)))
                vision(s, step, 0.0)
            engine.step()
            s.put("obs.state", 130, ObsState(np.zeros(3)))
            vision(s, 130, 0.55)
            engine.step()
            n = len(s.channel("system.event").slice_steps(0, 1000))
            if with_goal:
                assert n == 0  # sub-task: under 0.8
                continue
            assert n and s.latest("system.event").value.payload["signal"] == "vision"  # still: 0.55 is a person
            for step in range(131, 150):
                s.put("obs.state", step, ObsState(np.full(3, float(step))))
                vision(s, step, 0.55)
            engine.step()
            assert len(s.channel("system.event").slice_steps(0, 1000)) == n  # moving: 0.55 is the robot
        finally:
            engine.close()


def test_wrench_noise_is_not_robot_motion():
    """G2: force / torque noise at rest (0.1-0.3 over 1 s) cleared the baseline again and again."""
    from apexio.stream import ObsState
    from apexio.trigger.engine import MOVE_LOOKBACK

    s = Stream()
    engine = TriggerEngine(s)
    try:
        s.put(
            "meta.policy_capabilities",
            0,
            {"motion_dims": [0, 1]},  # control's layout: a 2-D pose, then a 2-D wrench
        )
        s.put("obs.state", 0, ObsState(np.array([0.0, 0, 0, 0])))
        s.put("obs.state", MOVE_LOOKBACK, ObsState(np.array([0.0, 0, 0.3, -0.3])))
        assert not engine._moving(s.channel("obs.state").latest(), True)
        s.put("obs.state", 2 * MOVE_LOOKBACK, ObsState(np.array([0.1, 0, 0.3, -0.3])))
        assert engine._moving(s.channel("obs.state").latest(), False)
    finally:
        engine.close()


def test_a_visit_does_not_raise_the_baseline_for_the_next_one():
    """A G2 run: a dense run of visits filled the window, p80 followed them up and the next visit stayed under it."""
    from apexio.trigger.engine import BASELINE_MIN

    s = Stream()
    engine = TriggerEngine(s, cooldown_s=0, settle_s=0, observe_vision_margin=0.05)
    try:
        quiet(s, engine)
        for start in (BASELINE_MIN + 1, BASELINE_MIN + 201):
            for step in range(start, start + 100):
                vision(s, step, 0.6)
            vision(s, start + 100, 0.0)
            engine.step()
        changes = [
            e for e in s.channel("system.event").slice_steps(0, 1000) if e.value.payload.get("phase") == "change"
        ]  # onset and change land in one step: the change wins
        assert len(changes) == 2
    finally:
        engine.close()


def test_goal_change_drops_pending_prediction():
    s = Stream()
    goal(s)
    engine = TriggerEngine(s, cooldown_s=0)
    try:
        s.put("policy.output", 1, PolicyOutput(1, "g", 1, predicted_state=StateSequence((2,), np.zeros((1, 2)))))
        engine.step()
        goal(s, 2)
        s.put("policy.output", 2, PolicyOutput(2, "g", 2, realized_state=StateSequence((2,), np.ones((1, 2)))))
        engine.step()
        assert s.latest("system.event") is None
    finally:
        engine.close()


def test_task_start_chat_and_semantic_completion(env):
    decisions = iter(
        [
            Decision("set_goal", "wipe", "clean the table"),
            Decision("reply", message="still cleaning"),
            Decision("complete"),
        ]
    )
    cognition_sys2 = CognitionSys2Supervisor(env.s, lambda *_: next(decisions), {"wipe": "wipe the table"})

    def tick():
        cognition_sys2.step()
        if cognition_sys2.command:
            env.applier.handle(env.s.latest("control.command"))
        cognition_sys2.step()

    try:
        input_event(env.s)
        pump(tick, lambda: env.service.goal.text == "wipe the table" and cognition_sys2.command is None)
        task_id = cognition_sys2.task.id
        input_event(env.s, "how is it going?")
        pump(tick, lambda: len(cognition_sys2.history) == 2)
        assert cognition_sys2.task.id == task_id and cognition_sys2.task.status == "active"
        env.s.put("system.event", 2, Event("done-candidate", "review", 2, payload={"progress": 0.99}))
        pump(tick, lambda: cognition_sys2.task.status == "completed")
        assert env.service.mux.source == "hold"
        assert len([op for op, _ in env.calls if op == "set_goal"]) == 1
    finally:
        cognition_sys2.close()


def test_pending_change_survives_a_later_onset(env):
    sys2 = CognitionSys2Supervisor(env.s, lambda *_: Decision("reply"), {})
    sys2.task = TaskRecord("t", "tidy")

    def review(phase):
        return Event(phase, "review", 1, payload={"reason": "surprise", "phase": phase})

    try:
        sys2.on_event(review("onset"))
        sys2.on_event(review("change"))
        sys2.on_event(review("onset"))
        assert sys2.pending_review.id == "change"
        sys2.on_event(review("change"))
        assert sys2.pending_review.payload["phase"] == "change"
    finally:
        sys2.close()


def test_pause_cancels_slow_cognition_sys2_answer_without_waiting(env):
    release, entered = threading.Event(), threading.Event()

    def slow(*_):
        entered.set()
        release.wait(2)
        return Decision("set_goal", "wipe", "clean")

    cognition_sys2 = CognitionSys2Supervisor(env.s, slow, {"wipe": "wipe"})
    try:
        input_event(env.s)
        cognition_sys2.step()
        assert entered.wait(1)
        input_event(env.s, task_action="pause")
        cognition_sys2.step()
        assert env.s.latest("control.command").value.kind == "hold"
        env.applier.handle(env.s.latest("control.command"))
        cognition_sys2.step()
        release.set()
        pump(cognition_sys2.step, lambda: cognition_sys2.future is None)
        assert not any(op == "set_goal" for op, _ in env.calls)
    finally:
        release.set()
        cognition_sys2.close()


def test_operator_hold_invalidates_inflight_cognition_sys2_decision(env):
    release = threading.Event()
    cognition_sys2 = CognitionSys2Supervisor(
        env.s, lambda *_: (release.wait(2), Decision("set_goal", "wipe", "clean"))[1], {"wipe": "wipe"}
    )
    try:
        input_event(env.s)
        cognition_sys2.step()
        env.service.mux.select("hold", issuer="operator")
        release.set()
        pump(cognition_sys2.step, lambda: cognition_sys2.future is None)
        assert env.s.latest("control.command") is None
    finally:
        release.set()
        cognition_sys2.close()


def test_follow_up_works_while_held_without_surprise(env):
    decisions = iter([Decision("hold", task="wait then clean", review_after_s=0.001), Decision("reply")])
    cognition_sys2 = CognitionSys2Supervisor(env.s, lambda *_: next(decisions), {})
    try:
        input_event(env.s)
        pump(cognition_sys2.step, lambda: cognition_sys2.command is not None)
        env.applier.handle(env.s.latest("control.command"))
        cognition_sys2.step()
        pump(cognition_sys2.step, lambda: len(cognition_sys2.history) == 2)
        assert env.service.mux.source == "hold"
    finally:
        cognition_sys2.close()


def test_failed_model_and_unknown_skill_do_not_issue_commands(env):
    cognition_sys2 = CognitionSys2Supervisor(env.s, lambda *_: Decision("set_goal", "invented", "clean"), {})
    try:
        input_event(env.s)
        pump(cognition_sys2.step, lambda: cognition_sys2.errors == 1)
        assert env.s.latest("control.command") is None
        assert cognition_sys2.task is None
    finally:
        cognition_sys2.close()


def test_command_is_not_reexecuted_and_stale_goal_is_rejected(env):
    command = Command("one", "cognition_sys2", "set_goal", {"instruction": "wipe", "epoch": 0})
    item = Item(0, 0, time.time_ns(), command)
    env.applier.handle(item)
    env.applier.handle(item)
    assert len(env.calls) == 1
    env.applier.handle(Item(1, 0, time.time_ns(), Command("old", "cognition_sys2", "clear_goal", {"epoch": 0})))
    assert env.s.latest("control.report").value.status == "rejected"
    assert env.service.goal.text == "wipe"


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        '{"action":"teleport"}',
        '{"action":"reply","review_after_s":-1}',
        '{"action":"reply","review_after_s":NaN}',
        '{"action":"reply","task":true}',
        '{"action":"reply","objects":[]}',
    ],
)
def test_cognition_sys2_json_contract(raw):
    with pytest.raises((ValueError, TypeError)):
        parse_decision(raw)


@pytest.mark.parametrize(
    "raw", ['{"action":"continue"}', '```json\n{"action":"continue"}\n```', '```\n{"action":"continue"}```']
)
def test_cognition_sys2_json_accepts_code_fence(raw):
    assert parse_decision(raw) == Decision("continue")


def test_qwen_gate_asks_one_generic_question_about_a_frame_clip():
    calls, outputs = [], iter(["yes", "review"])

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=next(outputs)))]
        )

    gate = VisualWakeGate(SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    frames = [
        {"type": "text", "text": "Frame head, 0.0 s before the last frame"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9g="}},
    ]
    assert gate({"region": "the sink", "goal": None}, frames) == "yes"
    assert calls[0]["extra_body"]["structured_outputs"]["choice"] == ["yes", "no", "unsure"]
    assert calls[0]["max_tokens"] == 4
    user = calls[0]["messages"][1]["content"]
    assert json.loads(user[0]["text"]) == {"region": "the sink", "goal": None} and user[1:] == frames
    with pytest.raises(ValueError):
        gate({"region": "the sink", "goal": None}, frames)


def test_remote_cognition_sys2_trigger_control_closed_loop(env):
    """Separate mirrors communicate only via hub; no direct cognition_sys2/trigger imports."""

    from apexio.stream.transport import RemoteStream, StreamServer

    hub = StreamServer(env.s, "127.0.0.1", 0).start()
    url = f"ws://127.0.0.1:{hub.port}"
    br = RemoteStream(
        url, subscribe=["system.event", "control.report", "control.goal", "control.lane", "meta.*", "obs.image.*"]
    )
    tr = RemoteStream(url, subscribe=["control.goal", "control.lane", "meta.*", "policy.*", "obs.image.*"])
    decisions = iter([Decision("set_goal", "wipe", "clean the table"), Decision("complete")])
    observations = []

    def model(context, pictures):
        observations.append((context, pictures))
        return next(decisions)

    cognition_sys2 = CognitionSys2Supervisor(br, model, {"wipe": "wipe"})
    trigger = TriggerEngine(tr, lambda *_: "no", cooldown_s=0, watch_every_s=float("inf"))
    env.applier.start()

    def tick():
        trigger.step()
        cognition_sys2.step()

    try:
        pump(lambda: None, lambda: br.latest("control.lane") is not None and tr.latest("control.lane") is not None)
        env.s.put("obs.image.head", 0, ObsImage("head", make_jpeg(1)))
        pump(lambda: None, lambda: br.latest("obs.image.head") is not None)
        input_event(env.s)
        pump(tick, lambda: env.service.goal.text == "wipe" and cognition_sys2.command is None, timeout=5)
        pump(tick, lambda: getattr(getattr(tr.latest("control.goal"), "value", None), "text", None) == "wipe")
        surprise(env.s, env.service.goal.epoch)
        pump(tick, lambda: cognition_sys2.task.status == "completed", timeout=5)
        assert env.service.mux.source == "hold"
        assert len(observations) == 2 and observations[0][1]
        assert trigger.calls == 0  # a state deviation skips the gate
        assert all(x.value.issuer == "cognition_sys2" for x in env.s.channel("control.command").slice_steps(0, 100))
    finally:
        cognition_sys2.close()
        trigger.close()
        br.close()
        tr.close()
        hub.stop()


def test_task_keeps_operator_words_not_model_restatement():
    s = Stream()
    cognition_sys2 = CognitionSys2Supervisor(
        s, lambda *_: Decision("reply", task="Keep the tea room tidy (restated)"), {}
    )
    try:
        input_event(s, "x", utterance="keep the tea room tidy")
        pump(cognition_sys2.step, lambda: cognition_sys2.task is not None)
        assert cognition_sys2.task.text == "keep the tea room tidy"
    finally:
        cognition_sys2.close()


def test_queued_review_does_not_restart_completed_task(env):
    calls = []

    def model(*_):
        calls.append(1)
        return Decision("complete", task="clean")

    cognition_sys2 = CognitionSys2Supervisor(env.s, model, {})
    try:
        input_event(env.s)
        pump(cognition_sys2.step, lambda: cognition_sys2.command is not None)
        env.s.put("system.event", 1, Event("late-progress", "review", 1))
        env.applier.handle(env.s.latest("control.command"))
        cognition_sys2.step()
        assert cognition_sys2.task.status == "completed"
        assert cognition_sys2.pending_review is None and cognition_sys2.future is None and len(calls) == 1
    finally:
        cognition_sys2.close()


def test_snapshot_reads_latest_values_and_images():
    from apexio.stream import GoalRecord, LaneRecord
    from apexio.stream.snapshot import control_key, extract_clip, latest_images, latest_value

    s = Stream()
    assert latest_value(s, "control.goal") is None and latest_images(s) == []
    s.put("meta.session", 0, {"id": 7})
    s.put("control.goal", 0, GoalRecord(3, "g", "wipe"))
    s.put("control.lane", 0, LaneRecord("hold", issuer="cognition_sys2", cmd_id="c1"))
    assert control_key(s) == (7, 3, "hold", "cognition_sys2", "c1")
    s.put("obs.image.wrist", 4, ObsImage("wrist", b"\xff\xd8", (1, 1, 3)), timestamp_ns=1_000_000_000)
    s.put("obs.image.head", 5, ObsImage("head", b"\xff\xd8", (1, 1, 3)), timestamp_ns=2_000_000_000)
    assert [p["text"] for p in latest_images(s)[::2]] == ["Camera head", "Camera wrist"]  # no measured state: no age
    s.put("obs.state", 6, None, timestamp_ns=2_500_000_000)
    parts = latest_images(s)
    assert [p["text"] for p in parts[::2]] == ["Camera head, 0.5 s old", "Camera wrist, 1.5 s old"]
    assert parts[1]["image_url"]["url"] == "data:image/jpeg;base64,/9g="
    for k in range(10, 16):
        s.put("obs.image.head", k, ObsImage("head", b"\xff\xd8", (1, 1, 3)), timestamp_ns=k * 10**9)
    parts = extract_clip(s, "obs.image.head", 11 * 10**9, n=3)  # 5 frames since 11 s: first, middle, last
    assert [p["text"] for p in parts[::2]] == [f"Frame head, {a:.1f} s before the last frame" for a in (4, 2, 0)]


def test_event_keyframes_replace_the_head_frame_and_keep_the_latest_wrist():
    s, seen, t = Stream(), [], time.time_ns()
    for k in range(101):  # head every 0.1 s over 10 s
        s.put("obs.image.head", k, ObsImage("head", make_jpeg(k)), timestamp_ns=t - (100 - k) * 10**8)
    s.put("obs.image.wrist", 100, ObsImage("wrist", make_jpeg(99)), timestamp_ns=t)
    cognition_sys2 = CognitionSys2Supervisor(s, lambda c, p: seen.append((c, p)) or Decision("reply", task="clean"), {})
    try:
        input_event(s)
        pump(cognition_sys2.step, lambda: seen and cognition_sys2.future is None and cognition_sys2.task)
        s.put(
            "system.event",
            1,
            Event(
                "change",
                "review",
                1,
                payload={
                    "reason": "surprise",
                    "signal": "vision",
                    "phase": "change",
                    "keyframes": {"head": [t - 8 * 10**9, t - 4 * 10**9, t]},
                },
            ),
        )
        pump(cognition_sys2.step, lambda: len(seen) == 2)
        context, pictures = seen[1]
        texts = [p["text"] for p in pictures if p["type"] == "text"]
        assert texts[:4] == [f"Frame head, {a:.1f} s before the last frame" for a in (8, 4, 0)] + ["Camera wrist"]
        assert "keyframes" not in context["event"]["facts"]
    finally:
        cognition_sys2.close()


def test_trigger_uses_only_the_signals_the_policy_predicts():
    from apexio.stream import GoalRecord, LaneRecord

    s = Stream()
    s.put("control.goal", 0, GoalRecord(1, "g", "clean"))
    s.put("control.lane", 0, LaneRecord("policy"))
    s.put("meta.policy_capabilities", 0, {"signals": ["progress"]})  # no world rollout, no vision prediction
    engine = TriggerEngine(s, None, cooldown_s=0)
    try:
        engine.step()
        assert s.latest("meta.trigger_config").value["signals"] == ["progress"]
        surprise(s)
        vision(s, 14, 0.95)
        engine.step()
        assert s.latest("system.event") is None and not s.has("trigger.signal")
        s.put("meta.policy_capabilities", 1, {"signals": ["progress", "state", "vision"]})
        surprise(s, step=20)
        engine.step()
        assert s.latest("trigger.signal").value.get("state_error") == pytest.approx(np.sqrt(200))
    finally:
        engine.close()
