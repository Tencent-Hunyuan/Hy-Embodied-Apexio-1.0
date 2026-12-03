"""Ordered task/control and delayed-observation scenarios, with deterministic futures.

Cognition-Sys2 gateway (docs/protocols/cognition_sys2_gateway.md): an external Cognition-Sys2 decides the wakes over a
WebSocket."""

import time
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import goal, input_event, make_jpeg, quiet, surprise, vision

from apexio.cognition_sys2.decider import Decision
from apexio.cognition_sys2.supervisor import CognitionSys2Supervisor
from apexio.stream import (
    Command,
    Event,
    GoalRecord,
    Item,
    ObsImage,
    PolicyOutput,
    Report,
    StateSequence,
    Stream,
    TaskRecord,
)
from apexio.trigger.engine import TriggerEngine
from apexio.trigger.signals import DiscrepancyTracker


class ManualPool:
    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args):
        future = Future()
        self.jobs.append((future, fn, args))
        return future

    def finish(self, result=None, error=None):
        future, fn, args = self.jobs.pop(0)
        if error:
            future.set_exception(error)
        else:
            future.set_result(result if result is not None else fn(*args))

    def shutdown(self, **_):
        pass


@pytest.fixture
def cognition_sys2(env):
    cognition_sys2 = CognitionSys2Supervisor(env.s, lambda *_: Decision("reply"), {"wipe": "wipe", "home": "home"})
    cognition_sys2.pool.shutdown()
    cognition_sys2.pool = ManualPool()
    yield cognition_sys2
    cognition_sys2.close()


def active(cognition_sys2):
    cognition_sys2.task = TaskRecord("mission", "clean then return home", phase="executing")
    cognition_sys2.publish_task()
    goal(cognition_sys2.stream, epoch=0)


def ack(env, cognition_sys2):
    env.applier.handle(env.s.latest("control.command"))
    cognition_sys2.step()


def test_chat_arriving_during_new_task_does_not_lose_task(env, cognition_sys2):
    input_event(env.s, "clean the table")
    cognition_sys2.step()
    input_event(env.s, "hello")
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("set_goal", "wipe", "clean the table"))
    cognition_sys2.step()
    assert cognition_sys2.task and cognition_sys2.task.text == "clean the table"
    ack(env, cognition_sys2)
    cognition_sys2.pool.finish(Decision("reply", message="hello"))
    cognition_sys2.step()
    assert cognition_sys2.task.status == "active" and env.service.goal.text == "wipe"


@pytest.mark.parametrize("status", ["cancelled", "completed", "failed"])
def test_resume_does_not_restart_terminal_task(env, cognition_sys2, status):
    active(cognition_sys2)
    cognition_sys2.publish_task(status=status)
    input_event(env.s, task_action="resume", task_id="mission")
    cognition_sys2.step()
    assert env.s.latest("control.command") is None
    assert cognition_sys2.task.status == status


def test_old_task_button_does_not_pause_replacement_task(env, cognition_sys2):
    active(cognition_sys2)
    input_event(env.s, task_action="pause", task_id="older-task")
    cognition_sys2.step()
    assert env.s.latest("control.command") is None and cognition_sys2.task.status == "active"


def test_a_restarted_cognition_sys2_takes_over_the_running_task(env, cognition_sys2):
    active(cognition_sys2)  # a task and its running sub-task on the stream, then the process goes away
    cognition_sys2.close()
    successor = CognitionSys2Supervisor(env.s, lambda *_: Decision("reply"), {"wipe": "wipe", "home": "home"})
    successor.pool.shutdown()
    successor.pool = ManualPool()
    try:
        env.s.put("system.event", 1, Event("progress", "review", 1))
        successor.step()
        assert successor.task is not None and successor.task.id == "mission"
        assert successor.pool.jobs  # the completion candidate is asked about, not dropped
        env.s.put("control.goal", 2, GoalRecord(1, "g2", None))  # no sub-task running: nothing to take over
        fresh = CognitionSys2Supervisor(env.s, lambda *_: Decision("reply"), {"wipe": "wipe"})
        env.s.put("system.event", 3, Event("progress2", "review", 3))
        fresh.on_event(env.s.latest("system.event").value)
        assert fresh.task is None
        fresh.close()
    finally:
        successor.close()


def test_completion_is_confirmed_only_after_successful_hold(env, cognition_sys2):
    active(cognition_sys2)
    env.s.put("system.event", 1, Event("progress", "review", 1))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("complete"))
    cognition_sys2.step()
    assert cognition_sys2.task.status == "active"
    ack(env, cognition_sys2)
    assert cognition_sys2.task.status == "completed" and env.service.mux.source == "hold"
    assert env.s.latest("control.command").value.kind == "clear_goal"  # a final state leaves no goal
    ack(env, cognition_sys2)
    assert env.service.goal.text is None and env.service.mux.source == "hold"
    assert cognition_sys2.task.status == "completed" and cognition_sys2.command is None


def test_cancel_clears_goal_and_next_identical_request_starts_new_mission(env, cognition_sys2):
    input_event(env.s, "clean")
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("set_goal", "wipe", "clean"))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    input_event(env.s, task_action="cancel")
    cognition_sys2.step()
    ack(env, cognition_sys2)
    assert cognition_sys2.task.status == "cancelled" and env.s.latest("control.command").value.kind == "clear_goal"
    ack(env, cognition_sys2)
    assert env.service.goal.text is None
    input_event(env.s, "clean")
    cognition_sys2.step()
    context = cognition_sys2.pool.jobs[-1][2][0]
    assert context["subtask"]["text"] is None  # the model sees "no goal"
    assert context["task"] is None and context["last_task"]["status"] == "cancelled"  # a finished task is history only
    cognition_sys2.pool.finish(Decision("set_goal", "wipe", "clean"))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    assert cognition_sys2.task.status == "active" and env.service.goal.text == "wipe"


def test_cognition_sys2_attaches_reference_image_of_current_skill_only(env, cognition_sys2):
    import base64

    env.s.put("meta.skills.done_images", 0, {"wipe": b"wipe-jpeg", "home": b"home-jpeg"})
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("system.event", 1, Event("look", "review", 1))
    cognition_sys2.step()
    urls = [p["image_url"]["url"] for p in cognition_sys2.pool.jobs[0][2][1] if p["type"] == "image_url"]
    assert urls == ["data:image/jpeg;base64," + base64.b64encode(b"wipe-jpeg").decode()]


def test_spoken_input_goes_to_model_as_audio_not_json(env, cognition_sys2):
    env.s.put(
        "system.event",
        1,
        Event(
            "v",
            "user_input",
            1,
            payload={"utterance": "", "audio": "QUFBQQ==", "mime": "audio/webm"},
            text="[user_input] Operator spoke: see the attached audio",
        ),
    )
    cognition_sys2.step()
    context, parts = cognition_sys2.pool.jobs[0][2]
    assert context["event"]["facts"] == {"utterance": ""}
    assert parts[-1] == {
        "type": "input_audio",
        "input_audio": {"data": "data:audio/webm;base64,QUFBQQ==", "format": "webm"},
    }


def test_omni_cognition_sys2_is_called_streaming_and_text_only():
    from apexio.cognition_sys2.oneshot import OneShotDecider

    seen = {}

    def create(**kw):
        seen.update(kw)
        text = '{"action": "hold", "message": "ok"}'
        return iter(
            [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text[:9]), finish_reason=None)]),
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=text[9:]), finish_reason="stop")]
                ),
                SimpleNamespace(choices=[]),
            ]
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert OneShotDecider(client, model="qwen3.8-omni-flash")({}, []) == Decision("hold", message="ok")
    assert seen["stream"] is True and seen["modalities"] == ["text"] and seen["extra_body"]["enable_thinking"] is False


def test_review_cannot_complete_or_switch_before_navigation_arrives(env, cognition_sys2):
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("obs.state", 1, ObsState(np.zeros(3)))
    for decision in (Decision("complete"), Decision("set_goal", "home")):
        env.s.put("system.event", 1, Event("look", "review", 1))
        cognition_sys2.step()
        assert cognition_sys2.pool.jobs[0][2][0]["arrival"]["reached"] is False
        cognition_sys2.pool.finish(decision)
        cognition_sys2.step()
        assert env.s.latest("control.command").value.kind == "release" and cognition_sys2.task.status == "active"
        ack(env, cognition_sys2)
    env.s.put("obs.state", 2, ObsState(np.array([0.9, 0.1, 0.2])))  # inside the tolerance
    cognition_sys2.step()
    ack(env, cognition_sys2)  # arrival finishes at once
    cognition_sys2.pool.finish(Decision("complete"))
    cognition_sys2.step()
    assert env.s.latest("control.command").value.kind == "finish"
    ack(env, cognition_sys2)
    assert cognition_sys2.task.status == "completed"


def test_arrival_holds_navigation_immediately_and_release_is_ignored(env, cognition_sys2):
    """Arrival stop: finish (end pose, then hold) on entering the arrival tolerance."""
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("obs.state", 1, ObsState(np.zeros(3)))
    cognition_sys2.step()
    assert env.s.latest("control.command") is None  # not arrived: no intervention
    env.s.put("obs.state", 2, ObsState(np.array([0.9, 0.1, 0.1])))
    cognition_sys2.step()
    hold = env.s.latest("control.command").value
    assert (
        hold.kind == "finish" and hold.args == {"skill_id": "wipe"} and cognition_sys2.pool.jobs == []
    )  # stop first, do not wait for the model
    ack(env, cognition_sys2)
    assert env.service.mux.source == "hold"
    assert cognition_sys2.pool.jobs[0][2][0]["event"]["facts"]["reason"] == "arrived"
    cognition_sys2.pool.finish(Decision("resume"))
    cognition_sys2.step()
    assert (
        env.s.latest("control.command").value.id == hold.id and env.service.mux.source == "hold"
    )  # the release is ignored
    assert cognition_sys2.pool.jobs == []  # already an arrived review: no further question
    env.s.put("system.event", 3, Event("look", "review", 3))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("set_goal", "home"))
    cognition_sys2.step()
    assert (
        env.s.latest("control.command").value.kind == "finish"
    )  # switching skills first goes to the current skill's end pose
    ack(env, cognition_sys2)
    assert env.s.latest("control.command").value.kind == "set_goal"  # the next skill as usual


def test_switching_skill_after_progress_hold_goes_through_end_pose(env, cognition_sys2):
    """10-10 live: progress hold stopped past the sink, the cognition_sys2 chose the next skill, and the overshoot
    stayed."""
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("obs.state", 1, ObsState(np.array([1.2, 0.0, 0.0])))  # inside tolerance, but past the target
    env.s.put("system.event", 1, Event("done", "review", 1, payload={"reason": "progress"}))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    cognition_sys2.pool.finish(Decision("set_goal", "home"))
    cognition_sys2.step()
    cmd = env.s.latest("control.command").value
    assert (cmd.kind, cmd.args) == ("finish", {"skill_id": "wipe"})
    ack(env, cognition_sys2)
    cmd = env.s.latest("control.command").value
    assert (cmd.kind, cmd.args["skill_id"]) == ("set_goal", "home")


def test_release_after_hold_at_arrival_asks_for_next_step(env, cognition_sys2):
    """Another review landed first at arrival; ignored release must still lead to a next-step decision."""
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.service.mux.select("hold", issuer="cognition_sys2")
    env.s.put("obs.state", 1, ObsState(np.array([1.0, 0.0, 0.0])))
    env.s.put("system.event", 1, Event("done", "review", 1, payload={"reason": "surprise", "held": True}))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("resume"))
    cognition_sys2.step()
    assert env.s.latest("control.command") is None  # the release is not run
    assert cognition_sys2.pool.jobs[0][2][0]["event"]["facts"]["reason"] == "arrived"
    cognition_sys2.pool.finish(Decision("resume"))
    cognition_sys2.step()
    assert (
        env.s.latest("control.command") is None and cognition_sys2.pool.jobs == []
    )  # insisting on release does not loop


def test_progress_candidate_during_navigation_is_ignored(env, cognition_sys2):
    """G2: navigation progress crossed 0.85 ~6 s before arrival; each cost a hold, a model call and a follow-up."""
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("obs.state", 1, ObsState(np.array([0.4, 0.0, 0.0])))  # 0.6 m short: arrival not reached
    env.s.put("system.event", 1, Event("done", "review", 1, payload={"reason": "progress"}))
    cognition_sys2.step()
    assert env.s.latest("control.command") is None and cognition_sys2.pool.jobs == []


def test_operator_release_after_arrival_is_not_overridden(env, cognition_sys2):
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("obs.state", 1, ObsState(np.array([1.0, 0.0, 0.0])))
    env.service.mux.select("policy", issuer="operator")
    cognition_sys2.step()
    assert env.s.latest("control.command") is None


def test_choosing_next_skill_shows_all_manipulation_references(env, cognition_sys2):
    import base64

    env.s.put("meta.skills.done_images", 0, {"wipe": b"wipe-jpeg", "home": b"home-jpeg", "cup": b"cup-jpeg"})
    env.s.put(
        "meta.skills.arrivals",
        0,
        {"home": {"target": [0, 0, 0], "tolerance": 0.3, "rotation_tolerance": 0.3, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(2, None, None))
    env.s.put("system.event", 1, Event("look", "review", 1))
    cognition_sys2.step()
    urls = [p["image_url"]["url"] for p in cognition_sys2.pool.jobs[0][2][1] if p["type"] == "image_url"]

    def b64(b):
        return "data:image/jpeg;base64," + base64.b64encode(b).decode()

    assert sorted(urls) == sorted([b64(b"wipe-jpeg"), b64(b"cup-jpeg")])  # no navigation reference images


def test_set_goal_without_skill_still_accepts_the_mission(env, cognition_sys2):
    input_event(env.s, "keep the tea room tidy")
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("set_goal", "", "keep the tea room tidy"))
    cognition_sys2.step()
    assert (
        cognition_sys2.task.text == "keep the tea room tidy"
        and env.s.latest("control.command") is None
        and cognition_sys2.errors == 0
    )


def test_release_without_goal_asks_again_once(env, cognition_sys2):
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(2, None, None))
    env.s.put("system.event", 1, Event("look", "review", 1))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("resume"))
    cognition_sys2.step()
    assert env.s.latest("control.command") is None
    assert cognition_sys2.pool.jobs[0][2][0]["event"]["facts"]["reason"] == "no_goal"
    cognition_sys2.pool.finish(Decision("resume"))
    cognition_sys2.step()
    assert env.s.latest("control.command") is None and cognition_sys2.pool.jobs == []


def test_resume_after_progress_candidate_schedules_follow_up(env, cognition_sys2):
    active(cognition_sys2)
    env.s.put("system.event", 1, Event("done", "review", 1, payload={"reason": "progress"}))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    cognition_sys2.pool.finish(Decision("resume"))
    cognition_sys2.step()
    assert env.s.latest("control.command").value.kind == "release" and cognition_sys2.review_due > 0


def test_observation_follow_up_lasts_while_the_model_asks_and_stops_at_zero(env, cognition_sys2):
    """No sub-task: a slow departure raises no trigger event, so the model's review_after_s keeps looking until 0."""
    cognition_sys2.task = TaskRecord("mission", "keep the room tidy", phase="observing")
    cognition_sys2.publish_task()
    env.s.put("system.event", 1, Event("look", "review", 1))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("continue", review_after_s=20))
    cognition_sys2.step()
    assert cognition_sys2.review_due > 0
    cognition_sys2.review_due = 1e-9
    cognition_sys2.step()  # due: the follow_up look
    assert cognition_sys2.pool.jobs[0][2][0]["event"]["facts"]["reason"] == "follow_up"
    cognition_sys2.pool.finish(Decision("continue"))
    cognition_sys2.step()
    assert cognition_sys2.review_due == 0 and cognition_sys2.pool.jobs == []


def test_periodic_mode_looks_on_a_clock_ignores_model_timers_and_keeps_events_first(env, cognition_sys2, caplog):
    caplog.set_level("INFO")
    cognition_sys2.period_s = 60
    active(cognition_sys2)
    cognition_sys2.step()
    assert cognition_sys2.pool.jobs[0][2][0]["event"]["facts"]["reason"] == "tick"
    assert any(getattr(r, "wake", None) == "tick" for r in caplog.records)
    cognition_sys2.pool.finish(Decision("continue", review_after_s=5))
    cognition_sys2.step()
    assert cognition_sys2.review_due == 0 and cognition_sys2.pool.jobs == []  # next tick is 60 s away
    cognition_sys2.next_tick = 0
    env.s.put("system.event", 1, Event("arr", "review", 1, payload={"reason": "arrived"}))
    cognition_sys2.step()
    assert cognition_sys2.pool.jobs[0][2][0]["event"]["facts"]["reason"] == "arrived"


def test_navigation_already_at_destination_is_not_rerun(env, cognition_sys2):
    """Its start pose is the far end; running it would drive the robot back first."""
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    env.s.put("obs.state", 1, ObsState(np.array([1.0, 0.0, 0.0])))
    input_event(env.s, "put the cup away")
    cognition_sys2.step()
    assert cognition_sys2.pool.jobs[0][2][0]["already_at"] == ["wipe"]
    cognition_sys2.pool.finish(Decision("set_goal", "wipe", "put the cup away"))
    cognition_sys2.step()
    assert env.s.latest("control.command") is None
    assert cognition_sys2.pool.jobs[0][2][0]["event"]["facts"]["reason"] == "already_at"
    cognition_sys2.pool.finish(Decision("set_goal", "home"))
    cognition_sys2.step()
    assert env.s.latest("control.command").value.args["skill_id"] == "home"


def test_user_can_switch_skill_before_navigation_arrives(env, cognition_sys2):
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("obs.state", 1, ObsState(np.zeros(3)))
    input_event(env.s, "go home instead")
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("set_goal", "home", "go home"))
    cognition_sys2.step()
    assert (
        env.s.latest("control.command").value.kind == "set_goal"
        and env.s.latest("control.command").value.args["skill_id"] == "home"
    )


def test_navigation_that_stops_moving_wakes_the_model_as_stuck(env, cognition_sys2, monkeypatch):
    from apexio.cognition_sys2 import supervisor as session
    from apexio.stream import ObsState

    monkeypatch.setattr(session, "STUCK_S", 0.0)
    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("obs.state", 1, ObsState(np.zeros(3)))
    cognition_sys2.step()  # first frame: the pose is noted
    env.s.put("obs.state", 2, ObsState(np.array([0.1, 0.0, 0.0])))
    cognition_sys2.step()  # it moved: the timer restarts
    assert cognition_sys2.pool.jobs == []
    env.s.put("obs.state", 3, ObsState(np.array([0.1, 0.0, 0.0])))
    cognition_sys2.step()  # not arrived and not moving
    facts = cognition_sys2.pool.jobs[0][2][0]["event"]["facts"]
    assert facts["reason"] == "stuck" and facts["reached"] is False and env.s.latest("control.command") is None
    cognition_sys2.pool.finish(Decision("idle", message="blocked"))
    cognition_sys2.step()
    assert (
        env.s.latest("control.command").value.kind == "hold"
    )  # stops in place; not turned into "not yet arrived, continuing" (release) again


def test_release_while_policy_runs_sends_no_command(env, cognition_sys2):
    active(cognition_sys2)
    env.s.put("system.event", 1, Event("look", "review", 1))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("resume", review_after_s=5))
    cognition_sys2.step()
    assert env.s.latest("control.command") is None and cognition_sys2.review_due > 0


def test_idle_ends_subtask_but_keeps_standing_mission(env, cognition_sys2):
    input_event(env.s, "keep the room tidy")
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("set_goal", "wipe", "keep the room tidy"))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    env.s.put("system.event", 1, Event("look", "review", 1))
    cognition_sys2.step()
    context = cognition_sys2.pool.jobs[0][2][0]
    assert context["current_skill"]["id"] == "wipe" and context["episode_log"][0]["skill"] == "wipe"
    cognition_sys2.pool.finish(Decision("idle", message="done here"))
    cognition_sys2.step()
    assert env.s.latest("control.command").value.kind == "finish"
    ack(env, cognition_sys2)
    assert cognition_sys2.task.status == "active" and cognition_sys2.task.phase == "observing"
    assert env.s.latest("control.command").value.kind == "clear_goal"
    ack(env, cognition_sys2)
    assert env.service.goal.text is None and env.service.mux.source == "hold"
    env.s.put("system.event", 2, Event("look-again", "review", 2))
    cognition_sys2.step()  # the task stays, observing goes on
    context = cognition_sys2.pool.jobs[0][2][0]
    assert context["task"]["status"] == "active" and "current_skill" not in context
    assert context["episode_log"] == []  # back to observing: the next round logs afresh
    assert context["recent"][-1]["outcome"] == "ok"  # the report of idle's finish


def test_review_cannot_idle_away_unfinished_navigation(env, cognition_sys2):
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("obs.state", 1, ObsState(np.zeros(3)))
    env.s.put("system.event", 1, Event("look", "review", 1))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("idle"))
    cognition_sys2.step()
    assert env.s.latest("control.command").value.kind == "release"


@pytest.mark.parametrize("action", ["idle", "complete"])
def test_user_stop_during_navigation_stops_in_place(env, cognition_sys2, action):
    """finish would drive on to the destination's end pose; an unarrived navigation just holds."""
    from apexio.stream import ObsState

    env.s.put(
        "meta.skills.arrivals",
        0,
        {"wipe": {"target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35, "slice": [0, 3]}},
    )
    active(cognition_sys2)
    env.s.put("control.goal", 0, GoalRecord(1, "g", "wipe"))
    env.s.put("obs.state", 1, ObsState(np.zeros(3)))
    input_event(env.s, "stop, no need to go")
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision(action))
    cognition_sys2.step()
    assert env.s.latest("control.command").value.kind == "hold"
    env.s.put("obs.state", 2, ObsState(np.array([1.0, 0.0, 0.0])))  # arrived: finish settles the end pose
    cognition_sys2.command = None
    cognition_sys2.finish("observing")  # what an idle decision passes (_act)
    assert env.s.latest("control.command").value.kind == "finish"


def test_completion_hold_rejection_does_not_claim_success(env, cognition_sys2):
    active(cognition_sys2)
    env.service.mux.select("hold", issuer="operator")
    env.s.put("system.event", 1, Event("progress", "review", 1))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("complete"))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    assert cognition_sys2.task.status == "paused" and cognition_sys2.task.status != "completed"


def test_completion_candidate_holds_before_the_model_is_asked(env, cognition_sys2):
    active(cognition_sys2)
    env.s.put("system.event", 1, Event("done", "review", 1, payload={"reason": "progress", "progress": 0.9}))
    cognition_sys2.step()
    hold = env.s.latest("control.command").value
    # stop first, do not wait for the LLM
    assert hold.kind == "hold" and hold.issuer == "cognition_sys2" and cognition_sys2.pool.jobs == []
    ack(env, cognition_sys2)
    assert env.service.mux.source == "hold" and cognition_sys2.task.status == "active"
    context = cognition_sys2.pool.jobs[0][2][0]
    assert context["event"]["facts"]["held"] is True and context["control"]["source"] == "hold"
    cognition_sys2.pool.finish(Decision("resume"))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    assert env.service.mux.source == "policy" and cognition_sys2.task.status == "active"


def test_next_skill_after_completion_hold_resumes_policy(env, cognition_sys2):
    active(cognition_sys2)
    env.s.put("system.event", 1, Event("done", "review", 1, payload={"reason": "progress"}))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    cognition_sys2.pool.finish(Decision("set_goal", "home"))
    cognition_sys2.step()
    ack(env, cognition_sys2)  # set_goal ok -> the cognition_sys2 releases its own hold
    assert env.s.latest("control.command").value.kind == "release"
    ack(env, cognition_sys2)
    assert env.service.goal.text == "home" and env.service.mux.source == "policy"


@pytest.mark.parametrize("reason,operator_hold", [("surprise", False), ("progress", True)])
def test_no_automatic_hold_for_surprise_or_when_already_held(env, cognition_sys2, reason, operator_hold):
    active(cognition_sys2)
    if operator_hold:
        env.service.mux.select("hold", issuer="operator")
    before = env.s.latest("control.command")
    env.s.put("system.event", 1, Event("r", "review", 1, payload={"reason": reason}))
    cognition_sys2.step()
    assert env.s.latest("control.command") is before and len(cognition_sys2.pool.jobs) == 1
    assert "held" not in cognition_sys2.pool.jobs[0][2][0]["event"]["facts"]


def test_two_skill_mission_and_wait_then_resume(env, cognition_sys2):
    active(cognition_sys2)
    env.s.put("system.event", 1, Event("blocked", "review", 1))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("hold", review_after_s=1))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    assert cognition_sys2.task.status == "active" and cognition_sys2.task.phase == "waiting"
    # A follow-up sees the obstacle gone and selects the next skill, not mission completion.
    env.s.put("system.event", 2, Event("clear", "review", 2))
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("set_goal", "home"))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    assert cognition_sys2.command  # own hold is explicitly released after set_goal acknowledgement
    ack(env, cognition_sys2)
    assert cognition_sys2.task.status == "active" and env.service.goal.text == "home"
    assert env.service.mux.source == "policy"


def test_pause_then_resume_waits_for_pause_report(env, cognition_sys2):
    active(cognition_sys2)
    input_event(env.s, task_action="pause")
    cognition_sys2.step()
    pause = env.s.latest("control.command")
    input_event(env.s, task_action="resume")
    cognition_sys2.step()
    assert env.s.latest("control.command") == pause
    env.applier.handle(pause)
    cognition_sys2.step()
    assert env.s.latest("control.command").value.kind == "release"
    ack(env, cognition_sys2)
    assert cognition_sys2.task.status == "active"


def test_duplicate_and_unrelated_reports_do_not_reissue_actions(env, cognition_sys2):
    active(cognition_sys2)
    input_event(env.s, task_action="pause")
    cognition_sys2.step()
    cmd = env.s.latest("control.command").value
    env.s.put("control.report", 0, Report("unrelated", "ok"))
    cognition_sys2.step()
    assert cognition_sys2.command and cognition_sys2.task.status == "active"
    ack(env, cognition_sys2)
    env.s.put("control.report", 0, Report(cmd.id, "ok"))
    cognition_sys2.step()
    assert cognition_sys2.task.status == "paused" and cognition_sys2.command is None


def test_command_timeout_then_late_report_stays_paused(env, cognition_sys2, monkeypatch):
    active(cognition_sys2)
    input_event(env.s, task_action="pause")
    cognition_sys2.step()
    cmd = env.s.latest("control.command").value
    deadline = cognition_sys2.command.deadline
    import apexio.cognition_sys2.supervisor as module

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: deadline + 1))
    cognition_sys2.step()
    env.s.put("control.report", 0, Report(cmd.id, "ok"))
    cognition_sys2.step()
    assert cognition_sys2.task.status == "paused" and "timed out" in cognition_sys2.task.reason
    assert cognition_sys2.command is None


def test_model_failure_has_no_commands_and_next_input_still_works(env, cognition_sys2):
    input_event(env.s)
    cognition_sys2.step()
    cognition_sys2.pool.finish(error=TimeoutError())
    cognition_sys2.step()
    assert env.s.latest("control.command") is None and cognition_sys2.errors == 1
    input_event(env.s)
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision("set_goal", "wipe", "clean"))
    cognition_sys2.step()
    ack(env, cognition_sys2)
    assert env.service.goal.text == "wipe"


def test_model_error_reviews_again_after_10s(env, cognition_sys2, monkeypatch):
    import apexio.cognition_sys2.supervisor as module

    now = [1000.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    input_event(env.s)
    cognition_sys2.step()
    cognition_sys2.pool.finish(error=TimeoutError())
    cognition_sys2.step()
    assert cognition_sys2.errors == 1 and cognition_sys2.future is None and cognition_sys2.pending_review is None
    now[0] = 1009.9
    cognition_sys2.step()
    assert cognition_sys2.future is None
    now[0] = 1010
    cognition_sys2.step()
    assert cognition_sys2.future is not None
    assert cognition_sys2.future[3].kind == "review" and cognition_sys2.future[3].payload["reason"] == "follow_up"


def test_gate_busy_does_not_swallow_completion(env):
    goal(env.s)
    engine = TriggerEngine(env.s, lambda *_: "no", cooldown_s=0, progress_warmup_steps=0)
    engine.pool.shutdown()
    engine.pool = ManualPool()
    try:
        env.s.put("obs.image.head", 1, ObsImage("head", make_jpeg(1)))
        engine.step()  # cadence check in flight
        env.s.put("policy.output", 3, PolicyOutput(3, "g", 1, progress=0.3))
        engine.step()
        env.s.put("policy.output", 4, PolicyOutput(4, "g", 1, progress=0.99))
        engine.step()
        assert env.s.latest("system.event").value.payload["reason"] == "progress"
        assert engine.pending is not None
    finally:
        engine.close()


def test_candidate_during_cooldown_is_not_silently_lost(env, monkeypatch):
    goal(env.s)
    import apexio.trigger.engine as module

    now = [10.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    engine = TriggerEngine(env.s, cooldown_s=2)
    try:
        surprise(env.s)
        engine.step()
        first = env.s.latest("system.event").value.id
        now[0] = 11
        surprise(env.s, step=5)
        engine.step()
        now[0] = 13
        engine.step()
        assert env.s.latest("system.event").value.id != first
    finally:
        engine.close()


def test_late_rollout_can_pair_with_already_received_realized_state():
    signals = DiscrepancyTracker()
    signals.ingest(Item(0, 2, 0, PolicyOutput(2, "g", 1, realized_state=StateSequence((2,), np.ones((1, 2))))))
    out = signals.ingest(Item(1, 1, 1, PolicyOutput(1, "g", 1, predicted_state=StateSequence((2,), np.zeros((1, 2))))))
    assert out["state_error"] == pytest.approx(np.sqrt(2))


def test_command_id_reuse_with_different_content_is_rejected(env):
    a = Command("same", "cognition_sys2", "set_goal", {"instruction": "wipe"})
    b = replace(a, args={"instruction": "home"})

    env.applier.handle(Item(0, 0, time.time_ns(), a))
    env.applier.handle(Item(1, 0, time.time_ns(), b))
    assert env.s.latest("control.report").value.status == "rejected"
    assert env.service.goal.text == "wipe"


def test_backend_negative_ack_does_not_publish_new_goal(env):
    env.service.wrap_transport_handler(lambda *_: {"ok": False, "error": "goal refused"})

    env.applier.handle(
        Item(0, 0, time.time_ns(), Command("refuse", "cognition_sys2", "set_goal", {"instruction": "wipe"}))
    )
    assert env.s.latest("control.report").value.status == "rejected"
    assert env.service.goal.text is None


@pytest.mark.parametrize("status", ["cancelled", "completed", "failed"])
def test_pause_does_not_make_terminal_task_resumable(env, cognition_sys2, status):
    active(cognition_sys2)
    cognition_sys2.publish_task(status=status)
    input_event(env.s, task_action="pause")
    cognition_sys2.step()
    input_event(env.s, task_action="resume")
    cognition_sys2.step()
    assert env.s.latest("control.command") is None and cognition_sys2.task.status == status


@pytest.mark.parametrize("action", ["set_goal", "resume", "complete"])
def test_model_cannot_revive_terminal_task_without_new_mission(env, cognition_sys2, action):
    active(cognition_sys2)
    cognition_sys2.publish_task(status="completed")
    input_event(env.s, "hello")
    cognition_sys2.step()
    cognition_sys2.pool.finish(Decision(action, skill="wipe"))
    cognition_sys2.step()
    assert env.s.latest("control.command") is None and cognition_sys2.task.status == "completed"


@pytest.mark.parametrize("seed", range(8))
def test_random_task_control_sequences_preserve_ownership_and_terminality(env, cognition_sys2, seed):
    """200 reproducible interleavings per seed, including late jobs and reports."""
    import random

    rng = random.Random(seed)
    active(cognition_sys2)
    for step in range(200):
        operation = rng.choice(
            ["review", "chat", "pause", "resume", "cancel", "answer", "ack", "operator_hold", "operator_release"]
        )
        if operation == "review":
            env.s.put("system.event", step, Event(str(step), "review", step))
        elif operation == "chat":
            input_event(env.s, "hello")
        elif operation in ("pause", "resume", "cancel"):
            input_event(env.s, task_action=operation)
        elif operation == "answer" and cognition_sys2.pool.jobs:
            cognition_sys2.pool.finish(Decision("reply", message="hello"))
        elif operation == "ack" and cognition_sys2.command:
            env.applier.handle(env.s.latest("control.command"))
        elif operation == "operator_hold":
            env.service.mux.select("hold", issuer="operator")
        elif operation == "operator_release":
            env.service.mux.select("policy", issuer="operator")
        before = cognition_sys2.task.status
        was_operator_hold = env.service.mux.source == "hold" and env.service.mux.issuer == "operator"
        cognition_sys2.step()
        if before in ("cancelled", "completed", "failed"):
            assert cognition_sys2.task.status == before
        if was_operator_hold:
            assert env.service.mux.source == "hold" and env.service.mux.issuer == "operator"
        assert len(cognition_sys2.history) <= 8
        assert len(cognition_sys2.pool.jobs) <= 1
    while cognition_sys2.pool.jobs:
        cognition_sys2.pool.finish(Decision("reply"))


def test_client_restart_rebases_goal_and_rejects_previous_epoch(env):

    service = env.service
    service.goal.set("wipe", step=100)
    service.goal.publish(env.s)
    previous_epoch = service.goal.epoch

    def frame(step):
        frames = [{"state": [0, 0, 0], "images": {}}]
        service._record_frames({"request_id": str(step)}, frames, (step,), (time.time_ns(),), time.time_ns())

    frame(100)
    frame(5)
    assert service.goal.changed_step == 5 and service.goal.epoch == previous_epoch + 1
    env.applier.handle(
        Item(
            0,
            5,
            time.time_ns(),
            Command(
                "old-session",
                "cognition_sys2",
                "set_goal",
                {"instruction": "home", "epoch": previous_epoch},
                based_on_step=100,
            ),
        )
    )
    assert env.s.latest("control.report").value.status == "rejected"
    env.applier.handle(
        Item(
            1,
            5,
            time.time_ns(),
            Command(
                "new-session",
                "cognition_sys2",
                "set_goal",
                {"instruction": "home", "epoch": service.goal.epoch},
                based_on_step=5,
            ),
        )
    )
    assert env.s.latest("control.report").value.status == "ok" and service.goal.text == "home"


OPEN_HOME, CLOSED_FAR, CLOSED_HOME, OPEN_FAR = (
    (0.0, 0.30, -0.28, 0.90),
    (-0.50, 0.41, -0.58, 0.82),
    (-0.50, 0.31, -0.27, 0.91),
    (0.0, 0.41, -0.58, 0.82),
)


def _deviate(s, k, t_ns, error):
    s.put(
        "policy.output",
        2 * k,
        PolicyOutput(
            2 * k,
            "g",
            1,
            predicted_state=StateSequence((2 * k + 1,), np.zeros((1, 2))),
        ),
        timestamp_ns=t_ns,
    )
    s.put(
        "policy.output",
        2 * k + 1,
        PolicyOutput(2 * k + 1, "g", 1, realized_state=StateSequence((2 * k + 1,), np.full((1, 2), error))),
        timestamp_ns=t_ns,
    )


def test_state_deviation_is_one_onset_and_one_change_event_like_vision(monkeypatch):
    """A collision held state_error over the threshold and woke the cognition_sys2 every cooldown (2 s)."""
    import apexio.trigger.engine as module

    now = [10.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    s = Stream()
    goal(s)
    engine = TriggerEngine(s, cooldown_s=0, watch_every_s=float("inf"))
    T = 10**18
    try:
        for k in range(61):  # head at 10 Hz; deviation for the first 4 s
            now[0] = 10 + k / 10
            s.put("obs.image.head", k, ObsImage("head", make_jpeg(k)), timestamp_ns=T + k * 10**8)
            if k < 40:
                _deviate(s, k, T + k * 10**8, 10.0 + k)
            engine.step()
            if k == 58:  # under the threshold < 2 s: not ended yet
                assert [e.value.payload["phase"] for e in s.channel("system.event").slice_steps(0, 1 << 62)] == [
                    "onset"
                ]
        events = [x.value.payload for x in s.channel("system.event").slice_steps(0, 1 << 62)]
        assert [(e["signal"], e["phase"]) for e in events] == [("state", "onset"), ("state", "change")]
        assert events[0]["state_error"] == pytest.approx(np.sqrt(2) * 10)
        keys = events[1]["keyframes"]["head"]
        assert len(keys) == 12 and keys[0] == T and keys == sorted(keys)  # ~6 s window: 3 fps thinned to 12
        errors = events[1]["state_errors"]
        assert (
            len(errors) == 12
            and errors[0] == pytest.approx(np.sqrt(2) * 10)
            and errors[-1] == pytest.approx(np.sqrt(2) * 49)
        )
        _deviate(s, 100, T + 70 * 10**8, 20.0)
        now[0] = 20
        engine.step()
        now[0] = 22
        engine.step()
        assert (
            len(s.channel("system.event").slice_steps(0, 1 << 62)) == 4
        )  # a new deviation after it ended counts again
    finally:
        engine.close()


def test_change_event_spans_from_first_crossing_with_at_least_six_keyframes(monkeypatch):
    import apexio.trigger.engine as module

    now = [10.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    s = Stream()
    engine = TriggerEngine(s, cooldown_s=0)
    try:
        quiet(s, engine)
        vision(s, 14, 0.9)
        engine.step()
        t = s.latest("policy.vision").timestamp_ns
        for k in range(21):  # one crossing, then 2 s quiet at 10 Hz
            now[0] = 10 + k / 10
            s.put("obs.image.head", k, ObsImage("head", make_jpeg(k)), timestamp_ns=t + k * 10**8)
            engine.step()
        events = [x.value.payload for x in s.channel("system.event").slice_steps(0, 1 << 62)]
        assert [e["phase"] for e in events] == ["onset", "change"]
        keys = events[1]["keyframes"]["head"]
        assert len(keys) == 6 and keys[0] == t and keys[-1] == t + 20 * 10**8
        assert events[1]["vision_errors"] == pytest.approx([0.9] * 6)
    finally:
        engine.close()


def test_state_error_uses_the_longest_horizon_whatever_the_request_rate():
    """Overlapping rollouts at ~14 Hz: score each step against the oldest rollout covering it, not the newest."""
    signals = DiscrepancyTracker()
    for q in range(1, 6):  # requests every step, each predicts q+1 .. q+15
        signals.ingest(
            Item(
                q,
                q,
                q,
                PolicyOutput(
                    q, "g", 1, predicted_state=StateSequence(tuple(range(q + 1, q + 16)), np.full((15, 2), float(q)))
                ),
            )
        )
    out = signals.ingest(Item(9, 6, 9, PolicyOutput(6, "g", 1, realized_state=StateSequence((6,), np.zeros((1, 2))))))
    assert out["state_error"] == pytest.approx(np.sqrt(2))  # rollout from request 1 (5 steps ahead), not request 5
    again = signals.ingest(
        Item(10, 7, 10, PolicyOutput(7, "g", 1, realized_state=StateSequence((6,), np.zeros((1, 2)))))
    )
    assert "state_error" not in again  # a step is scored once


def test_trigger_emits_navigation_arrival_and_suppresses_nav_progress(env):
    """Event Trigger detects geometric base arrival (Algorithm 1: nav_arrived) onto the stream ``event`` channel and
    suppresses progress candidates during navigation; Cognition-Sys2 handles the ``arrived`` event by finishing at
    once."""
    from apexio.stream import ObsState, PolicyOutput
    from apexio.trigger.engine import TriggerEngine

    env.s.put("meta.skills.instructions", 0, {"nav": "move to sink", "wipe": "wipe"})
    env.s.put(
        "meta.skills.arrivals",
        0,
        {"nav": {"slice": [0, 3], "target": [1.0, 0.0, 0.0], "tolerance": 0.3, "rotation_tolerance": 0.35}},
    )
    env.s.put("control.goal", 0, GoalRecord(1, "g1", "move to sink", issuer="cognition_sys2"))
    env.service.mux.select("policy", issuer="cognition_sys2")
    trig = TriggerEngine(env.s, gate=None, progress_warmup_steps=0, cooldown_s=0.0)
    try:
        # Not arrived yet, even with high progress -> navigation ignores progress and emits no arrived event
        env.s.put("obs.state", 10, ObsState(np.array([0.0, 0.0, 0.0])))
        env.s.put("policy.output", 10, PolicyOutput(request_step=10, goal_id="g", goal_epoch=1, progress=0.95))
        trig.step()
        assert env.s.latest("system.event") is None

        # Base enters arrival tolerance -> Trigger immediately emits Event("review", reason="arrived")
        env.s.put("obs.state", 11, ObsState(np.array([0.85, 0.0, 0.05])))
        trig.step()
        ev = env.s.latest("system.event")
        assert ev is not None and ev.value.kind == "review"
        assert ev.value.payload["reason"] == "arrived" and ev.value.payload["reached"] is True
        assert ev.value.payload["skill"] == "nav"

        # Same goal epoch does not re-emit arrived on subsequent steps
        before_seq = ev.seq
        env.s.put("obs.state", 12, ObsState(np.array([0.90, 0.0, 0.02])))
        trig.step()
        assert env.s.latest("system.event").seq == before_seq
    finally:
        trig.close()
