"""A small event loop: observe -> one Cognition-Sys2 decision -> one command -> report."""

from __future__ import annotations

import base64
import logging
import math
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from typing import NamedTuple

from apexio.stream import Command, Event, Report, TaskRecord
from apexio.stream.snapshot import (
    collect_frames_at,
    control_key,
    latest_images,
    latest_value,
    measure_base_arrival,
)

logger = logging.getLogger(__name__)

# A running navigation whose base stays within this distance / yaw for STUCK_S is reported as stuck.
STUCK_S, STUCK_M, STUCK_RAD = 15.0, 0.05, 0.1
# What an ok report of the sent command moves the session to (``on_report``); "" = nothing.
ON_OK = ("", "paused", "cancelled", "completed", "active", "observing", "waiting", "switch", "started", "cleared")


class InFlightCommand(NamedTuple):
    """The command awaiting its report."""

    cmd_id: str
    on_ok: str
    deadline: float  # monotonic; no report by then: the task pauses
    revision: int
    entry: dict | None  # the history record of the decision behind it


def format_wake_event(event: Event) -> str:
    return event.payload.get("reason") or event.kind


class CognitionSys2Supervisor:
    def __init__(self, stream, decider, skills=None, period_s=0):
        self.stream, self.decider = stream, decider
        self._skills = skills
        self.period_s, self.next_tick = period_s, 0.0
        self.task = None
        self.history: deque[dict] = deque(maxlen=8)
        self.pending_inputs: deque[Event] = deque()
        self.pending_review = None
        self.revision = 0
        self.future = None
        self.command: InFlightCommand | None = None
        self.pending_skill = None
        self.skill_log: list = []  # (skill_id, monotonic start) of subgoals started in the current work round
        self.stuck = None  # (base [x, y, yaw], monotonic) of the last base movement of a running navigation
        self.review_due = 0.0
        self.retry_due = 0.0  # after a failed decider call, look again instead of waiting forever
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cognition_sys2-decider")
        self.cursors = {c: stream.channel(c).cursor("now") for c in ("system.event", "control.report")}
        self.stop_event = threading.Event()
        self.thread = None
        self.errors = 0

    @property
    def skills(self):
        """id -> PerAction subgoal instruction; when not given explicitly, taken from ``meta.skills.instructions``."""
        return (
            self._skills if self._skills is not None else (latest_value(self.stream, "meta.skills.instructions") or {})
        )

    def start(self):
        self.thread = threading.Thread(target=self._run, name="cognition_sys2", daemon=True)
        self.thread.start()
        return self

    def _run(self):
        while not self.stop_event.is_set():
            try:
                self.step()
            except Exception:
                self.errors += 1
                logger.exception("cognition_sys2 step failed")
            self.stop_event.wait(0.02)

    def _event(self, kind, text, payload):
        """A review / feedback event the session raises for itself (it never reaches the hub)."""
        return Event(uuid.uuid4().hex, kind, self.stream.head_step() or 0, text=text, payload=payload)

    def publish_task(self, **changes):
        if self.task:
            self.task = replace(self.task, **changes)
            self.stream.put("cognition_sys2.task", self.stream.head_step() or 0, self.task)

    def say(self, text):
        if text:
            step = self.stream.head_step() or 0
            self.stream.put("system.event", step, Event(uuid.uuid4().hex, "say", step, text=text))

    def send(self, kind, args=None, on_ok="", entry=None):
        """``entry``: the history record of the decision behind this command; its outcome is filled from the report."""
        step = self.stream.head_step() or 0
        goal = latest_value(self.stream, "control.goal")
        if on_ok not in ON_OK:
            raise ValueError(f"on_ok {on_ok!r} is not one of {ON_OK}")
        args = dict(args or {})
        if kind in ("set_goal", "clear_goal") and goal:
            args["epoch"] = goal.epoch
        cmd = Command(uuid.uuid4().hex, "cognition_sys2", kind, args, based_on_step=step, ttl_s=5)
        self.stream.put("control.command", step, cmd)
        self.command = InFlightCommand(cmd.id, on_ok, time.monotonic() + 10, self.revision, entry)

    def current_skill(self):
        goal = latest_value(self.stream, "control.goal")
        return next((k for k, instruction in self.skills.items() if goal and instruction == goal.text), None)

    def finish(self, on_ok, entry=None):
        """End the running sub-task: control moves to its end pose (if configured) and holds.
        A navigation that has not arrived stops where it is instead of driving on to its destination."""
        skill = self.current_skill()
        if skill and not self.is_navigation_pending():
            self.send("finish", {"skill_id": skill}, on_ok=on_ok, entry=entry)
        else:
            self.send("hold", on_ok=on_ok, entry=entry)

    def is_navigation_pending(self) -> bool:
        check = self.navigation_arrival(latest_value(self.stream, "control.goal"))
        return bool(check and not check["reached"])

    def on_event(self, event):
        if event.kind == "user_input":
            self._on_user_input(event)
        elif event.kind == "review":
            if self.task is None:
                self.task = self._running_task()
            if self.task and self.task.status == "active":
                self._on_review(event)
            else:
                logger.info(
                    "cognition_sys2 review dropped",
                    extra={"wake": format_wake_event(event), "task_status": self.task.status if self.task else None},
                )

    def _running_task(self):
        task, running = latest_value(self.stream, "cognition_sys2.task"), latest_value(self.stream, "control.goal")
        if task is None or task.status != "active" or running is None or not running.text:
            return None
        logger.info("cognition_sys2 took over the running task", extra={"task": task.id})
        return task

    def _on_user_input(self, event):
        action = event.payload.get("task_action")
        task_id = event.payload.get("task_id")
        if task_id and (self.task is None or task_id != self.task.id):
            return
        if action and self.task and self.task.status in ("cancelled", "completed", "failed"):
            return
        if action in ("pause", "cancel"):
            self.revision += 1
            if action == "cancel":
                self.pending_skill = None
            self.pending_inputs.clear()
            self.pending_review = None
            self.review_due = self.retry_due = 0
            self.send("hold", on_ok="paused" if action == "pause" else "cancelled")
        elif action == "resume":
            self._on_resume(event)
        else:
            self.pending_inputs.append(event)

    def _on_resume(self, event):
        if self.task is None or self.task.status in ("cancelled", "completed", "failed"):
            return
        if self.command:
            self.pending_inputs.append(event)
            return
        self.revision += 1
        if self.pending_skill:
            self.send(
                "set_goal",
                {"instruction": self.skills[self.pending_skill], "skill_id": self.pending_skill},
                on_ok="started",
            )
        else:
            self.send("release", on_ok="active")

    def _on_review(self, event):
        reason = event.payload.get("reason")
        arrival = self.navigation_arrival(latest_value(self.stream, "control.goal"))
        if reason == "progress" and arrival is not None:
            return
        lane = latest_value(self.stream, "control.lane")
        if (
            reason == "arrived"
            and arrival is not None
            and not event.payload.get("held")
            and self.command is None
            and (lane is None or lane.source == "policy")
        ):
            self.finish("waiting")
            event = replace(event, payload={**event.payload, "held": True})
        elif reason == "progress" and self.command is None and (lane is None or lane.source == "policy"):
            self.send("hold", on_ok="waiting")
            event = replace(event, payload={**event.payload, "held": True})
        old = self.pending_review
        if event.payload.get("phase") == "onset" and old and old.payload.get("phase") == "change":
            return
        self.pending_review = event

    def on_report(self, report):
        sent = self.command
        if sent is None or report.cmd_id != sent.cmd_id:
            return
        _, on_ok, _, revision, entry = sent
        if report.status == "preparing":
            self._on_preparing(report, sent)
            return
        self.command = None
        if entry is not None:
            entry["outcome"] = report.status + (": " + report.detail if report.detail else "")
        if revision != self.revision:
            return
        if on_ok == "cleared":
            if report.status != "ok":
                self.say("Clearing the goal failed: " + report.detail)
            return
        if report.status != "ok":
            self.review_due = self.retry_due = 0
            self.pending_review = None
            self.publish_task(status="paused", reason=report.detail)
            self.say("The command was not carried out: " + report.detail)
            return
        self._on_ok(on_ok, entry)

    def _on_preparing(self, report, sent):
        cmd_id, on_ok, deadline, revision, entry = sent
        if revision == self.revision:
            wait = report.timeout_s
            if isinstance(wait, (int, float)) and math.isfinite(wait) and 0 <= wait <= 300:
                deadline = time.monotonic() + wait + 2
            self.command = InFlightCommand(cmd_id, on_ok, deadline, revision, entry)
            self.publish_task(phase="preparing")

    def _on_ok(self, on_ok, entry):
        if on_ok in ("paused", "cancelled", "completed", "active"):
            self.publish_task(
                status=on_ok,
                phase="done"
                if on_ok in ("cancelled", "completed")
                else ("preparing" if self.pending_skill else "executing"),
            )
            if on_ok != "active":
                self.pending_review = None
                self.review_due = self.retry_due = 0
            if on_ok in ("cancelled", "completed"):
                self.clear_goal()
        elif on_ok == "observing":
            self.skill_log = []
            self.publish_task(phase="observing")
            self.clear_goal()
        elif on_ok == "waiting":
            self.publish_task(phase="waiting")
        elif on_ok == "switch":
            self.send(
                "set_goal",
                {"instruction": self.skills[self.pending_skill], "skill_id": self.pending_skill},
                on_ok="started",
                entry=entry,
            )
        elif on_ok == "started":
            self.skill_log.append((self.pending_skill, time.monotonic()))
            self.pending_skill = None
            goal, lane = latest_value(self.stream, "control.goal"), latest_value(self.stream, "control.lane")
            self.publish_task(status="active", goal_id=getattr(goal, "goal_id", None), phase="executing")
            if lane and lane.source == "hold" and lane.issuer == "cognition_sys2":
                self.send("release", on_ok="active")

    def clear_goal(self):
        goal = latest_value(self.stream, "control.goal")
        if goal and goal.text:
            self.send("clear_goal", on_ok="cleared")

    def navigation_arrival(self, goal):
        """Objective base check for the current navigation skill (``meta.skills.arrivals`` + latest ``obs.state``)."""
        return measure_base_arrival(
            self.stream, next((k for k, instruction in self.skills.items() if goal and instruction == goal.text), None)
        )

    def already_at_skills(self) -> list[str]:
        """Navigation skills whose completion pose the base is already in (start pose = elsewhere, so never rerun)."""
        return [
            k
            for k in (latest_value(self.stream, "meta.skills.arrivals") or {})
            if (measure_base_arrival(self.stream, k) or {}).get("reached")
        ]

    def check_navigation_stuck(self, check, now):
        """``check``: arrival of a running, unarrived navigation (None otherwise). Wakes the decider once per STUCK_S
        while the base does not move."""
        if check is None:
            self.stuck = None
            return
        pose = check["base_now"]
        if (
            self.stuck is None
            or math.hypot(pose[0] - self.stuck[0][0], pose[1] - self.stuck[0][1]) > STUCK_M
            or abs(math.remainder(pose[2] - self.stuck[0][2], math.tau)) > STUCK_RAD
        ):
            self.stuck = (pose, now)
        elif now - self.stuck[1] >= STUCK_S:
            self.stuck = (pose, now)
            self.pending_review = self.pending_review or self._event(
                "review", f"Navigation has not moved for {STUCK_S:.0f} s", {"reason": "stuck", **check}
            )

    def apply(self, decision, event):
        """One decision: corrected by what is measured, recorded, turned into at most one command."""
        decision = self._supervised(decision, event)
        if decision.action == "set_goal" and decision.skill not in self.skills:
            raise ValueError("unknown skill: " + decision.skill)
        if decision.task and event.kind == "user_input":
            self.pending_skill = None
            self.skill_log = []
            self.task = TaskRecord(uuid.uuid4().hex, event.payload.get("utterance") or decision.task)
            self.publish_task()
        if decision.action in ("set_goal", "resume", "idle", "complete") and (
            self.task is None or self.task.status in ("cancelled", "completed", "failed")
        ):
            raise ValueError("action needs a live task")
        self.say(decision.message)
        follow = decision.review_after_s and not self.period_s
        self.review_due = time.monotonic() + decision.review_after_s if follow else 0
        entry = {"event": event.text or event.kind, "decision": asdict(decision)}
        self.history.append(entry)
        self._act(decision, entry)
        return decision

    def _supervised(self, decision, event):
        if decision.action == "set_goal" and not decision.skill:
            decision = replace(decision, action="continue")
        if decision.action == "set_goal" and decision.skill in self.already_at_skills():
            decision = self._not_rerun(decision, event)
        if decision.action == "resume":
            decision = self._supervised_resume(decision, event)
        if (
            event.kind != "user_input"
            and event.payload.get("reason") != "stuck"
            and decision.action in ("complete", "idle", "set_goal")
        ):
            decision = self._unfinished_navigation(decision)
        return decision

    def _not_rerun(self, decision, event):
        skill = decision.skill
        decision = replace(
            decision,
            action="continue",
            skill="",
            message=f"Already at the completion pose of {skill}; choosing the next step.",
        )
        if event.payload.get("reason") != "already_at":
            self.pending_review = self._event(
                "feedback",
                f"Already at the completion pose of {skill}; choose the next sub-task",
                {"reason": "already_at", "skills": self.already_at_skills()},
            )
        return decision

    def _supervised_resume(self, decision, event):
        check = self.navigation_arrival(latest_value(self.stream, "control.goal"))
        if check and check["reached"]:
            decision = replace(
                decision,
                action="continue",
                message=decision.message or "Navigation arrived; waiting for the next step.",
            )
            if event.payload.get("reason") != "arrived":
                self.pending_review = self._event(
                    "review",
                    "Navigation reached its completion pose; robot held",
                    {"reason": "arrived", "held": True, **check},
                )
        if decision.action == "resume" and not getattr(latest_value(self.stream, "control.goal"), "text", None):
            decision = replace(decision, action="continue")
            if event.payload.get("reason") != "no_goal":
                self.pending_review = self._event(
                    "feedback",
                    "There is no goal to resume; choose a sub-task with set_goal, or idle",
                    {"reason": "no_goal"},
                )
        if (
            decision.action == "resume"
            and getattr(latest_value(self.stream, "control.lane"), "source", None) == "policy"
        ):
            decision = replace(decision, action="continue")
        if decision.action == "resume" and event.payload.get("reason") == "progress" and not decision.review_after_s:
            decision = replace(decision, review_after_s=10)
        return decision

    def _unfinished_navigation(self, decision):
        check = self.navigation_arrival(latest_value(self.stream, "control.goal"))
        if check and not check["reached"] and (decision.action != "set_goal" or decision.skill != check["skill"]):
            decision = replace(
                decision,
                action="resume",
                skill="",
                task="",
                message=f"Not yet at the completion pose of {check['skill']} ({check['distance_m']} m away); "
                "continuing.",
            )
        return decision

    def _act(self, decision, entry):
        if decision.action == "set_goal":
            if self.task is None:
                raise ValueError("set_goal needs a task")
            self.pending_skill = decision.skill
            current = self.current_skill()
            if current and current != decision.skill and not self.is_navigation_pending():
                self.finish("switch", entry)
            else:
                self.send(
                    "set_goal",
                    {"instruction": self.skills[decision.skill], "skill_id": decision.skill},
                    on_ok="started",
                    entry=entry,
                )
        elif decision.action == "hold":
            self.send("hold", on_ok="waiting", entry=entry)
        elif decision.action == "resume":
            self.send("release", on_ok="active", entry=entry)
        elif decision.action == "idle":
            self.finish("observing", entry)
        elif decision.action == "complete":
            if self.task is None:
                raise ValueError("complete needs a task")
            self.review_due = self.retry_due = 0
            self.finish("completed", entry)

    def settle(self, status, decision=None, detail=""):
        settle = getattr(self.decider, "settle", None)
        if settle:
            settle(status, decision, detail)

    def precheck(self, decision, event_kind):
        if decision.action == "set_goal" and decision.skill and decision.skill not in self.skills:
            return "unknown skill: " + decision.skill
        live = self.task and self.task.status not in ("cancelled", "completed", "failed")
        starts = decision.action == "set_goal" and decision.skill and decision.skill not in self.already_at_skills()
        if (
            (decision.action in ("idle", "complete") or starts)
            and not live
            and not (decision.task and event_kind == "user_input")
        ):
            return "action needs a live task"
        return None

    def view(self):
        goal, lane = latest_value(self.stream, "control.goal"), latest_value(self.stream, "control.lane")
        task = self.task
        live = task is not None and task.status not in ("cancelled", "completed", "failed")
        context = {
            "task": asdict(task) if task is not None and live else None,
            "last_task": asdict(task) if task is not None and not live else None,
            "subtask": asdict(goal) if goal else None,
            "control": asdict(lane) if lane else None,
            "skills": self.skills,
            "skill_descriptions": latest_value(self.stream, "meta.skills.descriptions") or {},
            "recent": [dict(entry) for entry in list(self.history)],
        }
        now = time.monotonic()
        if live:
            context["episode_log"] = [{"skill": s, "started_s_ago": round(now - t)} for s, t in self.skill_log[-10:]]
        skill = self.current_skill()
        if skill:
            started = next((t for s, t in reversed(self.skill_log) if s == skill), None)
            context["current_skill"] = {"id": skill, "elapsed_s": None if started is None else round(now - started)}
        check = self.navigation_arrival(goal)
        if check:
            context["arrival"] = check
        at = self.already_at_skills()
        if at:
            context["already_at"] = at
        return context

    def step(self):
        self._poll()
        now = time.monotonic()
        self._expire_command(now)
        self._collect_decision()
        self._due_reviews(now)
        self._supervise(now)
        if self.future or self.command:
            return
        event = self._next_event()
        if event is not None:
            self._ask(event)

    def _poll(self):
        for item in self.cursors["system.event"].poll():
            if isinstance(item.value, Event):
                self.on_event(item.value)
        for item in self.cursors["control.report"].poll():
            if isinstance(item.value, Report):
                self.on_report(item.value)

    def _expire_command(self, now):
        if self.command and now >= self.command.deadline:
            if self.command.entry is not None:
                self.command.entry["outcome"] = "timeout"
            self.command = None
            self.review_due = self.retry_due = 0
            self.pending_review = None
            self.publish_task(status="paused", reason="command report timed out; inspect before retrying")
            self.say("The command report timed out; check the robot's state.")

    def _collect_decision(self):
        if self.future and self.future[0].done():
            future, revision, key, event = self.future
            self.future = None
            if revision == self.revision and key == control_key(self.stream):
                try:
                    decision = future.result()
                    logger.info(
                        "cognition_sys2 decision",
                        extra={"wake": format_wake_event(event), "decision": asdict(decision)},
                    )
                    self.retry_due = 0
                    self.settle("applied", self.apply(decision, event))
                except Exception as exc:
                    self.errors += 1
                    self.say("Decision failed: " + type(exc).__name__)
                    logger.exception("cognition_sys2 decision failed")
                    self.retry_due = time.monotonic() + 10
                    self.settle("failed", detail=str(exc) or type(exc).__name__)
            else:
                self.settle("dropped", detail="the state changed while Cognition-Sys2 decided")
        elif self.future and (self.future[1] != self.revision or self.future[2] != control_key(self.stream)):
            getattr(self.decider, "cancel", lambda: None)()

    def _due_reviews(self, now):
        if self.review_due and now >= self.review_due:
            self.review_due = 0
            if self.task and self.task.status == "active":
                self.pending_review = self._event("review", "Requested follow-up observation", {"reason": "follow_up"})
        if self.retry_due and now >= self.retry_due:
            self.retry_due = 0
            self.pending_review = self.pending_review or self._event(
                "review", "Retry after a failed cognition_sys2 call", {"reason": "follow_up"}
            )
        if self.period_s and now >= self.next_tick and self.task and self.task.status == "active":
            self.next_tick = now + self.period_s
            self.pending_review = self.pending_review or self._event(
                "review", "Periodic monitoring look", {"reason": "tick"}
            )

    def _supervise(self, now):
        lane = latest_value(self.stream, "control.lane")
        check = None
        if (
            self.command is None
            and self.task
            and self.task.status == "active"
            and lane
            and lane.source == "policy"
            and lane.issuer != "operator"
        ):
            check = self.navigation_arrival(latest_value(self.stream, "control.goal"))
            if check and check["reached"]:
                self.finish("waiting")
                self.pending_review = self._event(
                    "review",
                    "Navigation reached its completion pose; robot held",
                    {"reason": "arrived", "held": True, **check},
                )
                check = None
        self.check_navigation_stuck(check, now)

    def _next_event(self):
        if self.pending_inputs:
            event = self.pending_inputs.popleft()
            if event.payload.get("task_action") == "resume":
                self.on_event(event)
                return None
        elif self.pending_review:
            event, self.pending_review = self.pending_review, None
        else:
            return None
        return event

    def _ask(self, event):
        goal = latest_value(self.stream, "control.goal")
        facts = dict(event.payload)
        logger.info("cognition_sys2 call", extra={"wake": format_wake_event(event)})
        audio, mime = facts.pop("audio", None), facts.pop("mime", "audio/webm")
        keyframes = facts.pop("keyframes", None) or {}
        context = {"event": {"kind": event.kind, "text": event.text, "facts": facts}, **self.view()}
        skill = self.current_skill()
        pictures = latest_images(self.stream)
        for cam, ts in keyframes.items():
            i = next((k for k, p in enumerate(pictures) if p.get("text", "").startswith(f"Camera {cam}")), None)
            frames = collect_frames_at(self.stream, f"obs.image.{cam}", ts)
            if i is not None and frames:
                pictures[i : i + 2] = frames
        refs = latest_value(self.stream, "meta.skills.done_images") or {}
        shown = [skill] if skill in refs else []
        if goal is None or not goal.text or event.payload.get("reason") in ("arrived", "already_at", "no_goal"):
            nav = latest_value(self.stream, "meta.skills.arrivals") or {}
            shown += [k for k in refs if k not in nav and k not in shown]
        for k in shown:
            pictures += [
                {"type": "text", "text": f"Reference (demonstration, not live): head camera when {k} is complete"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(refs[k]).decode("ascii")},
                },
            ]
        if audio:
            pictures += [
                {"type": "text", "text": "Operator's spoken instruction:"},
                {
                    "type": "input_audio",
                    "input_audio": {"data": f"data:{mime};base64,{audio}", "format": mime.split("/")[-1]},
                },
            ]
        self.future = (
            self.pool.submit(self.decider, context, pictures),
            self.revision,
            control_key(self.stream),
            event,
        )

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        for cursor in self.cursors.values():
            cursor.close()
        self.pool.shutdown(wait=False, cancel_futures=True)
