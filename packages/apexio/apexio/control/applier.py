"""CommandApplier: execute commands from ``control.command``; prepare configured skills asynchronously before commit."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict

from apexio.control.authority import Authority
from apexio.stream import Report
from apexio.wire.robot.protocol import OP_CLEAR_GOAL, OP_SET_GOAL

logger = logging.getLogger(__name__)


class CommandApplier:
    def __init__(self, pipeline, *, authority=None):
        self.pipeline, self.stream, self.mux = pipeline, pipeline.stream, pipeline.mux
        self.control_lock = pipeline.control_lock
        self.authority = authority or Authority.load()
        if self.mux.authority is None:
            self.mux.authority = self.authority
        self.estop = None
        self.reports: OrderedDict = OrderedDict()
        self.cursor = self.stream.channel("control.command").cursor("now")
        self.stop_event = threading.Event()
        self.thread = None

    @property
    def pending(self):
        prep = self.pipeline.preparation
        return prep.job if prep else None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name="applier")
        self.thread.start()
        return self

    def _run(self):
        while not self.stop_event.is_set():
            for item in self.cursor.wait(0.05):
                self.handle(item)
            self.tick()

    def stop(self, timeout_s=2):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout_s)
        with self.control_lock:
            self._abort("control stopped")
        self.cursor.close()

    def _report(self, cmd, status, detail="", **kwargs):
        report = Report(cmd.id, status, detail, **kwargs)
        if status != "preparing":
            self.reports[cmd.id] = (cmd, report)
            if len(self.reports) > 256:
                self.reports.popitem(last=False)
        self.stream.put("control.report", self.stream.head_step() or 0, report)

    def _abort(self, reason):
        job = self.pending
        if job is None:
            return
        self.pipeline.preparation.job = None
        if self.mux.current is job.mux:
            self.mux.select("hold", issuer=job.cmd.issuer, reason=reason)
        self._report(job.cmd, "rejected", reason)

    def _commit(self, cmd):
        self.pipeline.dispatch_rpc(
            OP_SET_GOAL,
            {
                "goal_id": uuid.uuid4().hex,
                "goal": {"language": str(cmd.args["instruction"]).strip(), "target_state": None},
            },
            issuer=cmd.issuer,
            cmd_id=cmd.id,
        )

    def tick(self):
        if not self.pipeline._lock.acquire(blocking=False):
            return
        try:
            with self.control_lock:
                self._tick()
        finally:
            self.pipeline._lock.release()

    def _tick(self):
        job = self.pending
        if job is None:
            return
        prep = self.pipeline.preparation
        if (
            self.pipeline.session_id != job.session
            or self.pipeline.goal.epoch != job.epoch
            or self.mux.current is not job.mux
        ):
            self._abort("preparation superseded or interrupted")
            return
        try:
            if time.monotonic() >= job.deadline:
                raise ValueError("preparation timed out before measured arrival")
            item = self.stream.latest("obs.state")
            if item is not None:
                prep.observe(item)
            if job.arrived_frames < 2:
                return
            finish = job.cmd.kind == "finish"
            if not finish:
                self._commit(job.cmd)
            self.mux.select(job.resume, issuer=job.cmd.issuer, reason="preparation complete", cmd_id=job.cmd.id)
            prep.job = None
            self._report(job.cmd, "ok", "end pose reached" if finish else "initial pose reached; skill started")
        except Exception as exc:
            self._abort(str(exc))

    def handle(self, item):
        if item.value.kind in ("set_goal", "clear_goal"):
            with self.pipeline._lock:
                with self.control_lock:
                    self._handle(item)
        else:
            with self.control_lock:
                self._handle(item)

    def _handle(self, item):
        cmd = item.value
        if self._repeated(cmd):
            return
        try:
            why = self.authority.check_kind(cmd.issuer, cmd.kind)
            if why:
                raise ValueError(why)
            if cmd.ttl_s is not None and time.time_ns() - item.timestamp_ns > cmd.ttl_s * 1e9:
                raise ValueError("expired command")
            if self.estop and cmd.kind != "estop_release":
                raise ValueError("estop latched")
            preparing = False
            if cmd.kind == "set_goal":
                preparing = self._set_goal(cmd)
            elif cmd.kind == "clear_goal":
                self._clear_goal(cmd)
            elif cmd.kind == "finish":
                preparing = self._finish(cmd)
            elif cmd.kind in ("hold", "estop"):
                self.mux.select("hold", issuer=cmd.issuer, reason=cmd.kind, cmd_id=cmd.id)
                self._abort("preparation interrupted by " + cmd.kind)
                if cmd.kind == "estop":
                    self.estop = cmd.issuer
            elif cmd.kind == "release":
                if self.pending:
                    raise ValueError("preparation is running; release cannot bypass it")
                self.mux.select("policy", issuer=cmd.issuer, reason="release", cmd_id=cmd.id)
            elif cmd.kind == "estop_release":
                self.estop = None
            else:
                raise ValueError(f"unknown command kind {cmd.kind!r}")
            if not preparing:
                self._report(cmd, "ok")
        except Exception as exc:
            logger.warning("command %s rejected: %s", cmd.kind, exc)
            self._report(cmd, "rejected", str(exc))

    def _repeated(self, cmd):
        if cmd.id in self.reports:
            old_cmd, report = self.reports[cmd.id]
            if old_cmd != cmd:
                report = Report(cmd.id, "rejected", "command id reused with different content")
            self.stream.put("control.report", self.stream.head_step() or 0, report)
            return True
        job = self.pending
        if job and cmd.id == job.cmd.id:
            if cmd != job.cmd:
                self.stream.put(
                    "control.report",
                    self.stream.head_step() or 0,
                    Report(cmd.id, "rejected", "command id reused with different content"),
                )
            else:
                self._report(
                    cmd, "preparing", "restoring initial pose", timeout_s=max(0, job.deadline - time.monotonic())
                )
            return True
        return False

    def _check_current(self, cmd):
        epoch = cmd.args.get("epoch")
        if epoch is not None and epoch != self.pipeline.goal.epoch:
            raise ValueError("stale goal epoch")
        if (
            cmd.based_on_step is not None
            and not self.authority.bypass_supersede(cmd.issuer)
            and cmd.based_on_step < self.pipeline.goal.changed_step
        ):
            raise ValueError("superseded goal command")

    def _set_goal(self, cmd):
        self._check_current(cmd)
        instruction = str(cmd.args.get("instruction") or "").strip()
        if not instruction:
            raise ValueError("set_goal needs instruction")
        prep, skill = self.pipeline.preparation, cmd.args.get("skill_id")
        if prep and prep.skills and skill not in prep.skills:
            raise ValueError("configured skills require a known skill_id")
        if self.pending:
            self.mux.select("hold", issuer=cmd.issuer, reason="new goal")
            self._abort("preparation superseded by new goal")
        resume = "policy" if self.mux.source == "policy" else "hold"
        if prep and skill in prep.start_poses and self._prepare(cmd, skill, end=False, resume=resume):
            return True
        self._commit(cmd)
        return False

    def _clear_goal(self, cmd):
        self._check_current(cmd)
        if self.pending:
            self.mux.select("hold", issuer=cmd.issuer, reason="clear goal")
            self._abort("preparation cancelled by clear goal")
        self.pipeline.dispatch_rpc(
            OP_CLEAR_GOAL, {"goal_id": self.pipeline.goal.goal_id}, issuer=cmd.issuer, cmd_id=cmd.id
        )

    def _finish(self, cmd):
        prep, skill = self.pipeline.preparation, cmd.args.get("skill_id")
        if self.pending:
            self.mux.select("hold", issuer=cmd.issuer, reason="finish")
            self._abort("preparation interrupted by finish")
        if prep and skill in prep.end_poses and self._prepare(cmd, skill, end=True):
            return True
        self.mux.select("hold", issuer=cmd.issuer, reason="finish", cmd_id=cmd.id)
        return False

    def _prepare(self, cmd, skill, *, end, resume="hold"):
        prep = self.pipeline.preparation
        reason, missing, failed, detail, poses = (
            ("end pose", "no measured state for the end pose", "end pose failed", "moving to end pose", prep.end_poses)
            if end
            else (
                "initial pose",
                "no measured state for preparation",
                "preparation failed",
                "restoring initial pose",
                prep.start_poses,
            )
        )
        obs = self.stream.latest("obs.state")
        try:
            if obs is None:
                raise ValueError(missing)
            restoring = prep.begin(skill, obs, end=end)
        except Exception:
            self.mux.select("hold", issuer=cmd.issuer, reason=failed)
            raise
        if not restoring:
            return False
        try:
            rec = self.mux.select("prepare", issuer=cmd.issuer, reason=reason, cmd_id=cmd.id)
        except Exception:
            prep.job = None
            raise
        job = prep.job
        job.cmd, job.epoch, job.session, job.mux = cmd, self.pipeline.goal.epoch, self.pipeline.session_id, rec
        job.resume = resume
        self._report(cmd, "preparing", detail, timeout_s=poses[skill].timeout)
        return True
