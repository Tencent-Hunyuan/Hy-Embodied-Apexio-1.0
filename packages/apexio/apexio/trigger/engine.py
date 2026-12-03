"""Event Trigger: consequence discrepancy / subgoal progress / navigation arrival -> optional Router gate -> Cognition-Sys2 event."""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from apexio.stream import Event, PolicyOutput
from apexio.stream.snapshot import control_key, extract_clip, latest_value, measure_base_arrival
from apexio.trigger.gate import ANSWERS
from apexio.trigger.signals import DiscrepancyTracker

logger = logging.getLogger(__name__)

# Robot still: people barely lift vision_error, while robot motion lifts it far more, so one vision threshold cannot
# serve both. Without a goal "moving" is measured from obs.state; a sub-task always counts as moving.
STATE_THRESHOLD, VISION_THRESHOLD = 8.0, 0.8
MOVE_EPS, MOVE_LOOKBACK, MOVE_HOLD_S = 0.02, 14, 2.0
OBSERVE_VISION_MARGIN, SPREAD_K, BASELINE_S, BASELINE_MIN = 0.05, 3.0, 120.0, 100
TUNABLE = ("state_threshold", "vision_threshold", "observe_vision_margin")  # live-tunable from the console
SIGNALS = ("progress", "state", "vision")
SIGNAL_OF = {"progress": "progress", "state_error": "state", "vision_error": "vision"}
LEAD_S = 3.0  # clip starts this long before the first crossing: head frames come only every ~1.3 s
WATCH_CLIP_S = 4.0
KEYFRAME_FPS, KEYFRAME_MIN, KEYFRAME_MAX = 3, 6, 12  # a change event's frames: 3 fps, longer windows thin out
SERIES = {"state": "state_errors", "vision": "vision_errors"}  # change event: the signal at each keyframe
WORK_REGION = "the robot's work area and the path ahead"


def requires_gate(facts: dict) -> bool:
    """Candidates the gate may rule out: vision surprises and routine watches (never state deviations or progress)."""
    return facts["reason"] == "watch" or facts.get("signal") == "vision"


def event_priority(facts: dict) -> int:
    if facts["reason"] == "arrived":
        return 3
    return 2 if facts["reason"] == "progress" else 0 if requires_gate(facts) else 1


class TriggerEngine:
    def __init__(
        self,
        stream,
        gate=None,
        *,
        state_threshold=STATE_THRESHOLD,
        vision_threshold=VISION_THRESHOLD,
        observe_vision_margin=OBSERVE_VISION_MARGIN,
        progress_threshold=0.85,
        cooldown_s=2.0,
        progress_warmup_steps=60,
        settle_s=2.0,
        watch_every_s=3.0,
        keyframe_cams=("head",),
        watch_region="",
    ):
        self.stream, self.gate = stream, gate
        self.watch_region = watch_region  # observation: the region the gate watches; empty = the whole view
        self.observe_vision_margin = observe_vision_margin
        self.quiet: list = []  # (timestamp_ns, vision_error) while the robot is still; cleared on motion / goal change
        self.moved_ns = 0  # timestamp_ns of the last measured robot motion
        self.progress_warmup_steps = progress_warmup_steps  # progress ignored this many steps after a goal starts
        self.state_threshold, self.vision_threshold = state_threshold, vision_threshold
        self.progress_threshold, self.cooldown_s = progress_threshold, cooldown_s
        self.settle_s, self.watch_every_s = settle_s, watch_every_s
        self.keyframe_cams = tuple(keyframe_cams)
        if not self.keyframe_cams:
            raise ValueError("keyframe_cams needs at least one camera (the first is the one the gate watches)")
        self.camera = "obs.image." + self.keyframe_cams[0]
        self.tracker = DiscrepancyTracker()
        self.enabled = SIGNALS
        self.cursors = {
            c: stream.channel(c).cursor("now") for c in ("policy.output", "policy.predicted_state", "policy.vision")
        }
        self.key = control_key(stream)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gate")
        self.pending = None
        self.candidate = None  # (step, facts, clip start timestamp_ns)
        self.open: dict = {}  # signal -> open change: first crossing, last crossing, frames and values since
        self.spent_epoch = None
        self.arrived_epoch = None
        self.next_check, self.next_watch = 0.0, 0.0 if math.isfinite(watch_every_s) else math.inf
        self.calls = self.errors = self.loop_errors = 0
        self._stop = threading.Event()
        self.thread = None

    def config(self):
        return {k: getattr(self, k) for k in TUNABLE}

    def signals_enabled(self):
        """Signals the policy server predicts (``meta.policy_capabilities``); before it is known, all of them."""
        caps = latest_value(self.stream, "meta.policy_capabilities")
        return tuple(caps["signals"]) if isinstance(caps, dict) and "signals" in caps else SIGNALS

    def publish_config(self):
        self.stream.put("meta.trigger_config", 0, {**self.config(), "signals": list(self.signals_enabled())})

    def _apply_config(self):
        """Console-tuned thresholds (meta.trigger_config); anything that is not a positive number is ignored."""
        cfg = latest_value(self.stream, "meta.trigger_config")
        if isinstance(cfg, dict):
            for k in TUNABLE:
                x = cfg.get(k)
                if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0:
                    setattr(self, k, float(x))

    def emit(self, step, facts):
        self.stream.put("system.event", step, Event(uuid.uuid4().hex, "review", step, payload=facts))

    def offer(self, step, facts, since_ns=0):
        if facts["reason"] == "surprise":
            self.stream.put("trigger.surprise", step, facts)
        if self.candidate is None or event_priority(facts) >= event_priority(self.candidate[1]):
            self.candidate = (step, facts, since_ns)

    def _moving(self, item, default):
        """Robot moved within MOVE_HOLD_S, from obs.state; ``default`` while there is no state to compare."""
        ch = self.stream.channel("obs.state")
        now, before = ch.at(item.step, tolerance=2), ch.at(item.step - MOVE_LOOKBACK, tolerance=2)
        if now is None or before is None:
            return default
        caps = latest_value(self.stream, "meta.policy_capabilities")
        dims = (caps.get("motion_dims") if isinstance(caps, dict) else None) or slice(None)
        if (
            np.linalg.norm(np.asarray(now.value.state, float)[dims] - np.asarray(before.value.state, float)[dims])
            > MOVE_EPS
        ):
            self.moved_ns = item.timestamp_ns
            self.quiet.clear()
        return item.timestamp_ns - self.moved_ns < MOVE_HOLD_S * 1e9

    def _observe_threshold(self, timestamp_ns, x):
        """Quiet level plus a noise-scaled margin; no wake until BASELINE_MIN samples since the robot last moved."""
        if x is None:
            return math.inf
        self.quiet = [q for q in self.quiet if q[0] >= timestamp_ns - BASELINE_S * 1e9]
        values = sorted(v for _, v in self.quiet)
        if len(values) < BASELINE_MIN:
            return math.inf
        low, high = values[len(values) // 5], values[len(values) // 2]
        return low + max(self.observe_vision_margin, SPREAD_K * (high - low))

    def _open(self, timestamp_ns):
        return {"t0": int(timestamp_ns), "last": None, "frames": {cam: [] for cam in self.keyframe_cams}, "values": []}

    def _keyframes(self, episode):
        """Frame timestamp_ns per camera, evenly spread over the episode, first and last kept."""
        out = {}
        for cam, ts in episode["frames"].items():
            if ts:
                n = min(len(ts), max(KEYFRAME_MIN, min(KEYFRAME_MAX, round(KEYFRAME_FPS * (ts[-1] - ts[0]) / 1e9))))
                out[cam] = [ts[round(k * (len(ts) - 1) / (n - 1))] for k in range(n)] if n > 1 else ts[-1:]
        return out

    def _current_skill(self, goal):
        """Skill id matching the active ``control.goal`` text (from ``meta.skills.instructions``), or None."""
        if not (goal and goal.text):
            return None
        skills = latest_value(self.stream, "meta.skills.instructions") or {}
        return next((k for k, instruction in skills.items() if instruction == goal.text), None)

    def _navigation_arrival(self, goal):
        """Geometric base arrival check for an active navigation skill (Algorithm 1: nav_arrived), or None."""
        skill = self._current_skill(goal)
        return measure_base_arrival(self.stream, skill) if skill else None

    def step(self):
        self._apply_config()
        now, key = time.monotonic(), control_key(self.stream)
        self._follow_control(key)
        self._gate_answer(key)
        goal, lane = latest_value(self.stream, "control.goal"), latest_value(self.stream, "control.lane")
        active, source = bool(goal and goal.text), getattr(lane, "source", None)
        running = source != "prepare" and (not active or source in (None, "policy"))
        epoch = getattr(goal, "epoch", 0)
        goal_step = self.stream.latest("control.goal").step if goal else 0
        enabled = self.signals_enabled()
        if enabled != self.enabled:
            self.enabled = enabled
            self.publish_config()
        if not running:
            self.candidate = None
            self.open.clear()
            self.quiet.clear()
        is_nav = False
        if active and running:
            check = self._navigation_arrival(goal)
            is_nav = check is not None
            if check and check["reached"] and self.arrived_epoch != epoch:
                self.arrived_epoch = epoch
                obs = self.stream.latest("obs.state")
                self.candidate = None
                self.emit(obs.step if obs else 0, {"reason": "arrived", **check})
            elif check and not check["reached"] and self.arrived_epoch == epoch:
                self.arrived_epoch = None
        for item in self._read():
            if running:
                self._ingest(item, now, active, epoch, goal_step, enabled, is_nav=is_nav)
        frame = self._close_episodes(now)
        if self.gate and active and running and frame and now >= self.next_watch:
            self.next_watch = now + self.watch_every_s
            self.offer(frame.step, {"reason": "watch"}, frame.timestamp_ns - WATCH_CLIP_S * 1e9)
        self._release(now, key, goal if active else None)

    def _follow_control(self, key):
        if key != self.key:
            if key[:2] != self.key[:2]:
                self.open.clear()
                self.quiet.clear()
                self.arrived_epoch = None
            if self.candidate and (key[:2] != self.key[:2] or not requires_gate(self.candidate[1])):
                self.candidate = None
            self.key = key
            self.tracker.reset()
            self.next_check = 0

    def _gate_answer(self, key):
        if self.pending is not None and self.pending[0].done():
            future, old_key, step, facts = self.pending
            self.pending = None
            try:
                answer = future.result()
                if answer not in ANSWERS:
                    raise ValueError("invalid gate result")
            except Exception as exc:
                self.errors += 1
                answer = "unsure"
                facts = {**facts, "gate_error": type(exc).__name__}
            facts = {**facts, "gate": answer}
            self.stream.put("trigger.signal", step, facts)
            if old_key[:2] == key[:2] and answer != "no":
                self.emit(step, facts)

    def _read(self):
        batch = []
        for cursor in self.cursors.values():
            batch.extend(cursor.poll())
            if cursor.gap:
                self.tracker.reset()
                cursor.gap = False
        return sorted(batch, key=lambda x: x.timestamp_ns)

    def _ingest(self, item, now, active, epoch, goal_step, enabled, *, is_nav=False):
        v = item.value
        if isinstance(v, PolicyOutput) and v.goal_epoch != epoch:
            return
        facts = {k: x for k, x in self.tracker.ingest(item).items() if SIGNAL_OF[k] in enabled}
        if not facts:
            return
        self.stream.put("trigger.signal", item.step, facts)
        completed = False if is_nav else self._completion(item, facts, active, epoch, goal_step)
        moving = facts.get("vision_error") is not None and (self._moving(item, active) or active)
        for signal, name, threshold in (
            ("state", "state_error", self.state_threshold),
            (
                "vision",
                "vision_error",
                self.vision_threshold
                if moving
                else self._observe_threshold(item.timestamp_ns, facts.get("vision_error")),
            ),
        ):
            x = facts.get(name)
            if x is not None:
                self._episode(signal, x, threshold, item, now, facts, moving=moving, completed=completed)

    def _completion(self, item, facts, active, epoch, goal_step) -> bool:
        progress = facts.get("progress") if active else None
        if item.step - goal_step < self.progress_warmup_steps:
            progress = None
        if progress is not None and progress < self.progress_threshold:
            self.spent_epoch = None
        completed = progress is not None and progress >= self.progress_threshold and self.spent_epoch != epoch
        if completed:
            self.spent_epoch = epoch
            self.offer(item.step, {**facts, "reason": "progress"})
        return completed

    def _episode(self, signal, x, threshold, item, now, facts, *, moving, completed):
        episode = self.open.get(signal)
        if signal == "vision" and not moving and episode is None and x < threshold:
            self.quiet.append((item.timestamp_ns, x))
        if x >= threshold and not completed:
            if episode is None:
                self.offer(
                    item.step,
                    {**facts, "reason": "surprise", "signal": signal, "phase": "onset"},
                    item.timestamp_ns - LEAD_S * 1e9,
                )
                episode = self.open[signal] = self._open(item.timestamp_ns)
            episode["last"] = now
        if episode is not None:
            episode["values"].append((item.timestamp_ns, x))

    def _close_episodes(self, now):
        for episode in self.open.values():
            for cam, ts in episode["frames"].items():
                f = self.stream.latest("obs.image." + cam)
                if f is not None and f.timestamp_ns >= episode["t0"] and (not ts or f.timestamp_ns > ts[-1]):
                    ts.append(f.timestamp_ns)
        frame = self.stream.latest(self.camera)
        for signal, episode in list(self.open.items()):
            if now - episode["last"] >= self.settle_s:
                keys, values = self._keyframes(episode), episode["values"]
                series = [min(values, key=lambda v: abs(v[0] - t))[1] for t in next(iter(keys.values()), [])]
                self.offer(
                    frame.step if frame else 0,
                    {
                        "reason": "surprise",
                        "signal": signal,
                        "phase": "change",
                        "keyframes": keys,
                        SERIES[signal]: series,
                    },
                    episode["t0"],
                )
                del self.open[signal]
        return frame

    def _release(self, now, key, goal):
        if self.candidate and now >= self.next_check:
            step, facts, since_ns = self.candidate
            if self.pending is not None and requires_gate(facts):
                return
            self.candidate = None
            self.next_check = now + self.cooldown_s
            if not requires_gate(facts) or self.gate is None:
                self.emit(step, facts)
            else:
                self.calls += 1
                region = WORK_REGION if goal else self.watch_region or "the whole view"
                ask = {"region": region, "goal": goal.text if goal else None}
                self.pending = (
                    self.pool.submit(self.gate, ask, extract_clip(self.stream, self.camera, since_ns)),
                    key,
                    step,
                    {**facts, **ask},
                )

    def start(self):
        self.thread = threading.Thread(target=self._run, name="trigger", daemon=True)
        self.thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            try:
                self.step()
            except Exception:
                self.loop_errors += 1
                logger.exception("trigger step failed")
            self._stop.wait(0.02)

    def stop(self):
        self._stop.set()
        if self.thread:
            self.thread.join()
        self.close()

    def close(self):
        for cursor in self.cursors.values():
            cursor.close()
        self.pool.shutdown(wait=False, cancel_futures=True)
