"""The ROS-free core runner of the example robot client.

``ros1_node.py`` / ``ros2_node.py`` only subscribe, publish and call ``RosClientRunner.tick()`` at ``rate_hz``.
Supporting modules split by responsibility:
* ``config.py``   — YAML loading, validation, and ``/info`` alignment checks
* ``sync.py``     — multi-topic timestamp synchronization (``ObservationSynchronizer``)
* ``backends.py`` — ``ControlBackend``, ``PolicyBackend``, and ``HoldBackend``
* ``filters.py``  — ``Upsampler``, ``GripperSnapFilter``, and ``GraspStateMachine``
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field

import messages
import numpy as np
from backends import ControlBackend, HoldBackend, PolicyBackend, build_backend
from config import (
    CAMERA_KINDS,
    GRASP_KEYS,
    STATE_KINDS,
    ClientHaltError,
    check_against_info,
    check_against_server,
    check_observation_against_info,
    load_config,
    server_info,
    sources,
    suggested_limits,
)
from filters import GraspStateMachine, GripperSnapFilter, Upsampler
from sync import Observation, ObservationSynchronizer, feed, probe

log = logging.getLogger("apexio.ros")

__all__ = [
    "CAMERA_KINDS",
    "GRASP_KEYS",
    "STATE_KINDS",
    "ClientHaltError",
    "ControlBackend",
    "GraspStateMachine",
    "GripperSnapFilter",
    "HoldBackend",
    "LoopStats",
    "Observation",
    "ObservationSynchronizer",
    "PolicyBackend",
    "RosClientRunner",
    "Upsampler",
    "build_backend",
    "check_against_info",
    "check_against_server",
    "check_observation_against_info",
    "feed",
    "interact",
    "load_config",
    "probe",
    "run",
    "server_info",
    "setup_logging",
    "sources",
    "suggested_limits",
]


def interact(runner: RosClientRunner, tasks: list, lines=None) -> None:
    """``--interact``: a number + Enter picks ``tasks[n]``, any other text is the instruction itself. The same task
    again starts a new episode (the policy re-reads the first frame), which every new trial needs."""
    print(
        "tasks:"
        + "".join(f"\n  {i}: {t}" for i, t in enumerate(tasks))
        + "\nnumber or instruction + Enter: switch task (the same one again: restart it)",
        flush=True,
    )
    for line in sys.stdin if lines is None else lines:
        text = line.strip()
        if text.isdigit():
            if int(text) >= len(tasks):
                print(f"no task {text}", flush=True)
                continue
            text = tasks[int(text)]
        if text:
            runner.set_task(text)
            print(f"-> {text!r}", flush=True)


@dataclass
class LoopStats:
    steps: int = 0
    published: int = 0
    starved: int = 0
    stale: int = 0
    chunks: int = 0
    skipped: int = 0  # actions of arriving chunks that were already in the past
    latency_ms: float = 0.0
    replan: int = 0  # the replan in effect: replan_steps, or fewer when the latency needs it
    last_log: float = field(default_factory=time.monotonic)


def _server_info(cfg: dict, backend) -> dict | None:
    """The config against the server (Halt on a mismatch) and its ``/info`` (warnings); returns that info."""
    check_against_server(cfg, backend)
    info = getattr(backend, "info", None)
    for warning in check_against_info(cfg, info):
        log.warning(warning)
    if info and not cfg["limits"] and (limits := suggested_limits(cfg, info)):
        log.info("limits are off; 1.5 x the data's per-step q99.9 would be: %s", limits)
    return info


def _slices(action_dims: dict) -> dict:
    """Each action field's slice of the raw action vector (the fields in the server's order)."""
    out, start = {}, 0
    for name, dim in action_dims.items():
        out[name] = slice(start, start + int(dim))
        start += int(dim)
    return out


class RosClientRunner:
    """One ``tick()`` per control step (1 / ``rate_hz``):

    1. take the synced observation; none (stale, unsynced): publish nothing, the robot holds its last target;
    2. once ``replan_steps`` of the current chunk ran (fewer when the recent latency would not fit in the rest of
       the chunk), or there is none, request the next one in the background;
    3. execute action ``step - chunk start`` of the newest chunk, so actions that went stale in flight are skipped;
       each ``tracking_delay_s`` field is taken its lead further along the chunk (below); a chunk whose observation
       is older than ``max_chunk_age_s`` is dropped; with nothing to execute, wait for the request in flight (the
       robot holds meanwhile); a request without reply after ``request_timeout_s``: Halt;
    4. check every limited field against the measured state, then publish (unless ``dry_run`` or e-stop).

    ``inference_mode: serial`` (the default, for bring-up): nothing runs while a request is in flight. Once
    ``replan_steps`` (default: the whole chunk) ran, the robot holds, the next chunk is computed from that step's
    observation and starts at its action 0. ``parallel`` (default replan: half the chunk) overlaps the two.

    Whenever no action goes out, twist fields get zero: a base keeps its last velocity, it does not hold.
    With ``publish_hz``, an ``Upsampler`` publishes at that rate between the steps' targets.
    The next chunk replaces the current one from its own step on, unblended: blending replaces the model's timing.

    The lead: a controller reaches a command ``tracking_delay_s`` late, and each chunk is planned from the lagging
    measured state, so without a lead the command steps back by that delay at every boundary. A field's lead is that
    delay minus what the model's actions lead by already (``/info``'s ``data.action_lead_s``: 0 for actions that are
    the next state), in steps, linear between two actions. It is re-anchored on the measured state at every request,
    so it stays bounded. It builds up by half a step per published step and falls by one per step with nothing
    published (the arm closes in on its last command meanwhile), so the command never jumps either way.
    """

    def __init__(self, cfg: dict, backend, sync: ObservationSynchronizer, publish, now) -> None:
        self.cfg, self.backend, self.sync, self.now = cfg, backend, sync, now
        self._publish_now = publish
        self._up = Upsampler(publish, cfg["rate_hz"], cfg["publish_hz"]) if cfg["publish_hz"] else None
        self.publish = self._up.set if self._up else publish
        self.serial = cfg["inference_mode"] == "serial"
        self.replan = int(cfg["replan_steps"] or max(1, backend.chunk if self.serial else backend.chunk // 2))
        self.max_age = float(cfg["max_chunk_age_s"] or 2 * max(backend.chunk, 1) / float(cfg["rate_hz"]))
        self._zero = {n: np.zeros(3, np.float32) for n, s in cfg["action"].items() if s["type"] in messages.TWISTS}
        self.snaps = {n: GripperSnapFilter(**s) for n, s in cfg["snap"].items()}
        self.grasps = {n: GraspStateMachine(rate_hz=cfg["rate_hz"], **s) for n, s in cfg["grasp"].items()}
        self._grasp_chunk = None  # the chunk the grasps last saw, to hand them each new chunk's plan once
        self._hand_prev: dict = {}  # hand field -> (step, position) of the last executed step
        self._task = None  # a task switch waiting for a tick with no request in flight
        self.estop = False
        self.step = 0
        self.chunk = None  # (start_step, [(raw, fields)])
        self.chunk_stamp = 0.0  # capture time of the observation the chunk was computed from
        self.pending = None  # (submitted at, future, observation stamp, step)
        self._latency: deque = deque(maxlen=20)  # seconds, request to harvest, of the recent chunks but the first
        self.frames: list = []  # steps since the last request; the first one is that request's head
        self.stats = LoopStats()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="apexio-request")
        self._record = open(cfg["record"], "w", encoding="utf-8") if cfg["record"] else None  # one run per file
        self._frames_pool = None  # record_frames: the images of every request, written off the control loop
        if cfg["record_frames"]:
            os.makedirs(cfg["record_frames"], exist_ok=True)
            self._frames_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="apexio-frames")
        self.info = _server_info(cfg, backend)
        self._lead = self._leads(cfg, backend)  # field -> steps
        if self._lead:
            log.info("lead on: %s steps", {n: round(s, 2) for n, s in self._lead.items()})
        elif not isinstance(backend, HoldBackend):
            log.warning("lead off: tracking_delay_s is unset, the controller's tracking delay is not compensated")
        self._lead_max = max([1.0, *(abs(s) for s in self._lead.values())])
        self._lead_on = 0.0  # the share of each lead in effect: 0 at rest, 1 once built up
        self._slices = _slices(backend.action_dims) if self._lead else {}
        wide = [n for n in [*self.snaps, *self.grasps] if backend.action_dims.get(n) not in (None, 1)]
        if wide:
            raise ClientHaltError(
                f"snap and grasp are for 1-D gripper fields: {wide} have {[backend.action_dims[n] for n in wide]} values"
            )
        for name, g in self.grasps.items():
            log.info("grasp %s: close above %.2f (confirmed over %d steps) to %s; open below %.2f x the hold (at least "
                     "%.2f) to %s%s; lockout %d steps%s", name, g.close_above, g.confirm, g.closed_v, g.open_below,
                     g.open_floor, g.opened_v, f" while {g.hand} moves under {g.still} mm/s" if g.hand else "",
                     g.lockout, f"; open after {g.open_on_plan} chunks in a row plan it" if g.open_on_plan else "")  # fmt: skip
        self.preset, self._prep_dim = self._start_pose(cfg, backend)
        self._traj = None
        self._prep_due = self.preset is not None and getattr(backend, "ready", True)
        if cfg["dry_run"]:
            log.warning("dry_run: actions are computed and logged, nothing is published (set dry_run: false)")

    def _leads(self, cfg: dict, backend) -> dict:
        """``tracking_delay_s`` minus what the model's actions lead by already, in steps per field."""
        if not cfg["tracking_delay_s"] or isinstance(backend, HoldBackend):
            return {}
        reported = ((self.info or {}).get("data") or {}).get("action_lead_s") or {}
        out = {}
        for name, delay in cfg["tracking_delay_s"].items():
            if name in cfg["action_lead_s"]:
                model = float(cfg["action_lead_s"][name])
            elif name in reported:
                model = float(reported[name] or 0.0)  # None: the field never moves in the data
            else:
                raise ClientHaltError(
                    f"tracking_delay_s.{name}: neither the server (/info data.action_lead_s) nor action_lead_s says how "
                    f"far the model's {name} leads the measured state already; a deploy_info.json from before it: run "
                    "`apexio-peraction data export-deploy-info` on the training host and restart the server"
                )
            out[name] = (float(delay) - model) * float(cfg["rate_hz"])
            log.info("lead %s: %.3f s tracking delay - %.3f s the model leads by = %+.2f steps", name, delay, model,
                     out[name])  # fmt: skip
        tight = {n: round(s, 2) for n, s in out.items() if math.ceil(s) >= backend.chunk - 1}
        if tight:
            raise ClientHaltError(f"leads {tight} (steps) leave no room in a chunk of {backend.chunk}")
        return out

    @staticmethod
    def _start_pose(cfg: dict, backend) -> tuple:
        """``start_pose`` -> an ``apexio.motion.PosePreset`` over a vector of just its fields (robot units, as
        measured), and that vector's size."""
        if not cfg["start_pose"]:
            return None, 0
        from apexio.motion import PosePreset, StateFieldSlice

        slots, off = {}, 0
        for name, spec in cfg["start_pose"]["fields"].items():
            dim = len(spec.get("target") or ())
            if backend.state_dims.get(name, dim) != dim:
                raise ClientHaltError(
                    f"start_pose.{name} has {dim} values, the server's field has {backend.state_dims[name]}"
                )
            sub = "eef_pose" if cfg["state"][name]["type"] == "pose" else ""  # xyz + rot6d: rotation-aware
            slots[name] = StateFieldSlice(name, slice(off, off + dim), sub)
            off += dim
        try:
            return PosePreset(cfg["start_pose"], slots), off
        except (KeyError, TypeError, ValueError) as e:
            raise ClientHaltError(f"start_pose: {e!r}") from e

    def _prepare(self, state: dict) -> bool:
        """Drive the ``start_pose`` fields from the measured state to their targets on a minimum-jerk trajectory
        (``apexio.motion``, as control's skill poses), the twists at zero. True while on the way; False once there
        (the policy takes over)."""
        from apexio.motion import Trajectory

        names = [f.field.name for f in self.preset.fields]
        vec = np.concatenate([np.asarray(state[n], np.float64).reshape(-1) for n in names])
        if vec.size != self._prep_dim:
            raise ClientHaltError(f"start_pose targets have {self._prep_dim} values, the measured {names} {vec.size}")
        rate = float(self.cfg["rate_hz"])
        if self.estop:  # planned again from where the robot is once the e-stop is released
            self._traj = None
            self._stop_base()
            return True
        if self._traj is None:
            self._traj = Trajectory(self.preset, vec, self.step, rate, min_steps=2)
            self._prep_deadline = time.monotonic() + self.preset.timeout
            self._prep_due = False
            log.info("step %d: to the start pose, %.1f s", self.step, self._traj.steps / rate)
        if self.step >= self._traj.end_step and (self.cfg["dry_run"] or self.preset.within(vec)):
            self._traj = None
            log.info("step %d: start pose reached", self.step)
            return False
        if time.monotonic() > self._prep_deadline:
            far = [f.field.name for f in self.preset.fields if not f.within(vec)]
            raise ClientHaltError(f"start pose not reached within timeout_s {self.preset.timeout:.0f}: {far}")
        target = self._traj.at(self.step)
        if not self.cfg["dry_run"]:
            self.publish(
                {**{f.field.name: target[f.field.state].astype(np.float32) for f in self.preset.fields}, **self._zero}
            )
        return True

    # -- units: policy backend only (load_config refuses them with control)
    def _to_server(self, name: str, v: np.ndarray) -> np.ndarray:
        if name not in self.cfg["units"]:
            return v
        a, b = self.cfg["units"][name]
        return np.clip((v - a) / (b - a), 0.0, 1.0)  # the data stays in [0, 1] (control clips the same way)

    def _to_robot(self, fields: dict) -> dict:
        out = dict(fields)
        for name, (a, b) in self.cfg["units"].items():
            if name in out:
                out[name] = a + out[name] * (b - a)
        return out

    def _harvest(self) -> None:
        if self.pending is None:
            return
        submitted, future, stamp, requested = self.pending
        if not future.done():
            age, timeout = time.monotonic() - submitted, float(self.cfg["request_timeout_s"])
            if age >= timeout:
                raise ClientHaltError(f"no reply {age:.1f} s after the request (request_timeout_s {timeout})")
            return
        self.pending = None
        try:
            start, actions = future.result()
        except Exception as e:  # noqa: BLE001 - any server failure stops the robot
            raise ClientHaltError(f"request failed: {e}") from e
        self.stats.chunks += 1
        latency = time.monotonic() - submitted
        if self.stats.chunks > 1:  # the first request includes the server's warm-up: not a latency sample
            self._latency.append(latency)
        self.stats.latency_ms = latency * 1e3
        self.stats.skipped += max(0, self.step - start)
        self.chunk, self.chunk_stamp = (start, actions), stamp
        if self._record:
            row = {
                "chunk": start,
                "requested": requested,  # the step whose observation (and record_frames images) it was planned on
                "received_step": self.step,
                "latency_ms": round(self.stats.latency_ms, 1),
                "actions": [{k: v.tolist() for k, v in f.items()} for _, f in actions],
            }
            timing = getattr(self.backend, "timing", None)
            if timing:  # fit, send and the server's stages: examples/clients/ros/report.py splits `latency_ms` by them
                row["timing"] = timing
            self._write(row)

    def _current(self):
        if self.chunk is None:
            return None
        i, actions = self.step - self.chunk[0], self.chunk[1]
        if not 0 <= i < len(actions):
            return None
        return self._ahead(actions, i) if self._lead else actions[i]

    @staticmethod
    def _at(actions: list, name: str, x: float) -> np.ndarray:
        """Field ``name`` at the fractional action index ``x``: linear between two actions, the last past the end."""
        last = len(actions) - 1
        x = min(max(x, 0.0), float(last))
        lo = int(x)
        hi, w = min(lo + 1, last), x - lo
        return ((1.0 - w) * actions[lo][1][name] + w * actions[hi][1][name]).astype(np.float32)

    def _ahead(self, actions: list, i: int) -> tuple:
        """Action ``i``, with each led field taken its lead further along the chunk."""
        raw, fields = actions[i]
        raw, fields = raw.copy(), dict(fields)
        for name, steps in self._lead.items():
            value = self._at(actions, name, i + self._lead_on * steps)
            fields[name] = value
            if self._slices[name].stop <= raw.size:
                raw[self._slices[name]] = value
        return raw, fields

    def _planned(self, name: str, n: int | None) -> list:
        """Field ``name`` (1-D) from the action this step executes on, ``n`` steps (None: to the chunk's end), in
        robot units."""
        actions = self.chunk[1]
        i = self.step - self.chunk[0] + self._lead_on * self._lead.get(name, 0.0)
        count = n if n is not None else max(1, int(len(actions) - i))
        return [float(self._to_robot({name: self._at(actions, name, i + k)})[name][0]) for k in range(count)]

    def _hand_speed(self, hand: str | None, state: dict) -> float | None:
        """The measured hand's speed since the last executed step, mm/s (its position: the first three values)."""
        if hand is None:
            return None
        p, prev = np.asarray(state[hand][:3], np.float64), self._hand_prev.get(hand)
        self._hand_prev[hand] = (self.step, p)
        if prev is None or self.step <= prev[0]:
            return None
        return float(np.linalg.norm(p - prev[1])) * float(self.cfg["rate_hz"]) / (self.step - prev[0]) * 1e3

    def _grasp(self, robot: dict, state: dict) -> None:
        """Every ``grasp`` field through its events, on the command and the chunk's plan beyond it."""
        if not self.grasps:
            return
        speeds = {h: self._hand_speed(h, state) for h in {g.hand for g in self.grasps.values() if g.hand}}
        new = self.chunk[0] != self._grasp_chunk
        for name, g in self.grasps.items():
            ahead = self._planned(name, max(g.confirm, 6))
            robot[name] = g(ahead, speeds.get(g.hand), self._planned(name, None) if new else None)
        self._grasp_chunk = self.chunk[0]

    def _lead_published(self, published: bool) -> None:
        """After a step: the lead builds up by half a step when one was published (or computed, in a dry run), and
        falls by one when none was, as the arm closes in on its last command."""
        if self._lead:
            change = 0.5 if published else -1.0
            self._lead_on = min(1.0, max(0.0, self._lead_on + change / self._lead_max))

    def _expire(self, stamp: float) -> None:
        """Drop a chunk planned on an observation older than ``max_age`` (a stall): the scene may have changed."""
        if self.chunk is not None and stamp - self.chunk_stamp > self.max_age:
            log.warning(
                "step %d: dropped the chunk of an observation %.2f s old (max_chunk_age_s %.2f)",
                self.step,
                stamp - self.chunk_stamp,
                self.max_age,
            )
            self.chunk = None

    def _replan(self) -> int:
        """``replan_steps``, or fewer so that the recent worst latency (+ one step) and the largest lead fit in what is
        left."""
        ahead = math.ceil(max([0.0, *self._lead.values()]))
        if self.serial:  # the robot holds during the request: no latency to hide
            return max(1, min(self.replan, len(self.chunk[1]) - ahead))
        room = math.ceil(max(self._latency, default=0.0) * float(self.cfg["rate_hz"])) + 1 + ahead
        return max(1, min(self.replan, len(self.chunk[1]) - room))

    def set_task(self, text: str) -> None:
        """A new task from another thread (``interact``), applied at the next tick with no request in flight."""
        self._task = text

    def _stop_base(self) -> None:
        # Also on a single unsynced tick, so the base brakes for a period; holding the last twist for stale_s is the
        # alternative if that stutters on a real base.
        if self._zero and not self.cfg["dry_run"]:
            self.publish(dict(self._zero))

    def _check(self, fields: dict, state: dict) -> None:
        for name, values in fields.items():
            if not np.isfinite(values).all():
                raise ClientHaltError(f"step {self.step}: {name} is not finite: {values.tolist()}")
        for name, limit in self.cfg["limits"].items():
            a, s = fields[name], state.get(name)
            d = float(np.max(np.abs(a - s))) if s is not None and s.shape == a.shape else float(np.max(np.abs(a)))
            scale = 1.0 + self._lead_on * max(0.0, self._lead.get(name, 0.0))  # the lead's steps are expected
            if d > limit * scale:
                ref = "the measured state" if s is not None and s.shape == a.shape else "zero"
                raise ClientHaltError(
                    f"step {self.step}: {name} is {d:.4f} from {ref}, over its limit {limit}"
                    + (f" x {scale:.2f} for the lead" if scale > 1.0 else "")
                    + f": action {np.round(a, 4).tolist()}"
                )

    def _write(self, row: dict) -> None:
        self._record.write(json.dumps(row) + "\n")
        self._record.flush()

    def _save_frames(self, step: int, images: dict) -> None:
        """``<record_frames>/<step>_<camera>.jpg``: the frames a request was planned on, as sent (before any resize)."""
        import cv2

        for name, rgb in images.items():
            cv2.imwrite(os.path.join(self.cfg["record_frames"], f"{step:06d}_{name}.jpg"), rgb[:, :, ::-1])

    def tick(self) -> None:
        obs, why = self.sync.latest(self.now())
        if obs is None:
            self.stats.stale += 1
            self._stop_base()
            self._lead_published(False)
            self._log_stats(why)
            return
        self.step += 1
        self.stats.steps += 1
        state = {name: obs.values[name] for name in self.backend.state_fields}
        if self.step == 1:
            self._check_dims(state)
        server = {n: self._to_server(n, state[n]) for n in self.backend.state_fields}
        if self.step == 1 and self.info:
            self._warn_against_info(obs, server)
        vector = np.concatenate(list(server.values())).astype(np.float32)
        frame = {
            "step": self.step,
            "state": vector,
            "fields": server,
            "timestamp_ns": int(obs.stamp * 1e9),
            "executed": None,
        }
        self._harvest()
        if self._task is not None and self.pending is None:
            self._switch_task()
        if (self._prep_due or self._traj is not None) and self.pending is None and self._prepare(state):
            self._lead_on = 0.0  # the policy starts from rest at the start pose
            self._log_stats("start pose")
            return
        if not getattr(self.backend, "ready", True):
            self._stop_base()
            self._lead_published(False)
            self._log_stats("no task yet: pick one (--interact)")
            return
        self._expire(obs.stamp)
        if self.chunk is not None:
            self.stats.replan = self._replan()
        if self._due() and self.pending is None:
            self._request(obs, frame)
        action = self._action(obs)
        self._keep(frame)
        if action is None:
            self.stats.starved += 1
            self._lead_published(False)
            self._log_stats("no action for this step yet")
            return
        self._execute(action, state, obs, frame)
        self._log_stats("")

    def _check_dims(self, state: dict) -> None:
        bad = {
            n: (len(v), self.backend.state_dims[n])
            for n, v in state.items()
            if n in self.backend.state_dims and len(v) != self.backend.state_dims[n]
        }
        if bad:
            raise ClientHaltError(f"state dims (topic, server) differ: {bad}")

    def _warn_against_info(self, obs, server: dict) -> None:
        """The first observation against the server's ``/info`` (its data's ranges): warnings only."""
        grippers = (self.info.get("embodiment") or {}).get("grippers") or ()
        skip = set(grippers) if self.cfg["backend"] == "control" else set()  # control converts them, not this
        images = {k: obs.values[k] for k in self.backend.cameras if k in obs.values}
        for warning in check_observation_against_info(self.info, server, images, skip):
            log.warning("step 1: %s", warning)

    def _switch_task(self) -> None:
        text, self._task = self._task, None
        self.backend.set_task(text)
        self.chunk, self.frames = None, []  # the old task's actions are not run on: the next request is the new one
        self._prep_due, self._traj = self.preset is not None, None
        log.info("step %d: task %r", self.step, text)

    def _due(self) -> bool:
        """No chunk, or its replan steps ran: the next request is due."""
        return self.chunk is None or self.step - self.chunk[0] >= self.stats.replan

    def _keep(self, frame: dict) -> None:
        """Into the next request's history, which keeps at most four chunks' worth."""
        self.frames.append(frame)
        if len(self.frames) > 4 * max(self.backend.chunk, 1):
            self.frames = self.frames[-4 * self.backend.chunk :]

    def _request(self, obs, frame: dict) -> None:
        """Send the frames since the last request, this one last, with this step's images."""
        history = [dict(f) for f in self.frames] + [dict(frame)]
        images = {k: obs.values[k] for k in self.backend.cameras}
        self.pending = (
            time.monotonic(),
            self._pool.submit(self.backend.request, self.step, images, history),
            obs.stamp,
            self.step,
        )
        if self._frames_pool is not None:
            self._frames_pool.submit(self._save_frames, self.step, images)
        self.frames = []

    def _action(self, obs):
        """This step's action of the newest chunk; with none (serial: while a request is in flight), wait for the
        request in flight, at most a period before the base stops, then until its deadline."""
        action = None if self.serial and self.pending is not None else self._current()
        if action is None and self.pending is not None:
            future, deadline = self.pending[1], self.pending[0] + float(self.cfg["request_timeout_s"])
            wait([future], timeout=max(0.0, min(1.0 / float(self.cfg["rate_hz"]), deadline - time.monotonic())))
            if not future.done():  # longer than a period: the base must not keep its velocity meanwhile
                self._stop_base()
                wait([future], timeout=max(0.0, deadline - time.monotonic()))
            self._harvest()  # a failure or the timeout: Halt
            self._expire(obs.stamp)
            action = self._current()
        return action

    def _execute(self, action, state: dict, obs, frame: dict) -> None:
        """Snap or grasp, check against the limits, publish (unless dry_run or e-stop), record."""
        raw, fields = action
        robot = self._to_robot(fields)
        for name, snap in self.snaps.items():
            robot[name] = snap(robot[name])
        self._grasp(robot, state)
        self._check({k: robot[k] for k in self.cfg["action"]}, state)
        published = not self.cfg["dry_run"] and not self.estop
        if published:
            self.publish({k: robot[k] for k in self.cfg["action"]})
            self.stats.published += 1
            frame["executed"] = raw
        else:
            self._stop_base()
        if self._record:
            row = {
                "step": self.step,
                "stamp": obs.stamp,
                "chunk": self.chunk[0],
                "published": published,
                "state": {k: v.tolist() for k, v in state.items()},
                "action": {k: robot[k].tolist() for k in self.cfg["action"]},
            }
            if self._lead:  # steps beyond `step - chunk`, per field
                row["lead"] = {n: round(self._lead_on * s, 3) for n, s in self._lead.items()}
            if self.grasps:
                row["grasp"] = {n: "closed" if g.is_closed else "open" for n, g in self.grasps.items()}
            self._write(row)
        self._lead_published(published or self.cfg["dry_run"])

    def _log_stats(self, why: str) -> None:
        t = time.monotonic()
        if t - self.stats.last_log < 5.0:
            return
        s = self.stats
        s.last_log = t
        log.info(
            "step %d: %d published, %d starved, %d stale, %d chunks (last %.0f ms, replan %d, "
            "%d stale actions skipped)%s%s%s",
            self.step,
            s.published,
            s.starved,
            s.stale,
            s.chunks,
            s.latency_ms,
            s.replan,
            s.skipped,
            f", lead {self._lead_on:.0%} of {self._lead_max:.1f} steps" if self._lead else ", lead off",
            " [e-stop]" if self.estop else "",
            f" [{why}]" if why else "",
        )

    def close(self) -> None:
        if self._up:
            self._up.close()
        try:
            if self._zero and not self.cfg["dry_run"]:
                self._publish_now(dict(self._zero))  # straight out: the upsampling stream has stopped
        except Exception:  # noqa: BLE001 - at shutdown the publishers may already be gone
            log.exception("could not send the base a zero twist on exit")
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self._frames_pool is not None:
            self._frames_pool.shutdown(wait=True)
        if self._record:
            self._record.close()
        self.backend.close()


def run(runner: RosClientRunner, ok) -> int:
    """The control loop both ROS adapters run: one tick per period until ``ok()`` turns false or a ``Halt``."""
    period = 1.0 / float(runner.cfg["rate_hz"])
    deadline = time.monotonic()
    try:
        while ok():
            runner.tick()
            deadline += period
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -period:
                deadline = time.monotonic()  # fell more than a period behind (a wait): restart the clock
        return 0
    except ClientHaltError as e:
        log.error("halted, nothing more is published: %s", e)
        return 1
    finally:
        runner.close()


def setup_logging() -> None:
    # force: rospy.init_node points the root logger at its log files, which would hide these lines from the console
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
