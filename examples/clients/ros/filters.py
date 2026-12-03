"""Output smoothing and gripper post-processing filters for the ROS example client."""

from __future__ import annotations

import logging
import math
import threading
import time

import numpy as np

log = logging.getLogger("apexio.ros")


class Upsampler:
    """``publish_hz`` commands for controllers that want a steady high-rate stream.

    Each new target is reached linearly over one step (1 / ``rate_hz``) from where the command was when it came in,
    then repeated until the next one, so a target is reached at the end of its step (as LeRobot's
    ``ActionInterpolator`` and G2's resampling do) and a hold (no observation, e-stop, a wait) repeats the last one.
    The first target is sent as is. A pose's rot6d is blended linearly; ``messages.write`` re-orthonormalises it.
    """

    def __init__(self, publish, rate_hz: float, publish_hz: float) -> None:
        self._publish, self._step_s, self._period = publish, 1.0 / float(rate_hz), 1.0 / float(publish_hz)
        self._lock = threading.Lock()
        self._from: dict = {}
        self._to: dict = {}
        self._t0 = 0.0
        self._stop = threading.Event()
        self._thread = None

    def _at(self, t: float) -> dict:
        a = (t - self._t0) / self._step_s
        return {
            k: v if a >= 1 or k not in self._from else self._from[k] + a * (v - self._from[k])
            for k, v in self._to.items()
        }

    def set(self, fields: dict) -> None:
        t = time.monotonic()
        with self._lock:
            self._from = self._at(t)
            self._to = {**self._to, **{k: np.asarray(v, np.float32) for k, v in fields.items()}}
            self._t0 = t
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="apexio-upsample", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        deadline = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                out = self._at(time.monotonic())
            try:
                self._publish(out)
            except Exception:  # noqa: BLE001 - a dead publisher (shutdown): stop streaming, the main loop decides
                log.exception("publishing at publish_hz failed: the stream stops")
                return
            deadline += self._period
            delay = deadline - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            else:
                deadline = time.monotonic()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class GripperSnapFilter:
    """``snap.<field>``: a one-sided Schmitt trigger on a gripper command in robot units (as the G2 client's).

    Past ``threshold`` towards ``to`` the command becomes ``to`` (fully closed, a firm grasp), and stays there while
    the model keeps it closed. It follows the model again once the command opens by ``release`` from its most closed
    value, and snaps again only after opening by ``release`` and closing past ``threshold``: without that the grasp
    could not open, or would chatter around the threshold. Fed every executed step in order."""

    def __init__(self, threshold: float, to: float, release: float) -> None:
        self.sign = 1.0 if to > threshold else -1.0  # the closing direction
        self.t, self.to, self.release = self.sign * float(threshold), float(to), float(release)
        self.latched, self.level, self.peak = False, 0.0, None  # most closed while latched; most open since release

    def __call__(self, v: np.ndarray) -> np.ndarray:
        c = self.sign * float(v[0])  # closedness: larger is more closed
        if self.latched:
            if self.level - c >= self.release:
                self.latched, self.peak = False, c
                return v
            self.level = max(self.level, c)
        elif c > self.t and (self.peak is None or c - self.peak >= self.release):
            self.latched, self.level, self.peak = True, c, None
        else:
            self.peak = c if self.peak is None else min(self.peak, c)
            return v
        return np.float32([self.to]) if c > self.t else v


GRASP_KEYS = {"closed", "opened", "close_above", "open_below", "open_floor", "confirm", "hand", "still_mm_s",
              "lockout_s", "open_on_plan"}  # fmt: skip


class GraspStateMachine:
    """``grasp.<field>``: a gripper as two events, close and open, with thresholds designed per task from the data's
    grasps (``tools/inspect_server.py --grippers``; docs/agent/deploy.md, "The gripper logic").

    Values are closedness, the share of the way from ``opened`` (0) to ``closed`` (1), both in robot units. Each step
    gets this step's command and the chunk's next planned ones (``ahead``) and the measured hand's speed:

    * close: the command reaches ``close_above`` and the plan confirms it (the first ``confirm`` values of
      ``ahead`` at or above): the command is ``closed`` until an open, wherever the object stops the fingers;
    * hold: everything above the open threshold is ignored. The hold level is the most the plan reached while closed;
    * open: the command falls to ``open_below`` x the hold level (at least ``open_floor``), confirmed the same way,
      while ``hand`` moves under ``still_mm_s``: the command is ``opened``. With ``open_on_plan``, also once that many
      chunks in a row planned to go below it while the hand is still: a model that keeps postponing its release;
    * after an open, no close for ``lockout_s``; while open otherwise, the command follows the model.
    """

    def __init__(self, closed: float, opened: float, close_above: float, open_below: float, open_floor: float = 0.0,
                 confirm: int = 3, hand: str | None = None, still_mm_s: float | None = None, lockout_s: float = 0.5,
                 open_on_plan: int = 0, rate_hz: float = 15.0) -> None:  # fmt: skip
        self.closed_v, self.opened_v = float(closed), float(opened)
        self.close_above, self.open_below, self.open_floor = float(close_above), float(open_below), float(open_floor)
        self.confirm, self.hand = int(confirm), hand
        self.still = None if still_mm_s is None else float(still_mm_s)
        self.lockout, self.open_on_plan = int(math.ceil(float(lockout_s) * float(rate_hz))), int(open_on_plan)
        self.is_closed, self.hold, self.since_open, self.planned = False, 0.0, self.lockout, 0

    def closedness(self, v: float) -> float:
        return (float(v) - self.opened_v) / (self.closed_v - self.opened_v)

    def threshold(self) -> float:
        """The closedness an open has to fall to, for the grasp in hand."""
        return max(self.open_below * self.hold, self.open_floor)

    def __call__(self, ahead: list, speed: float | None, plan: list | None = None) -> np.ndarray:
        """``ahead``: this step's command and the next planned ones, robot units; ``speed``: the hand's, mm/s (None:
        not known yet); ``plan``: the rest of a chunk that took over at this step. Returns the command to send."""
        c = [self.closedness(v) for v in ahead]
        self.since_open += 1
        if not self.is_closed:
            if self.since_open > self.lockout and all(x >= self.close_above for x in c[: self.confirm]):
                self.is_closed, self.hold, self.planned = True, max(c), 0
                return np.float32([self.closed_v])
            if self.since_open <= self.lockout:
                return np.float32([self.opened_v])
            return np.float32([float(ahead[0])])
        self.hold = max(self.hold, max(c[:2]))
        below = self.threshold()
        if plan is not None:
            self.planned = self.planned + 1 if min(self.closedness(v) for v in plan) <= below else 0
        still = self.still is None or (speed is not None and speed < self.still)
        confirmed = all(x <= below for x in c[: self.confirm])
        if still and (confirmed or (self.open_on_plan > 0 and self.planned >= self.open_on_plan)):
            self.is_closed, self.since_open = False, 0
            return np.float32([self.opened_v])
        return np.float32([self.closed_v])
