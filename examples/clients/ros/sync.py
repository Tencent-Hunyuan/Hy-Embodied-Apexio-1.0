"""Observation timestamp synchronization and live topic probing for the ROS example client."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

import messages
import numpy as np

log = logging.getLogger("apexio.ros")


@dataclass
class Observation:
    stamp: float  # capture time of the trigger camera, seconds
    values: dict  # sync key -> RGB image or state vector


class ObservationSynchronizer:
    """Pairs the newest trigger-camera frame with, for every other source, the message nearest to it in time.

    Stamps are capture times (``header.stamp``; arrival time for messages without a header). An observation is
    refused when the trigger frame is older than ``stale_s`` or any source has nothing within its tolerance.
    """

    def __init__(self, cfg: dict, depth: int = 64) -> None:
        self.trigger = cfg["sync"]["trigger"]
        self.stale_s = float(cfg["sync"]["stale_s"])
        self.constants = {k: np.float32(s["value"]) for k, s in cfg["state"].items() if s["type"] == "constant"}
        self.tolerance = {
            k: float(s.get("tolerance_s", cfg["sync"]["tolerance_s"]))
            for group in ("cameras", "state")
            for k, s in cfg[group].items()
            if s["type"] != "constant"
        }
        self._buf = {k: deque(maxlen=depth) for k in self.tolerance}
        self._lock = threading.Lock()
        self.stamped: dict = {}  # key -> whether its messages carry a header stamp (else arrival time is used)

    def put(self, key: str, stamp: float, value) -> None:
        with self._lock:
            self._buf[key].append((stamp, value))

    def latest(self, now: float) -> tuple:
        with self._lock:
            buf = {k: list(v) for k, v in self._buf.items()}
        if not buf[self.trigger]:
            return None, f"no {self.trigger} frame yet"
        t, image = buf[self.trigger][-1]
        if now - t > self.stale_s:
            return None, f"{self.trigger} frame is {now - t:.2f} s old (stale_s {self.stale_s})"
        values = {**self.constants, self.trigger: image}
        for key, items in buf.items():
            if key == self.trigger:
                continue
            if not items:
                return None, f"no {key} message yet"
            stamp, value = min(items, key=lambda it: abs(it[0] - t))
            if abs(stamp - t) > self.tolerance[key]:
                return (
                    None,
                    f"{key} is {stamp - t:+.3f} s off the {self.trigger} frame (tolerance {self.tolerance[key]})",
                )
            values[key] = value
        return Observation(t, values), ""


def feed(sync: ObservationSynchronizer, entries: list, msg, arrival: float) -> None:
    """A subscription callback: decode ``msg`` once per sync key it feeds."""
    header = getattr(msg, "header", None)
    stamp = messages.stamp_s(header.stamp) if header is not None else 0.0
    for key, kind, spec in entries:
        sync.stamped[key] = bool(stamp)
        sync.put(key, stamp or arrival, messages.read(kind, msg, spec))


def probe(cfg: dict, sync: ObservationSynchronizer, now, ok, seconds: float, every: float = 2.0) -> int:
    """``--probe``: no server, nothing published. Every ``every`` s, one line per source (rate, stamp source, age,
    offset to the trigger frame, what it decodes to) and whether an observation would sync. 0 if the last one did."""
    topics = {k: s["topic"] for group in ("cameras", "state") for k, s in cfg[group].items() if s["type"] != "constant"}
    end, why = time.monotonic() + seconds, "no check ran"
    while ok() and time.monotonic() < end:
        time.sleep(every)
        t = now()
        with sync._lock:
            buf = {k: list(v) for k, v in sync._buf.items()}
        trigger = buf[sync.trigger][-1][0] if buf[sync.trigger] else None
        lines = []
        for key, items in buf.items():
            if not items:
                lines.append(f"  {key:<20} {topics[key]:<44} no message")
                continue
            stamps = [s for s, _ in items]
            span = stamps[-1] - stamps[0]
            rate = (len(stamps) - 1) / span if span > 0 else 0.0
            off = "-" if trigger is None else f"{min(stamps, key=lambda s: abs(s - trigger)) - trigger:+.3f}"
            v = items[-1][1]
            what = f"{v.shape[0]}x{v.shape[1]} RGB" if v.ndim == 3 else f"{np.round(v, 4).tolist()}"
            lines.append(
                f"  {key:<20} {topics[key]:<44} {rate:6.1f} Hz  {'header' if sync.stamped.get(key) else 'arrival'}"
                f"  age {t - stamps[-1]:+.3f} s  off {off} s  {what}"
            )
        obs, why = sync.latest(t)
        log.info(
            "check (key, topic, rate, stamp, age = now - stamp, off = nearest stamp - trigger frame, value):\n%s\n"
            "  -> %s",
            "\n".join(lines),
            "an observation syncs" if obs else f"no observation: {why}",
        )
    return 0 if why == "" else 1
