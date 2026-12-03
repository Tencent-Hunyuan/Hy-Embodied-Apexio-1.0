"""Process identity and health: ``publish_run`` writes ``meta.run.<role>`` once at startup; ``HealthReporter``
periodically writes the counters for which "any growth means there is a problem" into ``diagnostics.health``.

Convention: a source reports only quantities that increase monotonically and stay unchanged in normal operation
(dropped frames, mismatches, exceptions, reconnects ...). Normal throttling / dropping (cooldown etc.) does not go
here. The judgement is made in :mod:`timeline` (``counter`` / ``role_silent`` / ``role_restarted``); this module is
only responsible for sampling and publishing; sources are registered only where each process is assembled.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from apexio.stream.types import HealthRecord

logger = logging.getLogger(__name__)

PROCESS_STARTED_NS = time.time_ns()
"""Start time of this process (at import); shared by ``HealthRecord.started_ns`` and ``meta.run.*``."""

Source = Callable[[], Mapping[str, int]]
_REPO = Path(__file__).resolve().parent


def _git_rev(path: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def publish_run(stream, role: str, **info: Any) -> dict:
    """Write one ``meta.run.<role>`` item at process startup (and log one line): which code and configuration produced
    this log / recording."""
    meta = {
        "role": role,
        "pid": os.getpid(),
        "started_ns": PROCESS_STARTED_NS,
        "git": {"apexio": _git_rev(_REPO)},
        **info,
    }
    try:
        stream.put(f"meta.run.{role}", int(stream.head_step() or 0), meta)
    except ConnectionError as exc:
        logger.warning("meta.run.%s not published: %s", role, exc)
    logger.info("run %s", role, extra={"run": meta})
    return meta


class HealthReporter:
    def __init__(self, stream, role: str, *, on_superseded: Callable[[HealthRecord], None] | None = None) -> None:
        self.stream, self.role = stream, role
        self._sources: list[Source] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None
        # Single-instance roles (cognition_sys2 / trigger): two of them on one hub issue duplicate commands, so the
        # older one leaves as soon as it sees a newer same-role record. Needs ``diagnostics.health`` subscribed.
        self.on_superseded = on_superseded
        self._peers = stream.channel("diagnostics.health").cursor("now") if on_superseded else None
        self._warned: set = set()

    def add(self, fn: Source) -> HealthReporter:
        self._sources.append(fn)
        return self

    def snapshot(self) -> dict:
        out: dict = {}
        for fn in self._sources:
            try:
                out.update({str(k): int(v) for k, v in fn().items()})
            except Exception:  # one broken source must not bring down the reporting
                logger.exception("health source %r failed", fn)
        return out

    def publish(self) -> HealthRecord | None:
        rec = HealthRecord(self.role, PROCESS_STARTED_NS, self.snapshot())
        try:
            self.stream.put("diagnostics.health", int(self.stream.head_step() or 0), rec)
        except ConnectionError:  # nothing is resent for the time of a disconnect; timeline will see role_silent
            return None
        return rec

    def start(self) -> HealthReporter:
        self._th = threading.Thread(target=self._run, name=f"apexio-health-{self.role}", daemon=True)
        self._th.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=2.0)

    def check_peers(self) -> None:
        for item in self._peers.poll() if self._peers is not None else ():
            rec = item.value
            if not isinstance(rec, HealthRecord) or rec.role != self.role or rec.started_ns == PROCESS_STARTED_NS:
                continue
            if rec.started_ns in self._warned:
                continue
            self._warned.add(rec.started_ns)
            newer = rec.started_ns > PROCESS_STARTED_NS
            logger.warning(
                "another %s on this hub (started %s, this one %s): %s",
                self.role,
                time.strftime("%H:%M:%S", time.localtime(rec.started_ns / 1e9)),
                time.strftime("%H:%M:%S", time.localtime(PROCESS_STARTED_NS / 1e9)),
                "this older instance exits" if newer else "the older one should exit; kill it if it stays",
            )
            if newer and self.on_superseded is not None:
                self.on_superseded(rec)

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            self.check_peers()
            self.publish()
