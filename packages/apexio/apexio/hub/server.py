"""The stream hub: a mirror of control's stream, served to the other components and plugins."""

from __future__ import annotations

import logging
import threading

from apexio.hub.config import HubConfig
from apexio.stream.diagnostics import HealthReporter
from apexio.stream.record import StreamRecorder
from apexio.stream.transport import RemoteStream, StreamServer

logger = logging.getLogger(__name__)


class StreamHub:
    """``RemoteStream`` to control (mirror for reads, ``put`` forwarded) behind a ``StreamServer``."""

    def __init__(self, upstream_url: str, cfg: HubConfig) -> None:
        self.upstream = RemoteStream(
            upstream_url, subscribe=["*"], since="now", token="", realtime_window_s=cfg.realtime_window_s
        )
        self.server = StreamServer(self.upstream, cfg.host, cfg.port, tokens=cfg.tokens)
        self.recorder = None
        if cfg.recording.dir:
            self.recorder = StreamRecorder(
                self.upstream.mirror,
                cfg.recording.dir,
                exclude=cfg.recording.exclude,
                features=cfg.recording.features,
                image_long_side=cfg.recording.image_long_side,
                meta={"role": "hub"},
            )
        self.health = HealthReporter(self.upstream, "hub").add(self.counters)

    @property
    def port(self) -> int:
        return self.server.port

    def start(self) -> StreamHub:
        self.server.start()
        if self.recorder is not None:
            self.recorder.start()
        self.health.start()
        return self

    def counters(self) -> dict:
        out = {
            "hub_rejected_puts": self.server.rejected_puts,
            "hub_skipped_items": self.server.skipped_items,
            "hub_bad_messages": self.server.bad_messages,
            "upstream_reconnects": self.upstream.reconnects,
            "upstream_gaps": sum(self.upstream.gaps.values()),
        }
        if self.recorder is not None:
            out.update(
                recorder_gaps=sum(self.recorder.gaps.values()), recorder_skipped=sum(self.recorder.skipped.values())
            )
        return out

    def stop(self) -> None:
        self.health.stop()
        self.server.stop()
        if self.recorder is not None:
            self.recorder.stop()
        self.upstream.close()


def start_hub_when_ready(upstream_url: str, cfg: HubConfig, stop: threading.Event) -> StreamHub | None:
    """A started ``StreamHub`` once control's stream accepts connections (control opens it after its policy warmed
    up)."""
    waiting = False
    while not stop.is_set():
        try:
            return StreamHub(upstream_url, cfg).start()
        except (ConnectionRefusedError, TimeoutError):
            if not waiting:
                logger.info("waiting for control's stream at %s", upstream_url)
                waiting = True
            stop.wait(1.0)
    return None
