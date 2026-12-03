"""``apexio hub --profile P``: the stream hub that trigger / cognition_sys2 / console / plugins connect to.

It mirrors every channel of the control process (``control.stream_port``, loopback) and serves the mirror. Writes
pass the hub's checks (writable channels, value types, ``hub.tokens``) and go on to control, which owns the stream;
they reach subscribers when control's copy comes back. Fan-out, authentication and recording run here, so control
pays one serialization per item whatever subscribes. Start it after ``apexio control``: it waits for control's
stream, and reconnects when control restarts (subscribers see a ``gap``).
"""

from __future__ import annotations

import logging
import signal
import threading

from apexio.hub.config import HubConfig
from apexio.hub.server import start_hub_when_ready
from apexio.stream.diagnostics import publish_run

logger = logging.getLogger(__name__)


def main(argv: list | None = None) -> int:
    from apexio.profile import build_profile_parser, upstream_url
    from apexio.stream.diagnostics import configure_from_env

    p = build_profile_parser("apexio hub", __doc__)
    args = p.parse_args(argv)
    cfg = HubConfig.from_profile(args.profile, args.overrides)
    configure_from_env(app="apexio.hub")
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    url = upstream_url(args.profile, args.overrides)
    hub = start_hub_when_ready(url, cfg, stop)
    if hub is None:
        return 0
    publish_run(hub.upstream, "hub", upstream=url, host=cfg.host, port=hub.port, recording_dir=cfg.recording.dir)
    logger.info("apexio stream hub: ws://%s:%d (mirrors %s)", cfg.host, hub.port, url)
    try:
        stop.wait()
    finally:
        hub.stop()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
