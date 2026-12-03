"""``apexio trigger --profile P``: Event Trigger — compare PerAction's predictions with reality and wake Cognition-Sys2.

The optional Router gate model calls never block observation processing.
"""

from __future__ import annotations

import dataclasses
import os
import signal
import threading


def main(argv=None):
    from apexio.profile import build_profile_parser, hub_url

    p = build_profile_parser("apexio trigger", __doc__, stream=True)
    args = p.parse_args(argv)
    from apexio.trigger.config import TriggerConfig
    from apexio.trigger.engine import TriggerEngine

    cfg = TriggerConfig.from_profile(args.profile, args.overrides)
    from apexio.stream.diagnostics import HealthReporter, configure_from_env, publish_run
    from apexio.stream.transport import RemoteStream

    configure_from_env(app="apexio.trigger")
    gate = None
    if cfg.gate.enabled:
        from apexio.trigger.gate import VisualWakeGate

        if not cfg.gate.base_url:
            p.error("trigger.gate.base_url is required while trigger.gate.enabled is true")
        gate = VisualWakeGate(
            model=cfg.gate.model,
            timeout_s=cfg.gate.timeout_s,
            base_url=cfg.gate.base_url,
            api_key=os.environ.get(cfg.gate.api_key_env) or "EMPTY",
        )
    stream = RemoteStream(
        args.stream or hub_url(args.profile, args.overrides),
        subscribe=[
            "meta.session",
            "meta.skills.*",
            "meta.trigger_config",
            "meta.policy_capabilities",
            "control.goal",
            "control.lane",
            "policy.*",
            "obs.image.*",
            "obs.state",
            "diagnostics.health",
        ],
        since="now",
    )
    engine = TriggerEngine(stream, gate, **cfg.engine_kwargs())
    stop = threading.Event()
    health = HealthReporter(stream, "trigger", on_superseded=lambda _: stop.set()).add(
        lambda: {"loop_errors": engine.loop_errors, "gate_errors": engine.errors, "hub_reconnects": stream.reconnects}
    )
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    publish_run(stream, "trigger", trigger=dataclasses.asdict(cfg))
    engine.publish_config()
    engine.start()
    health.start()
    try:
        stop.wait()
    finally:
        health.stop()
        engine.stop()
        stream.close()
    return 0
