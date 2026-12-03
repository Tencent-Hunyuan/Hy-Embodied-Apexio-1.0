"""``apexio cognition-sys2 --profile P``: Cognition-Sys2 deliberation and robot-side supervision.

It reads events and keyframes from the stream hub and writes one command per decision. With
``cognition_sys2.mode=external`` (or ``shadow``) it also serves the Cognition-Sys2 gateway
(docs/protocols/cognition_sys2_gateway.md): run it next to the hub then, and let the external Cognition-Sys2 connect.
"""

from __future__ import annotations

import dataclasses
import os
import signal
import threading
from pathlib import Path


def main(argv=None):
    from apexio.profile import build_profile_parser, hub_url

    p = build_profile_parser("apexio cognition-sys2", __doc__, stream=True)
    args = p.parse_args(argv)
    from apexio.cognition_sys2.config import CognitionSys2Config
    from apexio.cognition_sys2.decider import CognitionSys2Decider
    from apexio.cognition_sys2.oneshot import OneShotDecider
    from apexio.cognition_sys2.supervisor import CognitionSys2Supervisor

    cfg = CognitionSys2Config.from_profile(args.profile, args.overrides)
    notes = Path(cfg.notes).read_text(encoding="utf-8") if cfg.notes else ""
    decider: CognitionSys2Decider | None = None
    gateway = None
    if cfg.mode in ("oneshot", "shadow"):
        if not cfg.model or not cfg.base_url:
            p.error("cognition_sys2.model and cognition_sys2.base_url are required")
        decider = OneShotDecider(
            model=cfg.model,
            timeout_s=cfg.timeout_s,
            base_url=cfg.base_url,
            api_key=os.environ.get(cfg.api_key_env) or "EMPTY",
            reasoning_effort=cfg.reasoning_effort,
            notes=notes,
        )
    token = os.environ.get(cfg.gateway.token_env) if cfg.mode != "oneshot" else None  # optional
    from apexio.stream.diagnostics import HealthReporter, configure_from_env, publish_run
    from apexio.stream.transport import RemoteStream

    configure_from_env(app="apexio.cognition_sys2")
    stream = RemoteStream(
        args.stream or hub_url(args.profile, args.overrides),
        subscribe=[
            "system.event",
            "control.report",
            "control.goal",
            "control.lane",
            "meta.session",
            "meta.skills.*",
            "obs.state",
            "obs.image.*",
            "diagnostics.health",
        ],
        since="now",
        realtime_window_s=60,
    )
    if cfg.mode != "oneshot":
        from apexio.cognition_sys2.gateway import (
            DecisionAuditLedger,
            GatewayDecider,
            ShadowDecider,
            build_gateway_prompt,
        )

        gateway = GatewayDecider(
            stream,
            token=token,
            host=cfg.gateway.host,
            port=cfg.gateway.port,
            prompt_text=build_gateway_prompt(notes),
            decision_timeout_s=cfg.gateway.decision_timeout_s,
            on_lease_loss=cfg.gateway.on_lease_loss,
            ledger=DecisionAuditLedger(cfg.gateway.ledger_dir) if cfg.gateway.ledger_dir else None,
            shadow=cfg.mode == "shadow",
        )
        decider = gateway if cfg.mode == "external" else ShadowDecider(decider, gateway)
    publish_run(stream, "cognition_sys2", cognition_sys2=dataclasses.asdict(cfg))
    session = CognitionSys2Supervisor(stream, decider, period_s=cfg.period_s)
    stop = threading.Event()

    def counters():
        return {
            "loop_errors": session.errors,
            "hub_reconnects": stream.reconnects,
            **({"decision_timeouts": gateway.timeouts} if gateway else {}),
        }

    health = HealthReporter(stream, "cognition_sys2", on_superseded=lambda _: stop.set()).add(counters)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    if gateway is not None:
        gateway.bind(session).start()
    session.start()
    health.start()
    try:
        stop.wait()
    finally:
        health.stop()
        if gateway is not None:
            gateway.close()
        session.close()
        stream.close()
    return 0
