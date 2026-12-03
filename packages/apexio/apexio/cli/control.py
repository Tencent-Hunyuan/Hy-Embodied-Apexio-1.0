"""``apexio control --profile examples/robots/agibot_g2/profile.yaml``: the control process on the robot-side machine."""

from __future__ import annotations

import logging
from dataclasses import asdict

logger = logging.getLogger(__name__)


def control_info(cfg, policy) -> dict:
    """``GET /info`` on ``health_port``: wire contract, robot layout, policy server and accepted handshake."""
    from apexio.wire import policy as protocol
    from apexio.wire.robot.schema import metadata_to_wire

    pc = cfg.policy
    host, _, port = str(pc.url).removeprefix("ws://").rpartition(":")
    return {
        "info_version": 1,
        "server": "apexio control",
        "wire": metadata_to_wire(policy.metadata),
        "ports": {"wire": cfg.port, "health": cfg.health_port, "stream": cfg.stream_port},
        "image_format": cfg.image_format,
        "task_mode": cfg.task_mode,
        "skills": sorted(cfg.skills),
        "layout": asdict(cfg.layout),
        "policy": {
            "url": pc.url,
            "info": f"http://{host}:{port}{protocol.INFO_PATH}",
            "actions_per_chunk": pc.actions_per_chunk,
            "control_fps": pc.control_fps,
            "handshake": protocol.public_handshake(policy.handshake),
            "capabilities": policy.capabilities,
        },
    }


def main(argv: list | None = None) -> int:
    from apexio.profile import build_profile_parser

    p = build_profile_parser("apexio control", __doc__)
    args = p.parse_args(argv)

    from apexio.control.config import ControlConfig
    from apexio.control.policy_driver import RemotePolicyDriver
    from apexio.control.server import ControlServer
    from apexio.stream.diagnostics import configure_from_env, publish_run

    cfg = ControlConfig.from_profile(args.profile, args.overrides)
    if not cfg.policy.url:
        p.error("control.policy.url is required")
    if cfg.layout is None:
        p.error("control.layout is required")
    configure_from_env(default_dir=cfg.log_dir or None, app="apexio.control")
    pc = cfg.policy
    policy = RemotePolicyDriver(
        pc.url,
        cfg.layout,
        actions_per_chunk=pc.actions_per_chunk,
        control_fps=pc.control_fps,
        future_steps=pc.future_steps,
        vision_predictor=pc.vision_predictor,
        prediction=pc.prediction,
        defer_prediction=True,
        wire_image_format=cfg.image_format,
        request_timeout_s=pc.request_timeout_s,
    )
    server = ControlServer.from_config(cfg, on_action_committed=policy.commit_prediction)
    server.stream.put("meta.policy_capabilities", 0, policy.capabilities)
    publish_run(
        server.stream,
        "control",
        model="peraction",
        policy=asdict(pc),
        embodiment=cfg.layout.embodiment,
        task_mode=cfg.task_mode,
        skills=sorted(cfg.skills),
        transport=cfg.transport,
    )
    logger.info(
        "control policy=%s port=%s vision_predictor=%s prediction=%s",
        pc.url,
        cfg.port,
        pc.vision_predictor,
        pc.prediction,
    )
    server.serve_forever(
        policy,
        health_host=cfg.host,
        health_port=cfg.health_port,
        info=lambda: control_info(cfg, policy),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
