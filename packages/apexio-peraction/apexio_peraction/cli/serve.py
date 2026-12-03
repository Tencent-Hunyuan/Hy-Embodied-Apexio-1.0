"""``apexio-peraction serve core`` and ``apexio-peraction serve cognition-sys1``."""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def register(commands: argparse._SubParsersAction) -> None:
    group = commands.add_parser("serve", help="the PerAction inference server, or Cognition-Sys1 on its own")
    targets = group.add_subparsers(dest="target", required=True, metavar="TARGET")

    core = targets.add_parser(
        "core",
        help="PerAction over the policy protocol",
        description="Serve a PerAction run over the policy protocol. Settings: apexio_peraction/configs/serve.yaml, "
        "then --config, then the flags and dotlist overrides below.",
    )
    add_core_arguments(core)
    core.set_defaults(func=serve_core, parser=core)

    sys1 = targets.add_parser(
        "cognition-sys1",
        help="Cognition-Sys1 alone, for a split deployment (another GPU or host)",
        description="PerAction Cognition-Sys1 server (VLM backbone + fusion + compressor).",
    )
    sys1.add_argument("--checkpoint-dir", required=True, help="local run directory or Hugging Face repo_id")
    sys1.add_argument("--checkpoint-file", default=None, help="default: latest checkpoint_step_*.safetensors")
    sys1.add_argument("--device", default="cuda:0")
    sys1.add_argument("--host", default="127.0.0.1")
    sys1.add_argument("--port", type=int, default=8849)
    sys1.set_defaults(func=serve_cognition_sys1, parser=sys1)


def compile_flag(value: str) -> bool:
    from apexio_peraction.inference.compile import parse_compile_enabled

    try:
        return parse_compile_enabled(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def add_core_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="a serve yaml instead of the packaged configs/serve.yaml")
    p.add_argument(
        "--checkpoint-dir",
        default=None,
        help="local run directory or Hugging Face repo_id (e.g. tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin); "
        "else the yaml's checkpoint_dir",
    )
    p.add_argument("--checkpoint-file", default=None, help="one weights file of it (default: the highest step)")
    p.add_argument("--device", default=None, help="the inference device (default: the yaml's device, else cuda:0)")
    p.add_argument(
        "--cognition-sys1-url",
        default=None,
        help="ws:// of an `apexio-peraction serve cognition-sys1` server: Cognition-Sys1 is then not loaded here",
    )
    p.add_argument("--host", default=None, help="the address to bind (default: the yaml's server.host)")
    p.add_argument("--port", type=int, default=None, help="the port (default: the yaml's server.port)")
    p.add_argument("--readiness-token", help=argparse.SUPPRESS)
    p.add_argument(
        "--num-denoise-steps",
        type=int,
        default=None,
        dest="num_denoise_steps",
        help="inference.num_denoise_steps",
    )
    p.add_argument(
        "--compile-enabled",
        type=compile_flag,
        default=None,
        help="optimization.compile.enabled: true or false (the CUDA-graph warm-up)",
    )
    p.add_argument(
        "--inference-horizon",
        type=int,
        default=None,
        dest="inference_horizon",
        help="inference.inference_horizon: actions executed per planned chunk",
    )
    p.add_argument(
        "overrides", nargs="*", help="more OmegaConf dotlist settings, e.g. optimization.compile.enabled=false"
    )


def serve_core(args: argparse.Namespace) -> None:
    from apexio_peraction.serve.core import build_server_from_config, resolve_serve_config

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    try:
        serve_cfg, checkpoint_dir = resolve_serve_config(args)
    except ValueError as exc:
        args.parser.error(str(exc))
    server = build_server_from_config(
        cfg=serve_cfg,
        checkpoint_dir=checkpoint_dir,
        device=serve_cfg.device,
        checkpoint_file=args.checkpoint_file,
        readiness_token=args.readiness_token,
    )
    server.warmup()
    logger.info("PerAction ready: %d denoising steps", serve_cfg.inference.num_denoise_steps)
    server.run(host=serve_cfg.server.host, port=serve_cfg.server.port)


def serve_cognition_sys1(args: argparse.Namespace) -> None:
    from apexio_peraction.serve.cognition_sys1 import CognitionSys1Server
    from apexio_peraction.serve.config import CognitionSys1ServeConfig

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    cfg = CognitionSys1ServeConfig(
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_file=args.checkpoint_file,
        device=args.device,
        host=args.host,
        port=args.port,
    )
    CognitionSys1Server.from_config(cfg).run()
