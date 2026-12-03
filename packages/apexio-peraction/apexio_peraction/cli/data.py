"""``apexio-peraction data stats`` and ``apexio-peraction data export-deploy-info``."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

EMBODIMENT_HELP = "a packaged embodiment name (configs/embodiment) or a yaml"


def register(commands: argparse._SubParsersAction) -> None:
    group = commands.add_parser("data", help="a dataset's normalization stats, a run's deploy_info")
    actions = group.add_subparsers(dest="action", required=True, metavar="ACTION")

    p = actions.add_parser(
        "stats", help="write a dataset's normalization stats", description="Write normalization stats"
    )
    p.add_argument("--embodiment", required=True, help=EMBODIMENT_HELP)
    p.add_argument("--data-root", required=True)
    p.add_argument("--stats-out", required=True, help="a .safetensors path")
    p.add_argument("--target-fps", type=float, default=15.0, help="data.target_fps (default 15)")
    p.add_argument("--horizon", type=int, default=15, help="data.num_frames - 1 (default 15)")
    p.set_defaults(func=write_stats, parser=p)

    p = actions.add_parser(
        "export-deploy-info",
        help="write deploy_info.json into a run trained before training wrote it",
        description="Write deploy_info into a run directory",
    )
    p.add_argument("--embodiment", required=True, help=EMBODIMENT_HELP)
    p.add_argument("--data-root", required=True, help="the LeRobot v3 dataset the run was trained on")
    p.add_argument("--out", required=True, help="the run directory")
    p.add_argument("--target-fps", type=float, default=15.0, help="data.target_fps (default 15)")
    p.set_defaults(func=export_deploy_info, parser=p)


def write_stats(args: argparse.Namespace) -> None:
    from apexio_peraction.data.embodiment import load_embodiment
    from apexio_peraction.data.lerobot import build_stats
    from apexio_peraction.data.transforms.normalize import save_stats

    if not args.stats_out.endswith(".safetensors"):
        args.parser.error("--stats-out must end in .safetensors")
    logging.basicConfig(level=logging.INFO)
    emb = load_embodiment(args.embodiment)
    stats = build_stats(args.data_root, emb, target_fps=args.target_fps, horizon=args.horizon)
    fps = float(json.loads((Path(args.data_root) / "meta" / "info.json").read_text())["fps"])
    save_stats(args.stats_out, stats, {"step": max(1, int(round(fps / args.target_fps))), "horizon": args.horizon})
    for name in (emb.name, emb.name + "_state"):
        print(f"{args.stats_out} [{name}] n={stats[name]['count']} std min={stats[name]['std'].min():.5f}")


def export_deploy_info(args: argparse.Namespace) -> None:
    from apexio_peraction.data.deploy_info import DEPLOY_INFO_FILE, build_deploy_info, save_deploy_info
    from apexio_peraction.data.embodiment import load_embodiment

    logging.basicConfig(level=logging.INFO)
    info, frames = build_deploy_info(args.data_root, load_embodiment(args.embodiment), target_fps=args.target_fps)
    save_deploy_info(args.out, info, frames)
    print(f"{args.out}/{DEPLOY_INFO_FILE}: {len(info['instructions'])} instructions, {len(frames)} frames")
