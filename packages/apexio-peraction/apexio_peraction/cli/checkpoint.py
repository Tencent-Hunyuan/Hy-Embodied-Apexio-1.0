"""``apexio-peraction checkpoint init``."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from apexio_peraction.cli.data import EMBODIMENT_HELP


def register(commands: argparse._SubParsersAction) -> None:
    group = commands.add_parser("checkpoint", help="a pretrained checkpoint, sliced to a robot")
    actions = group.add_subparsers(dest="action", required=True, metavar="ACTION")

    p = actions.add_parser(
        "init",
        help="slice pose100 pretrained weights to a robot body",
        description="Slice a pretrained PerAction checkpoint (pose100) to a robot body embodiment.",
    )
    p.add_argument(
        "src",
        help="a pretrained directory's model.safetensors, the local pretrained directory, or its Hugging Face repo_id "
        "(e.g. tencent/Hy-Embodied-Apexio-1.0-s-hy05)",
    )
    p.add_argument("dst")
    p.add_argument("--embodiment", required=True, help=EMBODIMENT_HELP)
    p.add_argument(
        "--model",
        default=None,
        help="the model the run trains (a yaml or a configs/model name, defaults merged): image size, horizon; "
        "default: the pretrained directory's model/<name>.yaml",
    )
    p.set_defaults(func=init, parser=p)


def _resolve_pretrained_src(src: str) -> tuple[Path, Path]:
    """Return ``(weights_file, pretrained_dir)`` from a safetensors file, local directory, or HF repo_id."""
    from apexio_peraction.artifacts import find_pretrained_weights, resolve_artifact_dir

    candidate = Path(src).expanduser()
    if candidate.is_file():
        weights = candidate.resolve()
        return weights, weights.parent
    pretrained_dir = resolve_artifact_dir(src)
    return find_pretrained_weights(pretrained_dir), pretrained_dir


def init(args: argparse.Namespace) -> None:
    from safetensors.torch import load_file, save_file

    from apexio_peraction.artifacts import share_like_open
    from apexio_peraction.data.embodiment import load_embodiment
    from apexio_peraction.model.checkpoint import FORMAT_VERSION
    from apexio_peraction.train.pretrain_slicing import build_slot_map, model_geometry, slice_cameras, slice_state_dict

    weights_path, pretrained_dir = _resolve_pretrained_src(args.src)
    if args.model is None:
        found = sorted(pretrained_dir.glob("model/*.yaml"))
        if len(found) != 1:
            args.parser.error(f"--model: the pretrained directory has {len(found)} model/*.yaml; name the model")
        args.model = str(found[0])
    if os.path.exists(args.dst):
        raise FileExistsError(args.dst)
    emb = load_embodiment(args.embodiment)
    sliced = slice_cameras(slice_state_dict(load_file(str(weights_path)), emb), emb, **model_geometry(args.model))
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    meta = {
        "format_version": FORMAT_VERSION,
        "sliced_from": weights_path.name,
        "embodiment": emb.name,
        "pretrained_dir": str(pretrained_dir),
        "action_map": str(build_slot_map(emb, "action")),
        "state_map": str(build_slot_map(emb, "state")),
        "cameras": str({c.name: c.pretrain for c in emb.cameras}),
    }
    save_file(sliced, args.dst, metadata=meta)
    share_like_open(args.dst)
    print(f"wrote {args.dst} ({len(sliced)} tensors)")
