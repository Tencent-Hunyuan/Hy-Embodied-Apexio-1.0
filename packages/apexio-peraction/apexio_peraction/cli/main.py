"""``apexio-peraction`` command line (package ``apexio-peraction``); ``-h`` after any command lists its options.

apexio-peraction serve core --checkpoint-dir RUN [--port 8848] [...]       PerAction inference server
apexio-peraction serve cognition-sys1 --checkpoint-dir RUN [--port 8849]   standalone Cognition-Sys1 server
apexio-peraction data stats --embodiment E --data-root D --stats-out S.safetensors
apexio-peraction data export-deploy-info --embodiment E --data-root D --out RUN
apexio-peraction checkpoint init PRE/model.safetensors INIT.safetensors --embodiment E [--model M]
apexio-peraction train [hydra overrides]                                    post-training (the ``[train]`` extra)
"""

from __future__ import annotations

import argparse
import sys

from apexio_peraction import __version__
from apexio_peraction.cli import checkpoint, data, serve

PROG = "apexio-peraction"
HELP_FLAGS = {"-h", "--help"}
TRAIN_DESCRIPTION = """\
Post-training under torchrun, one process per GPU (needs the [train] extra). Everything after `train` goes to Hydra as
overrides of configs/train.yaml: embodiment= is required, and --config-dir <pretrained directory> model=<name> builds
a released checkpoint's model. Hydra's own flags (--cfg job, --hydra-help) pass through. Recipes and budgets:
docs/agent/post_train.md in the repository.

example (8 GPUs, from a checkpoint sliced with `apexio-peraction checkpoint init`):
  torchrun --nproc_per_node 8 -m apexio_peraction.cli train --config-dir PRE model=M embodiment=robotwin_joint14 \\
    data=robotwin data.data_root=DATA data.normalization_stats_path=stats.safetensors \\
    training.init_weights_path=init.safetensors 'training.init_weights_new_prefixes=[readout.]'
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description="PerAction: serving, data preparation and post-training.")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    serve.register(commands)
    data.register(commands)
    checkpoint.register(commands)
    commands.add_parser(
        "train",
        help="post-training under torchrun; the rest of the line is Hydra overrides (needs the [train] extra)",
        usage="%(prog)s [--config-dir DIR] embodiment=E [model=M] [data=D] [KEY=VALUE ...]",
        description=TRAIN_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Hydra composes the config before its own --help, so a bare help request stops at the missing embodiment=.
    if argv[:1] == ["train"] and not HELP_FLAGS & set(argv[1:]):
        from apexio_peraction.cli.train import main as hydra_main

        sys.argv = [f"{PROG} train", *argv[1:]]  # hydra reads its overrides from sys.argv
        hydra_main()
        return 0
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
