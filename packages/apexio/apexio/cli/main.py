"""``apexio`` command line.

    apexio control         --profile P [section.key=value ...]   robot side: Robot Protocol v2 front end, control
    apexio hub             --profile P [...]                     robot side: the stream hub every other process uses
    apexio trigger         --profile P [--stream URL] [...]      robot side: Event Trigger (prediction vs reality -> wake)
    apexio cognition-sys2  --profile P [--stream URL] [...]      API / cloud: Cognition-Sys2 deliberation + supervision
    apexio console         --profile P [--stream URL | --session DIR] [...]
    apexio inspect         ...                                   recordings and live hubs, see ``apexio inspect -h``

The PerAction server runs separately (``apexio-peraction serve core``, package ``apexio-peraction``).
"""

from __future__ import annotations

import argparse
import importlib
import sys

from apexio import __version__

PROG = "apexio"

COMMANDS: dict[str, tuple[str, str]] = {
    "control": ("apexio.cli.control", "robot side: Robot Protocol v2 front end, policy driver, lanes, commands"),
    "hub": ("apexio.cli.hub", "robot side: stream hub (fan-out, tokens, recording)"),
    "trigger": ("apexio.cli.trigger", "robot side: Event Trigger (prediction vs reality -> wake)"),
    "cognition-sys2": ("apexio.cli.cognition_sys2", "Cognition-Sys2 deliberation, supervision, and gateway"),
    "console": ("apexio.cli.console", "operator console UI (timeline, cameras, instructions, e-stop)"),
    "inspect": ("apexio.cli.inspect", "inspect live hubs and recorded sessions from the terminal"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Apexio: stratified embodied runtime (pass -h after any command for its options).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, (_, help_text) in COMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "-V", "--version"):
        parser = build_parser()
        if not argv:
            parser.print_help()
            return 0
        parser.parse_args(argv)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        build_parser().error(f"unknown command {cmd!r} (choose from {', '.join(COMMANDS)})")
    module_name, _ = COMMANDS[cmd]
    return int(importlib.import_module(module_name).main(rest) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
