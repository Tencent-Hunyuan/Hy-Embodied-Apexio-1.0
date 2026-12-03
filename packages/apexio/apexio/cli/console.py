"""``apexio console --profile P``: operator console process entry point."""

from __future__ import annotations

from dataclasses import replace


def main(argv: list | None = None) -> int:
    from apexio.console.config import ConsoleConfig
    from apexio.console.server import build_server
    from apexio.profile import build_profile_parser, hub_url
    from apexio.stream.diagnostics import configure_from_env

    p = build_profile_parser("apexio console", __doc__, stream=True)
    p.add_argument("--session", default=None, help="offline: a recorded session directory instead of the hub")
    a = p.parse_args(argv)
    configure_from_env(default_dir=None, app="apexio.console")
    cfg = ConsoleConfig.from_profile(a.profile, a.overrides)
    if a.session:
        cfg = replace(cfg, session_dir=a.session)
    else:
        stream_url = a.stream or cfg.stream_url or (hub_url(a.profile, a.overrides) if a.profile else "")
        cfg = replace(cfg, stream_url=stream_url)
    build_server(cfg).serve()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
