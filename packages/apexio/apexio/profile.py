"""Deployment profile: one YAML file, one section per component, overridden by ``section.key=value`` arguments.

Each component reads only its own section into its ``*Config`` dataclass, where the defaults live. Values in
overrides are parsed as YAML (``trigger.gate=false``, ``control.port=9001``, ``control.policy.prediction=false``).
Relative paths in a section are resolved against the profile's directory by the component's config.
Credentials are never in the profile: a section names the environment variable that holds them.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

SECTIONS = ("control", "hub", "trigger", "cognition_sys2", "console")
HUB_PORT = 9100  # hub.port: where trigger / cognition_sys2 / console / plugins connect
UPSTREAM_PORT = 9101  # control.stream_port: control's own loopback stream, read only by the hub


def reject_unknown(where: str, data: Mapping[str, Any], known: Iterable[str]) -> None:
    """Raise ``ValueError`` when ``data`` contains keys not listed in ``known``."""
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}")


def parse_overrides(items: Iterable[str]) -> dict:
    """``["control.policy.url=h:1", "trigger.gate=false"]`` -> nested dict keyed by section."""
    out: dict = {}
    for item in items:
        key, sep, raw = item.partition("=")
        parts = key.strip().split(".")
        if not sep or len(parts) < 2 or not all(parts):
            raise ValueError(f"override must be section.key=value, got {item!r}")
        if parts[0] not in SECTIONS:
            raise ValueError(f"unknown profile section {parts[0]!r} in {item!r}; sections are {SECTIONS}")
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"override {item!r} conflicts with another override")
        node[parts[-1]] = yaml.safe_load(raw) if raw.strip() else ""
    return out


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_profile_section(path: str | None, section: str, overrides: Iterable[str] = ()) -> tuple[dict, Path | None]:
    """The ``section`` dict of the profile at ``path`` (``None``: defaults only) with overrides applied,
    and the directory relative paths resolve against."""
    if section not in SECTIONS:
        raise ValueError(f"unknown profile section {section!r}")
    data: dict = {}
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: a profile is a mapping of sections")
        unknown = sorted(set(data) - set(SECTIONS))
        if unknown:
            raise ValueError(f"{path}: unknown sections {unknown}; sections are {SECTIONS}")
    over = parse_overrides(overrides).get(section, {})
    merged = _merge(data.get(section) or {}, over)
    return merged, (Path(path).resolve().parent if path else None)


def build_profile_parser(prog: str, description: str, *, stream: bool = False) -> argparse.ArgumentParser:
    """The argument parser every component shares: ``--profile`` and ``section.key=value`` overrides."""
    p = argparse.ArgumentParser(prog=prog, description=description)
    p.add_argument("--profile", default=None, help="deployment profile (YAML, one section per component)")
    if stream:
        p.add_argument("--stream", default=None, help="stream hub ws://host:port (default: the profile's hub)")
    p.add_argument("overrides", nargs="*", metavar="section.key=value", help="override profile values")
    return p


def hub_url(profile: str | None, overrides: Iterable[str] = ()) -> str:
    """The hub address from the profile: where trigger / cognition_sys2 / console connect by default."""
    hub, _ = load_profile_section(profile, "hub", overrides)
    host = str(hub.get("host", "127.0.0.1"))
    return f"ws://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{int(hub.get('port', HUB_PORT))}"


def upstream_url(profile: str | None, overrides: Iterable[str] = ()) -> str:
    """Control's own stream (loopback): the hub mirrors it."""
    control, _ = load_profile_section(profile, "control", overrides)
    return f"ws://127.0.0.1:{int(control.get('stream_port', UPSTREAM_PORT))}"
