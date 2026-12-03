"""Dependency rules between the two packages, and G5: the apexio package runs without torch."""

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APEXIO, PERACTION = ROOT / "packages" / "apexio" / "apexio", ROOT / "packages" / "apexio-peraction" / "apexio_peraction"
COMPONENTS = ("control", "hub", "trigger", "cognition_sys2", "console")


def imports(root: Path):
    paths = [root] if root.is_file() else root.rglob("*.py")
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                yield path, [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                yield path, [node.module]


def test_apexio_never_imports_peraction_or_torch():
    bad = [
        (p.relative_to(ROOT), m)
        for p, mods in imports(APEXIO)
        for m in mods
        if m.split(".")[0] in ("apexio_peraction", "torch")
    ]
    assert not bad


def test_components_only_meet_through_stream():
    bad = []
    for p, mods in imports(APEXIO):
        rel = p.relative_to(APEXIO).parts
        if rel[0] not in COMPONENTS:
            continue
        for m in mods:
            parts = m.split(".")
            if parts[0] == "apexio" and len(parts) > 1 and parts[1] in COMPONENTS and parts[1] != rel[0]:
                bad.append((p.relative_to(ROOT), m))
    assert not bad


# Within apexio: foundations never import service components.
FOUNDATIONS = {
    "errors": (),
    "schema": (),
    "wire": ("apexio.wire", "apexio.errors"),
    "motion": (),
    "profile": (),
    "stream": ("apexio.stream", "apexio.wire", "apexio.errors"),
    "routing": ("apexio.routing", "apexio.stream"),
}


def test_foundations_do_not_import_components():
    bad = []
    for p, mods in imports(APEXIO):
        top = p.relative_to(APEXIO).parts[0].removesuffix(".py")
        if top not in FOUNDATIONS:
            continue
        for m in mods:
            own = m == "apexio." + top or m.startswith(f"apexio.{top}.")
            if m.split(".")[0] == "apexio" and not own and not m.startswith(FOUNDATIONS[top]):
                bad.append((p.relative_to(ROOT), m))
    assert not bad


# What a user copies out of examples/ must stay inside the public API docs/guides/extending.md promises.
PUBLIC = ("apexio.wire", "apexio.stream", "apexio.motion")


def test_examples_use_only_the_public_api():
    bad = [
        (p.relative_to(ROOT), m)
        for p, mods in imports(ROOT / "examples")
        for m in mods
        if m.split(".")[0] == "apexio" and not m.startswith(PUBLIC)
    ]
    assert not bad


PERACTION_LAYERS = {
    "_vendor": 0,
    "errors": 0,
    "artifacts": 1,
    "config": 1,
    "model": 2,
    "data": 3,
    "inference": 4,
    "serve": 5,
    "train": 5,
    "cli": 6,
}


def test_peraction_layers_only_import_downwards():
    bad = []
    for p, mods in imports(PERACTION):
        rel = p.relative_to(PERACTION).parts
        src = rel[0] if len(rel) > 1 else p.stem
        if src not in PERACTION_LAYERS:
            continue
        for m in mods:
            parts = m.split(".")
            if parts[0] != "apexio_peraction" or len(parts) < 2 or parts[1] == src:
                continue
            if PERACTION_LAYERS.get(parts[1], 0) >= PERACTION_LAYERS[src]:
                bad.append((p.relative_to(ROOT), m))
    assert not bad


def _is_module(root: Path, name: str) -> bool:
    rel = Path(*name.split(".")[1:]) if "." in name else None
    return rel is None or (root / rel).with_suffix(".py").is_file() or (root / rel / "__init__.py").is_file()


def test_every_first_party_import_names_a_module():
    """Lazy imports inside functions run only on their path: a wrong module name there passes every other test."""
    roots = {"apexio": APEXIO, "apexio_peraction": PERACTION}
    sources = (APEXIO, PERACTION, ROOT / "tests", ROOT / "tools", ROOT / "examples", ROOT / "scripts")
    bad = [
        (p.relative_to(ROOT), m)
        for src in sources
        for p, mods in imports(src)
        if not {"_vendor", "internal", "legacy"} & set(p.parts)
        for m in mods
        if m.split(".")[0] in roots and not _is_module(roots[m.split(".")[0]], m)
    ]
    assert not bad


def test_apexio_components_keep_cli_inside_apexio_cli():
    bad = [
        p.relative_to(ROOT)
        for comp in COMPONENTS
        for name in ("cli.py", "__main__.py")
        if (p := APEXIO / comp / name).exists()
    ]
    assert not bad


def test_cognition_sys2_deciders_are_independent():
    sys2 = APEXIO / "cognition_sys2"
    oneshot_imports = {m for _, mods in imports(sys2 / "oneshot.py") for m in mods}
    gateway_imports = {m for _, mods in imports(sys2 / "gateway.py") for m in mods}
    assert "apexio.cognition_sys2.gateway" not in oneshot_imports
    assert "apexio.cognition_sys2.oneshot" not in gateway_imports


def test_peraction_uses_only_the_wire_and_schema_from_apexio():
    bad = [
        (p.relative_to(ROOT), m)
        for p, mods in imports(PERACTION)
        for m in mods
        if m.split(".")[0] == "apexio" and not m.startswith(("apexio.wire", "apexio.schema"))
    ]
    assert not bad


def test_apexio_entry_points_do_not_load_torch():
    code = (
        "import sys\n"
        "import apexio.cli, apexio.cli.inspect, apexio.cli.control, apexio.control.server, apexio.control.pipeline,"
        " apexio.control.policy_driver, apexio.cli.hub, apexio.cli.trigger, apexio.cli.cognition_sys2,"
        " apexio.cognition_sys2.oneshot, apexio.cli.console, apexio.console.server,"
        " apexio.wire.policy\n"
        'assert "torch" not in sys.modules, sorted(m for m in sys.modules if m.startswith("torch"))\n'
    )
    env = {**os.environ, "PYTHONPATH": str(APEXIO.parent)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=ROOT)
