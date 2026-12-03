"""The packages as a wheel installs them, not the source tree: every file of each package's source directory is
installed, every module imports, and both commands start.

    python -m build --wheel --outdir dist packages/apexio
    python -m build --wheel --outdir dist packages/apexio-peraction
    pip install dist/apexio-*.whl "$(ls dist/apexio_peraction-*.whl)[train]"     # not -e
    python scripts/ci/check_wheels.py
"""

from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {
    "apexio": ROOT / "packages" / "apexio" / "apexio",
    "apexio_peraction": ROOT / "packages" / "apexio-peraction" / "apexio_peraction",
}
COMMANDS = (["apexio", "-h"], ["apexio-peraction", "-h"])


def check_package(name: str, src: Path) -> list[str]:
    pkg = importlib.import_module(name)
    installed = Path(pkg.__file__).resolve().parent
    if installed == src.resolve():
        return [f"{name} is imported from the source tree ({src}): install the wheel, not -e"]
    problems = [
        f"not installed: {name}/{f.relative_to(src)}"
        for f in sorted(src.rglob("*"))
        if f.is_file() and "__pycache__" not in f.parts and not (installed / f.relative_to(src)).is_file()
    ]
    for module in pkgutil.walk_packages(pkg.__path__, name + "."):
        if module.name.endswith(".__main__"):  # runs the command on import
            continue
        try:
            importlib.import_module(module.name)
        except Exception as exc:
            problems.append(f"import {module.name}: {type(exc).__name__}: {exc}")
    return problems


def main() -> int:
    problems = [p for name, src in PACKAGES.items() for p in check_package(name, src)]
    for cmd in COMMANDS:
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            problems.append(f"{' '.join(cmd)} exited {done.returncode}: {done.stderr.strip()[-300:]}")
    for p in problems:
        print(p, file=sys.stderr)
    print(f"{len(problems)} problem(s) in the installed {', '.join(PACKAGES)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
