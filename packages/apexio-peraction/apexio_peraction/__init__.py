"""PerAction: always-on perception-action-prediction core and Cognition-Sys1 training & serving package."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from apexio_peraction.errors import CheckpointError, ConfigError, PerActionError

if TYPE_CHECKING:
    from apexio_peraction.inference.engine import InferenceResult, PerActionInferenceEngine
    from apexio_peraction.model.config import PerActionConfig
    from apexio_peraction.model.core import PerActionCore

try:
    __version__ = version("apexio-peraction")
except PackageNotFoundError:  # pragma: no cover - editable / uninstalled source checkout
    __version__ = "0.1.0"

__all__ = [
    "CheckpointError",
    "ConfigError",
    "InferenceResult",
    "PerActionConfig",
    "PerActionCore",
    "PerActionError",
    "PerActionInferenceEngine",
    "__version__",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "InferenceResult": ("apexio_peraction.inference.engine", "InferenceResult"),
    "PerActionConfig": ("apexio_peraction.model.config", "PerActionConfig"),
    "PerActionCore": ("apexio_peraction.model.core", "PerActionCore"),
    "PerActionInferenceEngine": ("apexio_peraction.inference.engine", "PerActionInferenceEngine"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value
    return value
