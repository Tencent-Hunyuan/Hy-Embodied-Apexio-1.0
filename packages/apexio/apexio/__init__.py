"""Apexio: stratified embodied runtime with an always-on PerAction core and on-demand Cognition-Sys2 deliberation."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from apexio.errors import ApexioError
from apexio.schema import FIELD_KINDS, VELOCITY_KINDS, FieldSpec

try:
    __version__ = version("apexio")
except PackageNotFoundError:  # pragma: no cover - editable / uninstalled source checkout
    __version__ = "0.1.0"

__all__ = ["ApexioError", "FIELD_KINDS", "FieldSpec", "VELOCITY_KINDS", "__version__"]
