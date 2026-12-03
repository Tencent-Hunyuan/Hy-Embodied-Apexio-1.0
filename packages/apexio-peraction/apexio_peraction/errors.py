"""Exception hierarchy for the ``apexio-peraction`` package."""

from __future__ import annotations

__all__ = ["CheckpointError", "ConfigError", "PerActionError"]


class PerActionError(Exception):
    """Base exception for errors raised by ``apexio_peraction``."""


class ConfigError(PerActionError, ValueError):
    """Invalid model, inference, or serving configuration."""


class CheckpointError(PerActionError, ValueError):
    """Invalid, incompatible, or incomplete checkpoint directory or weights file."""
