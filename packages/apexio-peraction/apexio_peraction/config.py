"""Shared configuration helpers across ``apexio_peraction`` layers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from apexio_peraction.errors import ConfigError

__all__ = ["get_cfg", "reject_unknown", "to_plain"]


def get_cfg(config: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping (dict / OmegaConf DictConfig) or attribute container.

    Returns ``default`` only when ``config`` is ``None`` or ``key`` is absent; an explicit ``None``
    value stored under ``key`` returns ``None``.
    """
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    if hasattr(config, key):
        return getattr(config, key)
    getter = getattr(config, "get", None)
    return default if getter is None else getter(key, default)


def to_plain(data: Any) -> Any:
    """Convert an OmegaConf ``DictConfig`` / ``ListConfig`` to plain Python containers."""
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf

        if isinstance(data, (DictConfig, ListConfig)):
            return OmegaConf.to_container(data, resolve=True)
    except ImportError:  # pragma: no cover
        pass
    return data


def reject_unknown(where: str, data: Mapping[str, Any], known: Iterable[str]) -> None:
    """Raise :class:`ConfigError` (a ``ValueError`` subclass) when ``data`` has keys outside ``known``."""
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")
