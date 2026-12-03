"""Typed serving configuration dataclasses matching ``configs/serve.yaml`` (Layer 4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from apexio_peraction.config import reject_unknown, to_plain
from apexio_peraction.errors import ConfigError
from apexio_peraction.inference.config import InferenceConfig, OptimizationConfig

__all__ = [
    "CognitionSys1ServeConfig",
    "ServeConfig",
    "ServerBindConfig",
]


@dataclass(frozen=True)
class ServerBindConfig:
    host: str = "127.0.0.1"
    port: int = 8848

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ServerBindConfig:
        d = dict(to_plain(data) or {})
        reject_unknown("serve.server", d, (f.name for f in fields(cls)))
        cfg = cls(**d)
        return cls(host=str(cfg.host), port=int(cfg.port))


@dataclass(frozen=True)
class ServeConfig:
    checkpoint_dir: str | None = None
    device: str = "cuda:0"
    cognition_sys1_url: str | None = None
    server: ServerBindConfig = field(default_factory=ServerBindConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ServeConfig:
        d = dict(to_plain(data) or {})
        d.pop("defaults", None)
        reject_unknown("serve", d, (f.name for f in fields(cls)))
        server = ServerBindConfig.from_dict(d.pop("server", None))
        inference = InferenceConfig.from_dict(d.pop("inference", None))
        optimization = OptimizationConfig.from_dict(d.pop("optimization", None))
        ckpt = d.get("checkpoint_dir")
        url = d.get("cognition_sys1_url")
        return cls(
            checkpoint_dir=None if not ckpt else str(ckpt),
            device=str(d.get("device") or "cuda:0"),
            cognition_sys1_url=None if not url else str(url),
            server=server,
            inference=inference,
            optimization=optimization,
        )

    @classmethod
    def from_yaml(cls, path: str | Path | None = None, overrides: list[str] | None = None) -> ServeConfig:
        from omegaconf import OmegaConf

        yaml_path = Path(path) if path else Path(__file__).resolve().parents[1] / "configs" / "serve.yaml"
        raw = OmegaConf.load(yaml_path)
        if "defaults" in raw:
            OmegaConf.update(raw, "defaults", OmegaConf.create([]), merge=False)
        if overrides:
            raw = OmegaConf.merge(raw, OmegaConf.from_dotlist(overrides))
        return cls.from_dict(to_plain(raw))


@dataclass(frozen=True)
class CognitionSys1ServeConfig:
    checkpoint_dir: str
    checkpoint_file: str | None = None
    device: str = "cuda:0"
    host: str = "127.0.0.1"
    port: int = 8849

    def __post_init__(self) -> None:
        if not self.checkpoint_dir:
            raise ConfigError("cognition_sys1 serve requires checkpoint_dir")
