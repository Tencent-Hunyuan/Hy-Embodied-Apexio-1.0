"""Typed inference and optimization configuration dataclasses (Layer 3, no server bind keys)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from apexio_peraction.config import reject_unknown, to_plain
from apexio_peraction.errors import ConfigError
from apexio_peraction.inference.compile import parse_compile_enabled

__all__ = [
    "CompileConfig",
    "CompileStageConfig",
    "InferenceConfig",
    "OptimizationConfig",
]


@dataclass(frozen=True)
class InferenceConfig:
    num_denoise_steps: int = 4
    inference_horizon: int | None = None
    prediction_steps: int = 1

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> InferenceConfig:
        d = dict(to_plain(data) or {})
        reject_unknown("serve.inference", d, (f.name for f in fields(cls)))
        cfg = cls(**d)
        steps = int(cfg.num_denoise_steps)
        horizon = None if cfg.inference_horizon is None else int(cfg.inference_horizon)
        pred_steps = int(cfg.prediction_steps)
        if steps <= 0:
            raise ConfigError(f"inference.num_denoise_steps must be positive, got {steps}")
        if horizon is not None and horizon <= 0:
            raise ConfigError(f"inference.inference_horizon must be positive, got {horizon}")
        if pred_steps <= 0:
            raise ConfigError(f"inference.prediction_steps must be positive, got {pred_steps}")
        return cls(num_denoise_steps=steps, inference_horizon=horizon, prediction_steps=pred_steps)


@dataclass(frozen=True)
class CompileStageConfig:
    enabled: bool = True
    torch_mode: str = "reduce-overhead"
    dynamic: bool = False

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any] | None, *, where: str = "serve.optimization.compile"
    ) -> CompileStageConfig:
        d = dict(to_plain(data) or {})
        reject_unknown(where, d, (f.name for f in fields(cls)))
        cfg = cls(**d)
        return cls(enabled=bool(cfg.enabled), torch_mode=str(cfg.torch_mode), dynamic=bool(cfg.dynamic))


@dataclass(frozen=True)
class CompileConfig:
    enabled: bool = True
    prefix: CompileStageConfig = field(default_factory=CompileStageConfig)
    denoise: CompileStageConfig = field(default_factory=CompileStageConfig)
    prediction: CompileStageConfig = field(default_factory=CompileStageConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> CompileConfig:
        d = dict(to_plain(data) or {})
        reject_unknown("serve.optimization.compile", d, (f.name for f in fields(cls)))
        raw_enabled = d.pop("enabled", True)
        enabled = False if raw_enabled is None else parse_compile_enabled(raw_enabled)
        return cls(
            enabled=enabled,
            prefix=CompileStageConfig.from_dict(d.get("prefix"), where="serve.optimization.compile.prefix"),
            denoise=CompileStageConfig.from_dict(d.get("denoise"), where="serve.optimization.compile.denoise"),
            prediction=CompileStageConfig.from_dict(d.get("prediction"), where="serve.optimization.compile.prediction"),
        )


@dataclass(frozen=True)
class OptimizationConfig:
    bf16_weights: bool = True
    compile: CompileConfig = field(default_factory=CompileConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> OptimizationConfig:
        d = dict(to_plain(data) or {})
        reject_unknown("serve.optimization", d, (f.name for f in fields(cls)))
        raw_compile = d.pop("compile", None)
        bf16 = bool(d.get("bf16_weights", True))
        return cls(bf16_weights=bf16, compile=CompileConfig.from_dict(raw_compile))
