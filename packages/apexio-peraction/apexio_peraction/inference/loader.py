"""A run directory (local or Hugging Face repo) loaded for inference: its ``config.yaml`` builds the model."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from apexio_peraction.artifacts import is_pretrained_dir, latest_weights, resolve_artifact_dir
from apexio_peraction.errors import CheckpointError
from apexio_peraction.model.cognition_sys1 import use_run_processor
from apexio_peraction.model.core import PerActionCore

logger = logging.getLogger(__name__)

__all__ = ["cast_params", "load_from_checkpoint_dir", "resolve_run_dir"]


def cast_params(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Cast floating parameters to ``dtype`` (deploy ``bf16_weights``). Buffers (target stats) stay fp32."""
    for param in model.parameters():
        if param.is_floating_point() and param.dtype != dtype:
            param.data = param.data.to(dtype)


def resolve_run_dir(
    checkpoint_dir: str | os.PathLike[str],
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Resolve a post-trained run directory (local path or HF repo ID) and guard against raw pose100 base repos."""
    root = resolve_artifact_dir(
        checkpoint_dir, revision=revision, cache_dir=cache_dir, local_files_only=local_files_only
    )
    if is_pretrained_dir(root):
        raise CheckpointError(
            f"{checkpoint_dir!r} is a pose100 pretrained base checkpoint (no robot embodiment or normalization stats). "
            "Slice and post-train it first (`apexio-peraction checkpoint init ...` + `apexio-peraction train ...`), "
            "use a post-trained checkpoint (e.g. 'tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin'), "
            "or load the backbone directly with `PerActionCore.from_pretrained(...)`."
        )
    if not (root / "config.yaml").is_file():
        raise FileNotFoundError(f"{root} has no config.yaml: not a run directory of this trainer")
    return root


def load_from_checkpoint_dir(
    checkpoint_dir: str | os.PathLike[str],
    device: str = "cuda",
    checkpoint_file: str | None = None,
    cognition_sys1_client=None,
    param_dtype: torch.dtype | None = None,
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> tuple[DictConfig, PerActionCore]:
    """Load training config and ``PerActionCore`` in eval mode on ``device`` from a local or HF run directory."""
    root = resolve_run_dir(checkpoint_dir, revision=revision, cache_dir=cache_dir, local_files_only=local_files_only)
    run_cfg = OmegaConf.load(root / "config.yaml")
    assert isinstance(run_cfg, DictConfig)
    weights = str(root / checkpoint_file) if checkpoint_file is not None else latest_weights(str(root))
    logger.info("PerAction weights: %s", weights)

    use_run_processor(run_cfg.model, str(root))
    model = PerActionCore.from_config(
        run_cfg.model, cognition_sys1_client=cognition_sys1_client, load_readout_teacher=False
    )
    model.load_checkpoint(weights)
    if param_dtype is not None:
        cast_params(model, param_dtype)
    model.to(torch.device(device)).eval()
    logger.info("PerAction ready on %s", device)
    return run_cfg, model
