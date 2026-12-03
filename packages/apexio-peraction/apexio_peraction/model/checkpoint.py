"""Checkpoint serialization, format validation, config extraction, and target stats I/O for ``PerActionCore``."""

from __future__ import annotations

import logging
import os

import torch

from apexio_peraction.errors import CheckpointError

logger = logging.getLogger(__name__)

FORMAT_VERSION = "4"  # safetensors metadata ``format_version`` of every weights file this code reads / writes
KEY_PREFIX = "peraction."  # every key of a checkpoint file is ``peraction.<module path>``
# Null tokens belong to optional branches (state dropout, null conditions); a config without the branch drops them.
NULL_TOKENS = ("state_null", "action_null")


def check_format(path: str) -> None:
    """Refuse a weights file of another ``format_version``: this code reads format 4 only."""
    from safetensors import safe_open

    with safe_open(path, "np") as f:
        version = (f.metadata() or {}).get("format_version")
    if version != FORMAT_VERSION:
        raise CheckpointError(f"{path}: checkpoint format_version {version!r}, this code reads {FORMAT_VERSION!r}")


def peraction_params(model_cfg):
    """Return the flat ``PerActionConfig`` mapping from a training config's ``model:`` block.

    Rejects a nested ``model.architecture.*`` config cleanly instead of silently falling back to defaults.
    """
    if model_cfg is None:
        raise CheckpointError("model config is missing")
    if "architecture" in model_cfg and "cognition_sys1" not in model_cfg:
        raise CheckpointError("nested model.architecture.* config is not supported; use flat model.* keys")
    return model_cfg


def load_target_stats(path: str | None, channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel calibrated feature ``(mean, var)`` from ``vision.target_stats`` (a ``{"mean", "var"}`` ``.pt``);
    NaN (with a warning) when no file is given or it is absent, where the checkpoint's buffers replace them."""
    if not path or not os.path.isfile(path):
        logger.warning("target stats %r not found: the checkpoint must provide target_mean / target_var", path)
        nan = torch.full((channels,), float("nan"))
        return nan, nan.clone()
    stats = torch.load(path, map_location="cpu", weights_only=True)
    mean, var = stats["mean"].float(), stats["var"].float()
    if mean.shape != (channels,) or var.shape != (channels,):
        raise ValueError(f"{path}: stats for {tuple(mean.shape)} channels, DINO has {channels}")
    return mean, var


def save_checkpoint(model, path: str, *, state_dict: dict | None = None) -> None:
    """Safetensors of ``state_dict`` (default: ``model.state_dict()``) under ``KEY_PREFIX``, frozen pretrained
    modules left out (``model.checkpoint_excluded_prefixes()``: they are rebuilt from their paths)."""
    from safetensors.torch import save_file

    from apexio_peraction.artifacts import share_like_open

    excluded = model.checkpoint_excluded_prefixes()
    state_dict = model.state_dict() if state_dict is None else state_dict
    seen_ptrs: set[int] = set()
    saved: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if excluded and k.startswith(excluded):
            continue
        t = v.detach().to("cpu").contiguous()
        # Tied weights (e.g. trainable UMT5 shared / embed_tokens) share storage; safetensors refuses aliases.
        if t.data_ptr() in seen_ptrs:
            t = t.clone()
        else:
            seen_ptrs.add(t.data_ptr())
        saved[KEY_PREFIX + k] = t
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # a crash mid-write must not leave a truncated file under the name serve / finetune / pruning trust
    save_file(saved, path + ".tmp", metadata={"format_version": FORMAT_VERSION})
    share_like_open(path + ".tmp")
    os.replace(path + ".tmp", path)


def _skip_rebuilt(model, missing: list, path: str) -> list:
    """``missing`` without what is rebuilt from the pretrained encoders rather than read from the file."""
    excluded = model.checkpoint_excluded_prefixes()
    missing = [k for k in missing if not (excluded and k.startswith(excluded))]
    if model.vision_unfreeze_start is not None:
        vision_missing = [k for k in missing if k.startswith("vision_encoder.")]
        if vision_missing:
            logger.warning(
                "PerActionCore load: %d vision encoder params not in %s, they keep their pretrained weights",
                len(vision_missing),
                path,
            )
            missing = [k for k in missing if not k.startswith("vision_encoder.")]
    return missing


def _skip_fresh(model, missing: list, path: str, fresh: tuple) -> list:
    """``missing`` without the zero-init branches and the ``new_prefixes`` (``fresh``): they keep their init."""
    inactive = [k for k in missing if k.startswith(model.zero_init_prefixes())]
    if inactive:
        logger.warning(
            "PerActionCore load: %d zero-init params not in %s, branch starts inactive: %s",
            len(inactive),
            path,
            sorted({k.rsplit(".", 1)[0] for k in inactive}),
        )
        missing = [k for k in missing if k not in inactive]
    kept = [k for k in missing if fresh and k.startswith(fresh)]
    if kept:
        logger.warning(
            "PerActionCore load: %d params not in %s keep their fresh init: %s",
            len(kept),
            path,
            sorted({k.rsplit(".", 1)[0] for k in kept}),
        )
        missing = [k for k in missing if k not in kept]
    return missing


def load_checkpoint(model, path: str, strict: bool = True, new_prefixes: tuple[str, ...] = ()) -> None:
    """``new_prefixes`` (warm start only): module paths that keep their fresh init; the file's entries under them
    are dropped, so a checkpoint with a different Cognition-Sys1 (pool <-> register) does not clash."""
    from safetensors.torch import load_file

    from apexio_peraction.model.cognition_sys1 import RemoteCognitionSys1

    check_format(path)
    fresh = tuple(new_prefixes)
    state = {k[len(KEY_PREFIX) :] if k.startswith(KEY_PREFIX) else k: v for k, v in load_file(path).items()}
    state = {k: v for k, v in state.items() if not (fresh and k.startswith(fresh))}
    if isinstance(model.cognition_sys1, RemoteCognitionSys1):  # the Cognition-Sys1 server loads those weights
        state = {k: v for k, v in state.items() if not k.startswith("cognition_sys1.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = _skip_rebuilt(model, missing, path)
    unexpected = [k for k in unexpected if k not in NULL_TOKENS]
    missing = _skip_fresh(model, missing, path, fresh)
    if strict and (missing or unexpected):
        hint = (
            " (pretrained checkpoints trained without readout omit readout.*; "
            "pass training.init_weights_new_prefixes=[readout.])"
            if missing and not unexpected and all(k.startswith("readout.") for k in missing)
            else ""
        )
        raise RuntimeError(f"PerActionCore load failed: missing={missing[:10]} unexpected={unexpected[:10]}{hint}")
