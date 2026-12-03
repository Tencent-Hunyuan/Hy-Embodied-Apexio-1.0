"""The model of a finetune or a resume, built from the checkpoint's own run directory.

``training.finetune_checkpoint_path`` / ``training.resume_checkpoint_path`` name a run directory (or one weights file
of it). The training-side twin of ``inference/loader.py``, kept apart so training never imports deployment
code.
"""

from __future__ import annotations

import logging
import os

from omegaconf import DictConfig, OmegaConf, open_dict

from apexio_peraction.artifacts import latest_weights

logger = logging.getLogger(__name__)

_ARCH_IDENTITY_KEYS = (("cognition_sys1.kind", "model.cognition_sys1.kind=<checkpoint value>"),)
_SHOWN_VALUE_LEN = 110


def _split_source(source: str) -> tuple[str, str | None]:
    source = os.fspath(source)
    if not source.endswith(".safetensors"):
        return source, None
    if not os.path.isfile(source):
        raise FileNotFoundError(f"no such weights file: {source}")
    weights = os.path.abspath(source)
    return os.path.dirname(weights), weights


def _leaves(node, prefix: str = "") -> dict:
    out: dict = {}
    for key, value in (node or {}).items():
        if isinstance(value, dict) and value:
            out.update(_leaves(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def _shown(value) -> str:
    text = repr(value)
    return text if len(text) <= _SHOWN_VALUE_LEN else text[: _SHOWN_VALUE_LEN - 3] + "..."


def _announce(line: str, level: int = logging.INFO) -> None:
    logger.log(level, line)
    print(line, flush=True)


def diff_model_cfgs(checkpoint_model, live_model) -> tuple[list, list, list]:
    checkpoint = _leaves(OmegaConf.to_container(checkpoint_model, resolve=True) or {})
    live = _leaves(OmegaConf.to_container(live_model, resolve=True) or {})
    changed = sorted(
        (key, checkpoint[key], value) for key, value in live.items() if key in checkpoint and checkpoint[key] != value
    )
    live_only = sorted((key, value) for key, value in live.items() if key not in checkpoint)
    checkpoint_only = sorted((key, value) for key, value in checkpoint.items() if key not in live)
    return changed, live_only, checkpoint_only


def _refuse_other_architecture(checkpoint_model, live_model, checkpoint_dir: str) -> None:
    config_file = os.path.join(checkpoint_dir, "config.yaml")
    for key, fix in _ARCH_IDENTITY_KEYS:
        checkpoint_value = OmegaConf.select(checkpoint_model, key, default=None)
        live_value = OmegaConf.select(live_model, key, default=None)
        if checkpoint_value is None or live_value is None or checkpoint_value == live_value:
            continue
        raise ValueError(
            f"finetune: model.{key} is {live_value!r} in the live config and {checkpoint_value!r} in {config_file}. This key "
            "picks the module classes the checkpoint's weights belong to, so it is the one key a finetune cannot "
            f"override: the merged model would match no weights file. Set `{fix}` to the checkpoint's value, or point "
            "training.finetune_checkpoint_path at a checkpoint of the architecture to train."
        )


def merge_checkpoint_model_cfg(checkpoint_cfg: DictConfig, cfg: DictConfig, checkpoint_dir: str) -> DictConfig:
    checkpoint_model = OmegaConf.select(checkpoint_cfg, "model", default=None)
    live_model = OmegaConf.select(cfg, "model", default=None)
    if checkpoint_model is None:
        logger.warning(
            "[finetune] %s/config.yaml has no model section: the live cfg.model builds as it is", checkpoint_dir
        )
        return live_model
    if live_model is None:
        return checkpoint_model
    _refuse_other_architecture(checkpoint_model, live_model, checkpoint_dir)
    changed, live_only, checkpoint_only = diff_model_cfgs(checkpoint_model, live_model)
    _announce(
        f"[finetune] model config = {os.path.join(checkpoint_dir, 'config.yaml')} with the live cfg.model over it: "
        f"{len(changed)} changed, {len(live_only)} live-only, {len(checkpoint_only)} from the checkpoint only"
    )
    for key, was, now in changed:
        _announce(f"[finetune]   model.{key}: {_shown(was)} (checkpoint) -> {_shown(now)} (live)")
    for key, value in live_only:
        logger.debug("[finetune]   live-only model.%s = %s", key, _shown(value))
    for key, value in checkpoint_only:
        logger.debug("[finetune]   from-checkpoint model.%s = %s", key, _shown(value))
    with open_dict(cfg):
        cfg.model = OmegaConf.merge(checkpoint_model, live_model)
    return cfg.model


def warn_live_model_cfg_ignored(checkpoint_cfg: DictConfig, cfg: DictConfig, checkpoint_dir: str) -> None:
    checkpoint_model = OmegaConf.select(checkpoint_cfg, "model", default=None)
    live_model = OmegaConf.select(cfg, "model", default=None)
    if checkpoint_model is None or live_model is None:
        return
    changed = diff_model_cfgs(checkpoint_model, live_model)[0]
    if not changed:
        return
    _announce(
        f"[resume] the live cfg.model differs from {os.path.join(checkpoint_dir, 'config.yaml')} on {len(changed)} key(s). "
        "A resume continues the checkpoint's run: its values are used and the live ones IGNORED (a new run whose "
        "config overrides the checkpoint's starts with training.finetune_checkpoint_path):",
        logging.WARNING,
    )
    for key, was, now in changed:
        _announce(
            f"[resume]   model.{key}: {_shown(was)} (checkpoint) used, {_shown(now)} (live) ignored",
            logging.WARNING,
        )


def build_architecture_from_checkpoint_dir(
    checkpoint_dir: str, *, weights_required: bool, override_cfg: DictConfig = None
):
    from apexio_peraction.model.cognition_sys1 import use_run_processor
    from apexio_peraction.model.core import PerActionCore

    run_dir, weights = _split_source(checkpoint_dir)
    mode = "finetune" if weights_required else "resume"
    config_file = os.path.join(run_dir, "config.yaml")
    checkpoint_cfg = OmegaConf.load(config_file)
    if override_cfg is not None:
        model_cfg = merge_checkpoint_model_cfg(checkpoint_cfg, override_cfg, run_dir)
    else:
        model_cfg = OmegaConf.select(checkpoint_cfg, "model", default=None)
    if model_cfg is None:
        raise ValueError(
            f"neither {config_file} nor the live run config has a `model:` section to build the model from: point "
            f"training.{mode}_checkpoint_path at a run directory this trainer wrote (its config.yaml has one)"
        )
    logger.info("[%s] building the model from the run directory %s", mode, run_dir)
    use_run_processor(model_cfg, run_dir)
    architecture = PerActionCore.from_config(model_cfg)
    if weights_required:
        weights = weights or latest_weights(run_dir, purpose="finetuning")
        _announce(f"[{mode}] loading pretrained weights: {weights}")
        architecture.load_checkpoint(weights)
        print(f"[{mode}] pretrained weights loaded OK", flush=True)
    return architecture, checkpoint_cfg
