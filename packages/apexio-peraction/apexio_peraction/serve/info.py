"""``GET /info`` of ``apexio-peraction serve core``: server metadata, embodiment conventions, and deploy_info."""

from __future__ import annotations

import os
import re
from typing import Any

import numpy as np

from apexio.wire.policy import INFO_PATH, PROTOCOL_VERSION, public_handshake
from apexio_peraction.config import to_plain
from apexio_peraction.data.deploy_info import load_deploy_info
from apexio_peraction.serve.config import ServeConfig

INFO_VERSION = 1
FRAMES_PREFIX = INFO_PATH + "/frames/"

__all__ = ["FRAMES_PREFIX", "INFO_PATH", "INFO_VERSION", "build_info", "embodiment_summary", "run_name"]


def _version(dist: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(dist)
    except PackageNotFoundError:
        return None


def _plain(value: Any) -> Any:
    value = to_plain(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_name(run_dir: str) -> str:
    """The run directory's name; for a Hugging Face cache snapshot (``models--org--name/snapshots/<commit>``) the repo
    id and commit, rather than the bare commit hash."""
    path = os.path.normpath(run_dir)
    parent, commit = os.path.split(path)
    repo_dir, snapshots = os.path.split(parent)
    repo = os.path.basename(repo_dir)
    if snapshots == "snapshots" and repo.startswith("models--"):
        return f"{repo[len('models--') :].replace('--', '/')}@{commit[:12]}"
    return commit


def embodiment_summary(emb) -> dict:
    return {
        "name": emb.name,
        "state": [[f.name, f.stop - f.start, f.kind] for f in emb.state],
        "action": [[f.name, f.stop - f.start, f.kind] for f in emb.action],
        "grippers": list(emb.grippers),
        "invert": list(emb.invert),
        "relative": list(emb.relative),
        "flip_rotation": list(emb.flip_rotation),
        "masked_state": list(emb.masked_state),
        "cameras": {c.name: {"video": c.video, "merge": c.merge, "pretrain": c.pretrain} for c in emb.cameras},
        "conventions": {
            "units": "the dataset's: `state` is sent in them and `actions` come back in them",
            "pose": "xyz + rot6d, rot6d = the first two columns of the rotation matrix",
            "relative": "the server composes these action fields with the state sent; they come back absolute",
        },
    }


def _state_stats(run_dir: str, emb) -> dict | None:
    from apexio_peraction.data.transforms.normalize import STATS_FILE, load_stats

    path = os.path.join(run_dir, STATS_FILE)
    if not os.path.isfile(path):
        return None
    stats = load_stats(path).get(emb.name + "_state")
    if not stats:
        return None
    keys = [k for k in ("mean", "std", "min", "max", "q01", "q99") if k in stats]
    return {
        "frame": "aligned: invert and flip_rotation applied, masked_state dims pinned (z = (x - mean) / std)",
        "state": {
            f.name: {k: [round(float(x), 6) for x in np.asarray(stats[k]).reshape(-1)[f.start : f.stop]] for k in keys}
            for f in emb.state
        },
    }


def build_info(
    *,
    pong: dict,
    embodiment,
    run_dir: str | None,
    checkpoint_file: str | None,
    serve_cfg: ServeConfig | None = None,
    training_cfg: Any = None,
    cfg: Any = None,
) -> dict:
    from omegaconf import OmegaConf

    source_cfg = training_cfg if training_cfg is not None else cfg

    def sel(key: str) -> Any:
        if source_cfg is None:
            return None
        try:
            return _plain(OmegaConf.select(source_cfg, key, default=None))
        except Exception:
            return None

    step = re.search(r"checkpoint_step_(\d+)\.safetensors$", checkpoint_file or "")
    frames = sel("data.num_frames")
    data = load_deploy_info(run_dir) if run_dir else None
    if data is not None:
        for frame in data.get("frames") or ():
            frame["url"] = FRAMES_PREFIX + frame["file"]
    if serve_cfg is not None:
        num_denoise_steps: Any = serve_cfg.inference.num_denoise_steps
        inference_horizon: Any = serve_cfg.inference.inference_horizon
        compile_enabled: Any = serve_cfg.optimization.compile.enabled
    else:
        num_denoise_steps = sel("inference.num_denoise_steps")
        inference_horizon = sel("inference.inference_horizon")
        compile_enabled = sel("optimization.compile.enabled")
    return {
        "info_version": INFO_VERSION,
        "server": "apexio-peraction serve core",
        "versions": {"apexio-peraction": _version("apexio-peraction"), "policy_protocol": PROTOCOL_VERSION},
        "handshake": public_handshake(pong),
        "checkpoint": {
            "run": run_name(run_dir) if run_dir else None,
            "file": checkpoint_file,
            "step": int(step.group(1)) if step else None,
        },
        "inference": {
            "num_denoise_steps": num_denoise_steps,
            "inference_horizon": inference_horizon,
            "compile": compile_enabled,
            "chunk": None if frames is None else int(frames) - 1,
        },
        "embodiment": embodiment_summary(embodiment) if embodiment is not None else None,
        "normalization": _state_stats(run_dir, embodiment) if run_dir and embodiment is not None else None,
        "data": data,
    }
