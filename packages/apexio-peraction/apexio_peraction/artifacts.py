"""Shared checkpoint artifact naming, discovery, and Hugging Face Hub resolution used across layers."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from apexio_peraction.errors import CheckpointError

logger = logging.getLogger(__name__)

WEIGHTS_PREFIX = "checkpoint_step_"
STATE_PREFIX = "accel_state_step_"
MODEL_WEIGHTS = "model.safetensors"
PRETRAINED_WEIGHTS = MODEL_WEIGHTS  # a pretrained directory: this file and model/<name>.yaml, no config.yaml
_WEIGHTS_NAME = re.compile(rf"^{WEIGHTS_PREFIX}(\d+)\.safetensors$")

__all__ = [
    "MODEL_WEIGHTS",
    "PRETRAINED_WEIGHTS",
    "STATE_PREFIX",
    "WEIGHTS_PREFIX",
    "find_pretrained_weights",
    "is_pretrained_dir",
    "latest_weights",
    "resolve_artifact_dir",
    "share_like_open",
    "step_of",
    "weights_by_step",
]


def share_like_open(path: str) -> None:
    """Give ``path`` the mode an ``open()`` would: safetensors 0.8 writes 0600 whatever the umask, which hides
    checkpoints and stats from the other users of a shared disk."""
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(path, 0o666 & ~umask)


def step_of(path: str, prefix: str = WEIGHTS_PREFIX) -> int:
    """The step number that follows ``prefix`` in ``path``; 0 when there is none."""
    found = re.search(rf"{prefix}(\d+)", path)
    return int(found.group(1)) if found else 0


def weights_by_step(run_dir: str) -> list[tuple[int, str]]:
    """``(step, path)`` of the weights files in ``run_dir``, lowest step first."""
    names = sorted(os.listdir(run_dir)) if os.path.isdir(run_dir) else []
    found = []
    for name in names:
        if not (name.startswith(WEIGHTS_PREFIX) and name.endswith(".safetensors")):
            continue
        parsed = _WEIGHTS_NAME.match(name)
        if parsed is None:
            logger.warning("Skipping malformed checkpoint name: %s", os.path.join(run_dir, name))
            continue
        found.append((int(parsed.group(1)), os.path.join(run_dir, name)))
    return sorted(found, key=lambda entry: entry[0])


def latest_weights(run_dir: str, *, purpose: str = "deploying") -> str:
    """The highest-step weights file of ``run_dir``, falling back to ``model.safetensors``."""
    found = weights_by_step(run_dir)
    if found:
        step, path = found[-1]
        if step == 0:
            logger.warning(
                "The latest weights in %s are step 0 (%s): the run most likely stopped before its first save. "
                "Check them before %s.",
                run_dir,
                os.path.basename(path),
                purpose,
            )
        return path
    fallback = os.path.join(run_dir, MODEL_WEIGHTS)
    if os.path.isfile(fallback):
        return fallback
    raise FileNotFoundError(f"No {WEIGHTS_PREFIX}<step>.safetensors or {MODEL_WEIGHTS} in {run_dir}")


def is_pretrained_dir(directory: str | os.PathLike[str]) -> bool:
    """Whether ``directory`` is a pose100 pretrained base checkpoint directory (not a robot post-trained run)."""
    root = Path(directory)
    return (root / PRETRAINED_WEIGHTS).is_file() and (root / "model").is_dir() and not (root / "config.yaml").is_file()


def find_pretrained_weights(directory: str | os.PathLike[str]) -> Path:
    """Return ``model.safetensors`` inside a pose100 pretrained directory."""
    path = Path(directory) / PRETRAINED_WEIGHTS
    if not path.is_file():
        raise CheckpointError(f"{directory}: expected {PRETRAINED_WEIGHTS}")
    return path


def _looks_like_hf_repo_id(text: str) -> bool:
    parts = text.strip().split("/")
    return len(parts) == 2 and all(parts) and not text.startswith((".", "/", "~"))


def resolve_artifact_dir(
    path_or_repo_id: str | os.PathLike[str],
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Resolve a local checkpoint directory or download a Hugging Face model repository.

    Local paths always take precedence (zero network access). Remote repo IDs such as
    ``tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin`` are downloaded via ``huggingface_hub.snapshot_download``.
    """
    raw = os.fspath(path_or_repo_id)
    local = Path(raw).expanduser()
    if local.is_dir():
        return local.resolve()
    if local.is_file():
        raise CheckpointError(f"Expected a checkpoint directory or Hugging Face repo_id, got file: {local}")
    if not _looks_like_hf_repo_id(raw):
        raise FileNotFoundError(
            f"Checkpoint directory not found: {raw!r} (pass a local directory or a Hugging Face repo_id "
            f"like 'tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin')"
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Downloading checkpoints from Hugging Face Hub requires huggingface_hub: pip install huggingface-hub"
        ) from exc
    logger.info("Resolving Hugging Face checkpoint repo %s ...", raw)
    downloaded = snapshot_download(
        repo_id=raw,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    return Path(downloaded).resolve()
