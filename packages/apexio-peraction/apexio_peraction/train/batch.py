"""Reader samples (``apexio_peraction.data``) -> ``PerActionCore`` batch contract, for training and evaluation."""

from __future__ import annotations

import torch
from torch import Tensor

_OPTIONAL_TENSORS = ("step_progress", "progress_valid")


def _sample_flags(samples: list[dict]) -> dict[str, Tensor]:
    n_cam = samples[0]["images"].shape[0]
    return {
        "camera_mask": torch.stack([s.get("camera_mask", torch.ones(n_cam, dtype=torch.bool)) for s in samples]),
        "supervise_action": torch.tensor([bool(s.get("supervise_action", True)) for s in samples]),
        "augment_images": torch.tensor([bool(s.get("augment_images", True)) for s in samples]),
    }


def build_model_batch(samples, device) -> dict:
    """One sample or a list of them -> the batch ``PerActionCore.forward`` reads, on ``device``."""
    samples = [samples] if isinstance(samples, dict) else list(samples)

    def stack(key, dtype=None):
        t = torch.stack([s[key] for s in samples])
        return t.to(device=device, dtype=dtype, non_blocking=True) if dtype else t.to(device, non_blocking=True)

    out = {
        "images": stack("images"),
        "video_mask": stack("video_mask"),
        "instruction": [s["instruction"] for s in samples],
        "state": stack("proprio", dtype=torch.float32)[:, 0],
        "state_future": stack("state_future", dtype=torch.float32),
        "state_future_mask": stack("state_future_mask"),
        "action": stack("action", dtype=torch.float32),
        "action_mask": stack("action_mask"),
    }
    out.update({k: v.to(device, non_blocking=True) for k, v in _sample_flags(samples).items()})
    if all("cognition_sys1_inputs" in s for s in samples):
        from apexio_peraction.model.cognition_sys1 import merge_cognition_sys1_inputs

        out["cognition_sys1_inputs"] = merge_cognition_sys1_inputs([s["cognition_sys1_inputs"] for s in samples])
    else:
        out["cognition_sys1_images"] = torch.stack([s["cognition_sys1_images"] for s in samples])
    for key in _OPTIONAL_TENSORS:
        if all(key in s for s in samples):
            out[key] = stack(key)
    if any("subgoal_text" in s for s in samples):
        out["subgoal_text"] = [s.get("subgoal_text") for s in samples]
    if all("episode_path" in s for s in samples):
        out["episode_path"] = [s["episode_path"] for s in samples]
    return out


def count_valid_losses(samples) -> dict[str, Tensor]:
    """Valid-sample count of each loss in a training batch, without collating it."""
    from apexio_peraction.model.losses import valid_samples

    samples = [samples] if isinstance(samples, dict) else list(samples)
    keys = ["action_mask", "state_future_mask", "video_mask"]
    keys += [k for k in ("progress_valid",) if all(k in s for s in samples)]
    masks = {k: torch.stack([torch.as_tensor(s[k]) for s in samples]) for k in keys}
    return {k: v.sum() for k, v in valid_samples({**masks, **_sample_flags(samples)}).items()}
