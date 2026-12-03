"""DINOv3 encoder: multi-layer calibrated visual features (context feature of frame 0 and prediction target).

Frozen by default; ``vision.unfreeze_*`` trains part of it from a chosen optimizer step.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from apexio_peraction.model.components.fusion import LayerOutputRecorder
from apexio_peraction.model.config import VisionConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TARGET_EPS = 1e-6  # feature standardisation: (x - mean) / sqrt(var + eps)


def calibrate_multilayer_features(hidden: list[torch.Tensor]) -> torch.Tensor:
    """Multi-layer feature calibration (k7 latent): blocks' patch tokens ``[N, P, C]`` under a non-affine LayerNorm
    (eps 1e-5), averaged across layers, plus the last block's spatial mean."""
    feats = [F.layer_norm(h.float(), (h.shape[-1],)) for h in hidden]
    return torch.stack(feats).mean(0) + feats[-1].mean(1, keepdim=True)


def patchify(x: torch.Tensor, h: int, w: int, m: int) -> torch.Tensor:
    """``[N, h*w, C]`` row-major grid -> ``[N, (h/m)*(w/m), m*m*C]``."""
    N, P, C = x.shape
    if P != h * w:
        raise ValueError(f"grid {h}x{w} does not match {P} tokens")
    x = x.view(N, h // m, m, w // m, m, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(N, (h // m) * (w // m), m * m * C)


def max_pool(x: torch.Tensor, h: int, w: int, m: int) -> torch.Tensor:
    """``[N, h*w, C]`` row-major grid -> ``[N, (h/m)*(w/m), C]``, channel-wise max over each m x m cell (the
    :func:`patchify` token order)."""
    return patchify(x, h, w, m).unflatten(-1, (m * m, x.shape[-1])).amax(dim=-2)


class VisionEncoder(nn.Module):
    """Vision encoder ViT (default DINOv3), always in eval mode; frozen unless ``vision.unfreeze_*`` schedules a
    partial unfreeze.

    ``forward(images)`` with ``images`` uint8 ``[N, 3, H, W]`` returns :func:`calibrate_multilayer_features` ``[N, P, C]`` of the
    ``cfg.target_layers`` blocks (hooked; unstandardised, ``PerActionCore`` standardises it).

    Unfreezing: the blocks of ``cfg.unfreeze_layers`` carry ``requires_grad`` from build (FSDP2 registers
    gradient-sync hooks only for params that already require grad at the first forward), while the forward itself
    runs under ``no_grad`` until :meth:`enable_grad` — the model flips it at ``unfreeze_start_step``.
    """

    def __init__(self, cfg: VisionConfig, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(cfg.model_path, dtype=dtype)
        self.model.requires_grad_(False)
        self.model.eval()
        config = self.model.config
        self.hidden = int(config.hidden_size)
        self.patch = int(config.patch_size)
        self.num_prefix = 1 + int(getattr(config, "num_register_tokens", 0))
        layers = _find_layers(self.model)
        self.target_ids = [i % len(layers) for i in cfg.target_layers]
        self.unfreeze_blocks = tuple(int(i) for i in cfg.unfreeze_layers)
        self._grad_enabled = False
        if self.unfreeze_blocks:
            bad = [i for i in self.unfreeze_blocks if not 0 <= i < len(layers)]
            if bad:
                raise ValueError(f"vision.unfreeze_layers {bad} out of range for {len(layers)} vision blocks")
            if cfg.unfreeze_start_step in (None, 0):  # null / 0: trainable from the first step
                self._grad_enabled = True
            for i in self.unfreeze_blocks:
                for p in layers[i].parameters():
                    p.requires_grad_(True)
        self._recorder = LayerOutputRecorder([layers[i] for i in self.target_ids])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True) -> VisionEncoder:
        super().train(False)
        return self

    @property
    def grad_enabled(self) -> bool:
        """Whether forward tracks gradients (true from build when unfreezing from step 0, else after enable_grad)."""
        return self._grad_enabled

    def enable_grad(self) -> None:
        """Turn gradient tracking on (the configured unfreeze step was reached); idempotent."""
        self._grad_enabled = True

    def unfrozen_parameters(self) -> list[nn.Parameter]:
        """Current parameter objects of ``unfreeze_blocks`` (FSDP2 re-registers them when it shards)."""
        layers = _find_layers(self.model)
        return [p for i in self.unfreeze_blocks for p in layers[i].parameters()]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        dtype = next(self.model.parameters()).dtype
        x = (images.float() / 255.0 - self.mean) / self.std
        # Ambient grad mode once unfrozen (deploy / eval callers keep their own no_grad); forced no_grad before that.
        with nullcontext() if self._grad_enabled else torch.no_grad():
            # start / stop, not ``with``: dynamo cannot enter a context manager created outside the compiled region.
            self._recorder.start()
            self.model(pixel_values=x.to(dtype))
            self._recorder.stop()
        return calibrate_multilayer_features([o[:, self.num_prefix :] for o in self._recorder.outputs()])


def _find_layers(model: nn.Module) -> nn.ModuleList:
    """Transformer block list (``model.layer`` / ``model.model.layer`` / ``model.encoder.layer`` across HF versions)."""
    for attr in ("layer", "layers"):
        layers = getattr(model, attr, None)
        if isinstance(layers, nn.ModuleList):
            return layers
    for child in ("model", "encoder"):
        inner = getattr(model, child, None)
        if isinstance(inner, nn.Module) and inner is not model:
            return _find_layers(inner)
    raise AttributeError(f"cannot locate transformer layers on {type(model).__name__}")
