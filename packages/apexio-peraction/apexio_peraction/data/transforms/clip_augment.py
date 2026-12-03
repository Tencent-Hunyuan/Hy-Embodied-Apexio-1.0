"""Train-time augmentation of per-camera frame clips (ImageWAM ``VideoAugmentation`` semantics).

One parameter draw per camera, shared by every frame of that camera's clip, so the current frame
and the future frames stay mutually consistent (the world targets remain predictable from the
context); cameras are drawn independently. Gated once per sample with probability ``p``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torchvision.transforms.functional as F

AUG_TYPES = ("corrupt_only", "color_only", "both")


def _uniform(low: float, high: float) -> float:
    return float(torch.empty(()).uniform_(float(low), float(high)).item())


class ClipAugmentation:
    def __init__(
        self,
        p: float = 0.5,
        augment_types: Sequence[str] = AUG_TYPES,
        color_jitter: dict | None = None,
        gamma: Sequence[float] | None = None,
        gaussian_noise_std: float = 0.0,
        gaussian_noise_p: float = 1.0,
        crop_scale: Sequence[float] | None = None,
        rotate_degrees: float = 0.0,
        geometry_p: float = 1.0,
    ) -> None:
        unknown = set(augment_types) - set(AUG_TYPES)
        if unknown:
            raise ValueError(f"unknown augment_types {sorted(unknown)}; expected a subset of {AUG_TYPES}")
        self.p = float(p)
        self.augment_types = tuple(augment_types)
        self.color_jitter = dict(color_jitter or {})
        self.gamma = tuple(gamma) if gamma else None
        self.gaussian_noise_std = float(gaussian_noise_std)
        self.gaussian_noise_p = float(gaussian_noise_p)
        self.crop_scale = tuple(crop_scale) if crop_scale else None
        self.rotate_degrees = float(rotate_degrees)
        self.geometry_p = float(geometry_p)
        for name, value in (("gaussian_noise_p", self.gaussian_noise_p), ("geometry_p", self.geometry_p)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} = {value} is not in [0, 1]")

    @classmethod
    def from_config(cls, cfg) -> ClipAugmentation | None:
        if not cfg or not cfg.get("enabled", True):
            return None
        kwargs = {k: v for k, v in dict(cfg).items() if k != "enabled"}
        return cls(**kwargs)

    def _color(self, x: torch.Tensor) -> torch.Tensor:
        ops = []
        for name, fn in (("brightness", F.adjust_brightness), ("contrast", F.adjust_contrast),
                         ("saturation", F.adjust_saturation)):  # fmt: skip
            amount = float(self.color_jitter.get(name, 0.0))
            if amount > 0:
                factor = _uniform(max(0.0, 1.0 - amount), 1.0 + amount)
                ops.append(lambda t, fn=fn, factor=factor: fn(t, factor))
        hue = min(float(self.color_jitter.get("hue", 0.0)), 0.5)
        if hue > 0:
            factor = _uniform(-hue, hue)
            ops.append(lambda t, factor=factor: F.adjust_hue(t, factor))
        for i in torch.randperm(len(ops)).tolist():
            x = ops[i](x)
        if self.gamma is not None:
            x = F.adjust_gamma(x.clamp(0.0, 1.0), gamma=_uniform(*self.gamma))
        return x

    def _geometry(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        if self.crop_scale is not None:
            s = _uniform(*self.crop_scale)
            ch, cw = max(1, min(h, round(h * s))), max(1, min(w, round(w * s)))
            top = int(torch.randint(0, h - ch + 1, ()).item())
            left = int(torch.randint(0, w - cw + 1, ()).item())
            x = F.resized_crop(x, top, left, ch, cw, [h, w], interpolation=F.InterpolationMode.BILINEAR, antialias=True)
        if self.rotate_degrees > 0:
            angle = _uniform(-self.rotate_degrees, self.rotate_degrees)
            x = F.rotate(x, angle, interpolation=F.InterpolationMode.BILINEAR, fill=float(x.mean().item()))
        return x

    def _camera(self, x: torch.Tensor) -> torch.Tensor:
        """``[T, 3, H, W]`` float in [0, 1]; one parameter draw for all T frames."""
        kind = self.augment_types[int(torch.randint(0, len(self.augment_types), ()).item())]
        if kind in ("color_only", "both"):
            x = self._color(x)
        if (
            kind in ("corrupt_only", "both")
            and self.gaussian_noise_std > 0
            and float(torch.rand(()).item()) < self.gaussian_noise_p
        ):
            x = x + torch.randn((1,) + tuple(x.shape[1:])) * self.gaussian_noise_std
        if float(torch.rand(()).item()) < self.geometry_p:
            x = self._geometry(x)
        return x.clamp(0.0, 1.0)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """``images`` uint8 ``[n_cam, T, 3, H, W]`` -> augmented uint8 of the same shape."""
        if float(torch.rand(()).item()) >= self.p:
            return images
        x = images.float() / 255.0
        out = torch.stack([self._camera(x[c]) for c in range(x.shape[0])])
        return (out * 255.0).round().to(torch.uint8)
