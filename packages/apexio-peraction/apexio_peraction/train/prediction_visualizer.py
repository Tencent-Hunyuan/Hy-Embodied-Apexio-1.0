"""In-training prediction visualization: the RAEv2 DINOv3-L decoder renders head-camera predictions.

Every ``training.eval_steps`` (with the action eval) the Prediction Expert rolls out the last future frame for a fixed
val subset (one sample per ``<source>/<embodiment>`` group, up to ``num_samples``); rank 0 decodes the head camera
and logs one image per sample row ``[current | decoded target | predicted | predicted, actions reversed]`` to swanlab
(``prediction_vis/head``) and ``<run_dir>/prediction_vis/step_<n>.jpg``. The "decoded target" column is the
decoder's reconstruction of the true future features: the ceiling of what the prediction column can show. The last
column conditions prediction on the negated normalised actions: a Prediction Expert that reads its actions predicts a
different frame.
Also logged (swanlab and ``metrics.jsonl``, ``type: prediction_vis``): the head-feature MSE to the true future frame
of the prediction (``mse_action``), of the reversed-action prediction (``mse_reverse``) and of the current frame
(``mse_copy``). ``mse_reverse - mse_action`` is what the actions buy; ``mse_action ~ mse_copy`` indicates copying the
current frame.

Decoder: ``stage1/imagenet/dinov3l-k7`` of nyu-visionx/RAEv2-models (CC BY-NC 4.0; loaded from local paths, not
vendored), a ViT-XL decoder of DINOv3 ViT-L/16 k7 latents trained at a 16x16 grid / 256 px; ``load_decoder`` rebuilds
its fixed sin-cos position embedding for the 12x16 head grid, which then decodes at its own tokens to 192x256. The
prediction targets are the k7 latent standardised by ``target_mean`` / ``target_var``; un-standardised, the decoder
reads them.

Config (``training.prediction_visualizer``)::

    decoder_code: <RAEv2>/src/stage1/decoders     # GeneralDecoder package
    decoder_config: <RAEv2>/configs/decoder/ViTXL # config.json
    decoder_weights: <dir>/stage1/imagenet/dinov3l-k7/decoder.pt
    num_samples: 8
    denoise_steps: 10
    seed: 0
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys

import numpy as np
import torch
import torch.distributed as dist

from apexio_peraction.config import get_cfg
from apexio_peraction.model.components.vision_encoder import TARGET_EPS

logger = logging.getLogger(__name__)

RAE_GRID = 16  # dinov3l-k7 decoder: 256 px, 16 px patches


def load_decoder(
    code_dir: str,
    config_dir: str,
    weights: str,
    hidden: int,
    device,
    grid: tuple[int, int] = (RAE_GRID, RAE_GRID),
) -> torch.nn.Module:
    """RAEv2 ``GeneralDecoder`` (imported from ``code_dir`` without its parent package, which pulls the encoders) for a
    ``grid`` of latent tokens: its fixed sin-cos position embedding is rebuilt for that grid, so a non-square latent
    (the 12x16 head) decodes at its own token positions instead of being resampled to 16x16 (which ghosts edges)."""
    name = "_raev2_decoders"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(code_dir, "__init__.py"), submodule_search_locations=[code_dir]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    decoders = sys.modules[name]
    from importlib import import_module

    config = import_module(f"{name}.utils").ViTMAEConfig.from_pretrained(config_dir)
    config.hidden_size, config.patch_size, config.image_size = hidden, 16, 16 * RAE_GRID
    decoder = decoders.GeneralDecoder(config, num_patches=RAE_GRID * RAE_GRID)
    missing, _ = decoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=False)
    if missing:
        raise RuntimeError(f"RAEv2 decoder {weights}: missing {missing[:5]}")
    gh, gw = grid
    xy = np.stack(np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32)), 0)  # as RAEv2
    pos = import_module(f"{name}.decoder").get_2d_sincos_pos_embed_from_grid(
        decoder.decoder_pos_embed.shape[-1], xy.reshape(2, 1, gh, gw)
    )
    pos = np.concatenate([np.zeros((1, pos.shape[1])), pos])  # cls slot
    decoder.decoder_pos_embed = torch.nn.Parameter(torch.from_numpy(pos).float()[None], requires_grad=False)
    decoder.num_patches = gh * gw
    device = torch.device(device)
    return decoder.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).eval()


@torch.no_grad()
def decode(decoder, latent: torch.Tensor, grid: tuple[int, int]) -> np.ndarray:
    """RAE latents ``[N, gh*gw, C]`` (``load_decoder`` built for ``grid``) -> uint8 ``[N, gh*16, gw*16, 3]``."""
    if latent.shape[1] != decoder.num_patches:
        raise ValueError(f"latent has {latent.shape[1]} tokens, the decoder was built for {decoder.num_patches}")
    dtype = next(decoder.parameters()).dtype
    logits = decoder(latent.to(dtype), drop_cls_token=False).logits
    pixels = decoder.unpatchify(logits, (grid[0] * 16, grid[1] * 16)).float()
    return (pixels.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def pad_batch(samples: list, size: int) -> list:
    """``samples`` repeated cyclically up to ``size`` (unchanged when already that long or ``size`` is 0)."""
    return samples + [samples[i % len(samples)] for i in range(max(0, size - len(samples)))]


@torch.no_grad()
def prediction_vis_features(model, samples: list[dict], *, denoise_steps: int, seed: int, reverse_action: bool = False):
    """Prediction rollout -> head-camera DINO features ``(predicted, target, current)`` ``[B, P, C]`` on CPU: the last
    future frame predicted / true, and the current frame. ``reverse_action``: condition on the negated normalised
    actions (each dim mirrored about its range centre: EEF deltas run the other way, grippers swap open / closed), the
    counterfactual of an action-conditioned predictor."""
    from apexio_peraction.train.batch import build_model_batch

    if model.merged[0]:
        raise ValueError("prediction visualization decodes the head camera (index 0), which must not be merged")
    batch = build_model_batch(samples, model.device)
    if reverse_action:
        batch["action"] = -batch["action"]  # masked slots are 0 and stay 0
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
        pred, target = model.sample_prediction(batch, num_steps=int(denoise_steps), seed=seed)
        current = model._encode_vision(batch["images"][:, :, :1])[1][:, 0, 0]
    head = (model.num_frames - 2) * len(model.merged)  # units run (frame, camera); last frame, camera 0
    return pred[head].float().cpu(), target[head].float().cpu(), current.float().cpu()


class PredictionVisualizer:
    def __init__(self, cfg, dataset, *, run_dir: str, batch_size: int = 0) -> None:
        from apexio_peraction.train.action_eval import task_stratified_indices

        self.code_dir = get_cfg(cfg, "decoder_code")
        self.config_dir = get_cfg(cfg, "decoder_config")
        self.weights = get_cfg(cfg, "decoder_weights")
        self.denoise_steps = int(get_cfg(cfg, "denoise_steps", 10))
        self.seed = int(get_cfg(cfg, "seed", 0))
        self.dataset = dataset
        self.indices = task_stratified_indices(dataset, 1)[: int(get_cfg(cfg, "num_samples", 8))]
        # The rollout runs the compiled MoT layer: a batch smaller than training's makes dynamo recompile it with a
        # dynamic batch dim, and every later new guard variant then rebuilds the whole graph (~4 min per node).
        self.batch_size = int(batch_size or 0)
        self.run_dir = run_dir
        self.out_dir = os.path.join(run_dir, "prediction_vis")
        self._decoder = None
        logger.info("[prediction-vis] %d samples, decoder %s", len(self.indices), self.weights)

    @staticmethod
    def _to_latent(core):
        """Prediction targets -> the decoder's latent: the k7 latent un-standardised."""
        mean, std = core.target_mean.float(), (core.target_var.float() + TARGET_EPS).sqrt()
        return lambda f: f * std + mean

    @torch.no_grad()
    def run(self, architecture, *, step: int) -> dict:
        """All ranks roll out the same samples (FSDP needs every rank in the forward); rank 0 decodes.

        Returns ``{"prediction_vis/head": swanlab.Image, "prediction_vis/mse_*": float}`` on rank 0, ``{}`` elsewhere.
        """
        samples = [self.dataset[i] for i in self.indices]
        n = len(samples)
        from apexio_peraction.train.hsdp import unsharded_for_eval

        was_training = architecture.training
        architecture.eval()
        try:
            with unsharded_for_eval(architecture):
                feats = {
                    key: tuple(
                        t[:n]
                        for t in prediction_vis_features(
                            architecture,
                            pad_batch(samples, self.batch_size),
                            denoise_steps=self.denoise_steps,
                            seed=self.seed,
                            reverse_action=key == "reverse",
                        )
                    )  # fmt: skip
                    for key in ("pred", "reverse")
                }
        finally:
            architecture.train(was_training)
        if dist.is_initialized() and dist.get_rank() != 0:
            return {}

        from apexio_peraction.train.action_eval import append_metrics

        _, true, current = feats["pred"]

        def mse(f):
            return float((f - true).pow(2).mean())

        scalars = {
            "prediction_vis/mse_action": mse(feats["pred"][0]),
            "prediction_vis/mse_reverse": mse(feats["reverse"][0]),
            "prediction_vis/mse_copy": mse(current),
        }
        append_metrics(
            self.run_dir,
            {"step": step, "type": "prediction_vis", **{k.split("/", 1)[1]: v for k, v in scalars.items()}},
        )
        logger.info("[prediction-vis] step %d: %s", step, {k: round(v, 5) for k, v in scalars.items()})

        core = architecture
        enc = core.vision_target_encoder if core.vision_target_encoder is not None else core.vision_encoder
        device = next(enc.model.parameters()).device
        if self._decoder is None:
            self._decoder = load_decoder(
                self.code_dir, self.config_dir, self.weights, core.vision_encoder.hidden, device, core.grid
            )
        to_latent = self._to_latent(core)

        def to_img(f):
            return decode(self._decoder, to_latent(f.to(device)), core.grid)

        columns = [np.stack([s["images"][0, 0].permute(1, 2, 0).numpy() for s in samples]), to_img(true)]
        columns += [to_img(feats[k][0]) for k in ("pred", "reverse")]
        grid_img = np.concatenate([np.concatenate(list(row), axis=1) for row in zip(*columns)], axis=0)

        os.makedirs(self.out_dir, exist_ok=True)
        from PIL import Image

        Image.fromarray(grid_img).save(os.path.join(self.out_dir, f"step_{step:07d}.jpg"), quality=90)
        caption = " | ".join(f"{i}: {s.get('embodiment', '')}: {s['instruction'][:60]}" for i, s in enumerate(samples))
        try:
            import swanlab

            return {"prediction_vis/head": swanlab.Image(grid_img, caption=caption), **scalars}
        except (ImportError, AttributeError):  # no (usable) swanlab: the jpg and metrics.jsonl are the record
            return scalars


__all__ = ["PredictionVisualizer", "decode", "load_decoder", "pad_batch", "prediction_vis_features"]
