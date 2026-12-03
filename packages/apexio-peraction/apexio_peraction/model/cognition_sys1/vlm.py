"""Multimodal VLM Cognition-Sys1 (HY-Embodied-0.5 MoT / Qwen3.5 / RynnBrain1.1) over episode start + subgoal.

Two modes share the multi-layer readout (6 full-attention layers -> per-layer LN -> concat -> Linear):

* ``register``: full fine-tune (vocab embedding frozen, register rows trained via a delta),
  ``num_registers`` register tokens appended after the prompt; the fused register states are the
  cached goal tokens G_t.
* ``pool``: encoder frozen by default (or fine-tuned when ``pool_trainable`` is true, vocabulary embedding
  frozen), the fused full sequence is compressed by a Perceiver-style ``QueryPoolCompressor`` into
  ``pool_queries`` tokens.
"""

from __future__ import annotations

import functools
import glob
import json
import os
import random

import torch
import torch.nn.functional as F
from torch import nn
from torch.profiler import record_function

from apexio_peraction.model.cognition_sys1.base import (
    _IMAGE_KEYS,
    _ROW_KEYS,
    QueryPoolCompressor,
    RegisterDeltaEmbedding,
)
from apexio_peraction.model.components.fusion import LayerConcatFusion, LayerOutputRecorder
from apexio_peraction.model.config import PROMPT_PREFIX, CognitionSys1Config

# cognition_sys1.prompt_template task_views
TASK_VIEWS_QUESTION = (
    "Identify what should be manipulated, where it should end up, and the constraints needed to complete the task."
)


def view_label(camera: str) -> str:
    """head -> Head camera, left_wrist -> Left-wrist camera."""
    return f"{camera.replace('_', '-').capitalize()} camera"


def vlm_backbone_state(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``*ForConditionalGeneration`` keys -> base model keys (drop the ``model.`` prefix; ignore ``mtp.*``)."""
    return {key[len("model.") :]: value for key, value in raw.items() if key.startswith("model.")}


def load_vlm_backbone(path: str, dtype: torch.dtype) -> nn.Module:
    """Load Qwen3.5 / RynnBrain1.1 or HY-Embodied-0.5 MoT (``cognition_sys1.kind: hy``) with pretrained weights.

    ``AutoModel.from_pretrained`` on current transformers renames ``model.language_model.*`` to ``model.*`` and then
    drops the text tower, leaving it randomly initialised (the vision tower happens to load). Load the config's base
    model and the checkpoint directly instead. On HY-Embodied ``from_pretrained`` also leaves dynamic-RoPE ``inv_freq``
    all zeros, which ``from_config`` computes correctly.
    """
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    from apexio_peraction.artifacts import resolve_artifact_dir

    path = str(resolve_artifact_dir(path))  # a hub id: the weight files below are globbed from the local snapshot
    config = AutoConfig.from_pretrained(path)
    model = AutoModel.from_config(config).to(dtype)
    if config.model_type == "hunyuan_vl_mot":
        # Tied to embed_tokens, so absent from the checkpoint, and the readout never looks at logits: dropping it
        # also skips a 121k-wide matmul over the whole sequence on every forward.
        model.language_model.lm_head = nn.Identity()
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index):
        files = [
            os.path.join(path, name)
            for name in sorted(set(json.load(open(index, encoding="utf-8"))["weight_map"].values()))
        ]
    else:
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    state = {}
    for file in files:
        state.update(vlm_backbone_state(load_file(file)))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"VLMCognitionSys1 {path}: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return model


class VLMInputEncoder:
    """Chat template + VLM processor over (episode start images, instruction).

    Holds no module state, so it runs in DataLoader workers (:class:`VLMCollator`) as well as in the
    model (eval / deploy).
    """

    def __init__(self, processor, cfg: CognitionSys1Config, views: tuple[str, ...]) -> None:
        self.processor = processor
        self.cfg = cfg
        self.views = tuple(views)

    def render_prompt(self, instruction: str, num_images: int, views: list[str] | None = None) -> str:
        """``views``: names of the cameras shown when some are absent (each image labelled); None: ``num_images``
        unlabelled images (every camera present; task_views labels them in ``views`` order)."""
        if instruction.startswith(PROMPT_PREFIX):
            instruction = instruction[len(PROMPT_PREFIX) :]
        if self.cfg.prompt_template == "task_views":
            content = [{"type": "text", "text": f"Task: {instruction}\nEpisode-start observations:"}]
            for v in self.views[:num_images] if views is None else views:
                content += [{"type": "text", "text": f"\n{view_label(v)}: "}, {"type": "image"}]
            content.append({"type": "text", "text": f"\n{TASK_VIEWS_QUESTION}"})
        elif views is None:
            content = [{"type": "image"} for _ in range(num_images)]
            content.append({"type": "text", "text": instruction})
        else:
            content = [
                x for v in views for x in ({"type": "text", "text": f"{v.replace('_', ' ')} view:"}, {"type": "image"})
            ]
            content.append({"type": "text", "text": instruction})
        messages = [
            # Plain string, not a content list: HY's template concatenates the system content, and the Qwen templates
            # render both forms identically.
            {"role": "system", "content": self.cfg.system_prompt},
            {"role": "user", "content": content},
        ]
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def __call__(self, images: torch.Tensor, prompts: list[str], *, augment: bool, shown: torch.Tensor | None = None,
                 names: list[str] | None = None) -> dict:  # fmt: skip
        """``images [B, n_cam, 3, H, W]`` uint8 -> processor outputs (CPU, left-padded over the batch). ``shown``
        ``[B, n_cam]`` bool (with ``names``): only those images enter, labelled where a sample lacks some."""
        B, n = images.shape[:2]
        shown = torch.ones(B, n, dtype=torch.bool) if shown is None else shown.bool().cpu()
        flat = [img for img, keep in zip(images.reshape(-1, *images.shape[2:]).cpu(), shown.flatten()) if keep]
        if augment:
            flat = [augment_vlm_image(img) for img in flat]
        labelled = self.cfg.prompt_template == "task_views" and bool(names)  # task_views labels every view
        texts = [
            self.render_prompt(
                p, n, None if bool(row.all()) and not labelled else [names[c] for c in range(n) if row[c]]
            )
            for p, row in zip(prompts, shown)
        ]
        return dict(self.processor(text=texts, images=flat, return_tensors="pt", padding=True))


def split_cognition_sys1_inputs(enc: dict, images_per_sample: list[int]) -> list[dict]:
    """Batched processor outputs -> one dict per sample (inverse: :func:`merge_cognition_sys1_inputs`)."""
    unknown = set(enc) - set(_ROW_KEYS) - set(_IMAGE_KEYS)
    if unknown:
        raise KeyError(f"unhandled cognition_sys1 processor outputs {sorted(unknown)}")
    grids = torch.split(enc["image_grid_thw"], images_per_sample)
    pixels = torch.split(enc["pixel_values"], [int(g.prod(-1).sum()) for g in grids])
    out = []
    for i, (grid, pix) in enumerate(zip(grids, pixels)):
        part = {k: enc[k][i] for k in _ROW_KEYS if k in enc}
        part["pixel_values"] = pix
        part["image_grid_thw"] = grid
        out.append(part)
    return out


class VLMCollator:
    """DataLoader ``collate_fn`` (runs in the workers): list of samples, each carrying its share of
    one batched processor call under ``cognition_sys1_inputs``."""

    def __init__(self, encoder: VLMInputEncoder, *, augment: bool) -> None:
        self.encoder = encoder
        self.augment = augment

    def __call__(self, samples: list[dict]) -> list[dict]:
        images = torch.stack([s["cognition_sys1_images"] for s in samples])
        if self.augment:
            # augment_images False is the dataloader's clean share (image_clean_p); missing means augment.
            on = [bool(s.get("augment_images", True)) for s in samples]
            if any(on):
                images = images.clone()
                for i, flag in enumerate(on):
                    if flag:
                        for c in range(images.shape[1]):
                            images[i, c] = augment_vlm_image(images[i, c])
        shown = None
        if self.encoder.cfg.skip_absent_views:  # readers without camera_mask have every camera
            n = images.shape[1]
            shown = torch.stack([torch.as_tensor(s.get("camera_mask", [True] * n)) for s in samples]).bool()
        names = list(samples[0].get("camera_names") or [])
        enc = self.encoder(images, [s["instruction"] for s in samples], augment=False, shown=shown, names=names)
        counts = [images.shape[1]] * len(samples) if shown is None else shown.sum(1).tolist()
        for s, part in zip(samples, split_cognition_sys1_inputs(enc, counts)):
            s["cognition_sys1_inputs"] = part
        return list(samples)


def uniform_image_count(grid_thw: torch.Tensor | None) -> int | None:
    """Number of images if all have the same patch count (CPU ``image_grid_thw``), else None."""
    if grid_thw is None or grid_thw.device.type != "cpu":
        return None
    lengths = grid_thw.prod(-1)
    return int(lengths.numel()) if bool((lengths == lengths[0]).all()) else None


def patch_vision_attention(backbone: nn.Module, split: list) -> None:
    """Without flash-attn, transformers' Qwen3.5 vision attention syncs on ``cu_seqlens.tolist()`` and runs
    one SDPA per image in every block. When ``split[0]`` holds the image count (all images the same size)
    the block runs a single batched SDPA instead; otherwise the original path is used."""
    for blk in getattr(getattr(backbone, "visual", None), "blocks", []):
        blk.attn.forward = functools.partial(_batched_vision_attention, blk.attn, blk.attn.forward, split)


def _batched_vision_attention(attn, original, split, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision, is_flash_attention_requested

    n = split[0]
    L = hidden_states.shape[0]
    if n is None or L % n or is_flash_attention_requested(attn.config):
        return original(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kwargs)
    q, k, v = attn.qkv(hidden_states).reshape(L, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    q, k, v = (t.reshape(n, L // n, attn.num_heads, -1).transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, scale=attn.scaling)
    return attn.proj(out.transpose(1, 2).reshape(L, -1))


class VLMCognitionSys1(nn.Module):
    """Multimodal VLM Cognition-Sys1 encoder (``kind: hy | qwen``)."""

    def __init__(self, cfg: CognitionSys1Config, views: tuple[str, ...]) -> None:
        """``views``: the camera names in image order (``vision.cameras``), the labels of ``task_views``."""
        super().__init__()
        from transformers import AutoProcessor

        self.cfg = cfg
        self.mode = cfg.mode
        self.is_hy = cfg.kind == "hy"
        if self.is_hy:  # the Auto* classes for HunYuanVL-MoT are not in transformers
            from apexio_peraction.model.cognition_sys1.hy_mot import register_hunyuan_vl_mot

            register_hunyuan_vl_mot()
        processor = AutoProcessor.from_pretrained(cfg.processor_path or cfg.model_path)
        processor.tokenizer.padding_side = "left"
        self.__dict__["processor"] = processor  # not a module; keep out of state_dict
        self.encoder = VLMInputEncoder(processor, cfg, views)
        trainable = self.mode == "register" or cfg.pool_trainable
        self.backbone = load_vlm_backbone(cfg.model_path, torch.float32 if trainable else torch.bfloat16)
        self._vision_split = [None]  # images per forward when all are the same size (batched vision SDPA)
        patch_vision_attention(self.backbone, self._vision_split)
        text_cfg = getattr(self.backbone.config, "text_config", self.backbone.config)
        self.hidden = int(text_cfg.hidden_size)
        self.backbone.config.use_cache = False
        layers = self.language_model.layers
        layer_types = getattr(text_cfg, "layer_types", None)
        if layer_types is not None:
            bad = [i for i in cfg.readout_layers if layer_types[i] != "full_attention"]
            if bad:
                raise ValueError(f"cognition_sys1.readout_layers {bad} are not full-attention layers")
        self._recorder = LayerOutputRecorder([layers[i] for i in cfg.readout_layers])
        n = len(cfg.readout_layers)

        if self.mode == "register":
            vocab = int(text_cfg.vocab_size)
            self.register_buffer("register_ids", self._register_ids(processor, vocab, len(views)), persistent=False)
            base = self.backbone.get_input_embeddings()  # the vocabulary stays frozen; only the register rows train
            base.weight.requires_grad_(False)
            self.backbone.set_input_embeddings(
                RegisterDeltaEmbedding(base, vocab - cfg.num_registers, cfg.num_registers)
            )
            self.fusion = LayerConcatFusion(n, self.hidden, cfg.fused_dim, out_norm=True)
            self.compressor = None
            self.out_dim = cfg.fused_dim
        else:
            if not cfg.pool_trainable:
                self.backbone.requires_grad_(False)
                self.backbone.eval()
            else:
                self.backbone.get_input_embeddings().weight.requires_grad_(False)
            self.fusion = LayerConcatFusion(n, self.hidden, cfg.pool_dim, out_norm=False)
            self.compressor = QueryPoolCompressor(
                cfg.pool_dim,
                cfg.pool_dim,
                cfg.pool_queries,
                num_heads=cfg.pool_heads,
                ffn_mult=cfg.pool_ffn_mult,
                depth=cfg.pool_depth,
            )
            self.out_dim = cfg.pool_dim
        if trainable:
            if self.is_hy:
                from apexio_peraction.model.cognition_sys1.hy_mot import unfreeze_vision_tower

                unfreeze_vision_tower(self.backbone.visual)
            if cfg.gradient_checkpointing:
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _register_ids(self, processor, vocab: int, n_views: int) -> torch.Tensor:
        ids = torch.arange(vocab - self.cfg.num_registers, vocab, dtype=torch.long)
        if self.is_hy:
            # HY's tokenizer is longer than its embedding, so "past the tokenizer" says nothing: the tail rows are
            # hy_place_holder tokens and what matters is that the chat template never emits them.
            rendered = processor.tokenizer(self.encoder.render_prompt("probe", n_views), add_special_tokens=False)[
                "input_ids"
            ]
            clash = sorted(set(rendered) & set(range(vocab - self.cfg.num_registers, vocab)))
            if clash:
                raise ValueError(f"register ids {clash} are emitted by the chat template")
        elif vocab - len(processor.tokenizer) < self.cfg.num_registers:
            free = vocab - len(processor.tokenizer)
            raise ValueError(f"embedding tail has {free} free rows < {self.cfg.num_registers} registers")
        return ids

    @property
    def language_model(self) -> nn.Module:
        lm = getattr(self.backbone, "language_model", self.backbone)
        return lm.model if self.is_hy else lm  # HY wraps the decoder in a ForCausalLM

    @property
    def vision_blocks(self) -> list[nn.Module]:
        visual = getattr(self.backbone, "visual", None)
        tower = getattr(visual, "vision_tower", visual) if self.is_hy else visual
        return list(getattr(tower, "blocks", []))

    @property
    def frozen(self) -> bool:
        return self.mode == "pool" and not self.cfg.pool_trainable

    def train(self, mode: bool = True) -> VLMCognitionSys1:
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def fsdp_units(self) -> list[nn.Module]:
        if self.frozen:
            return []
        return list(self.language_model.layers) + self.vision_blocks

    # ------------------------------------------------------------------ inputs

    @property
    def augments(self) -> bool:
        return self.training

    def encode_inputs(self, images: torch.Tensor, prompts: list[str]) -> dict:
        return self.encoder(images, prompts, augment=self.augments)

    def collate_fn(self) -> VLMCollator:
        """Training DataLoader collate: Cognition-Sys1 augmentation + processor run in the workers."""
        return VLMCollator(self.encoder, augment=self.augments)

    # ------------------------------------------------------------------ forward

    def forward(self, images: torch.Tensor, prompts: list[str], enc: dict | None = None) -> torch.Tensor:
        """Cached goal tokens ``[B, K, out_dim]`` for ``images [B, n_cam, 3, H, W]`` uint8 + prompts.

        ``enc``: processor outputs already built by :class:`VLMCollator` (CPU); ``images`` / ``prompts``
        are then unused.
        """
        device = self.fusion.proj.weight.device
        if enc is None:
            with record_function("apexio/cognition_sys1_preprocess"):
                enc = self.encode_inputs(images, prompts)
        enc = dict(enc)
        self._vision_split[0] = uniform_image_count(enc.get("image_grid_thw"))
        enc = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in enc.items()}
        input_ids = enc.pop("input_ids")
        attention_mask = enc.pop("attention_mask")
        mm_types = enc.pop("mm_token_type_ids", None)
        B = input_ids.shape[0]
        if self.mode == "register":
            K = self.register_ids.numel()
            input_ids = torch.cat([input_ids, self.register_ids.unsqueeze(0).expand(B, K)], dim=1)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(B, K)], dim=1)
            if mm_types is not None:
                mm_types = torch.cat([mm_types, mm_types.new_zeros(B, K)], dim=1)
        kwargs = enc
        if mm_types is not None:
            kwargs["mm_token_type_ids"] = mm_types
        if self.is_hy:
            # Upstream _HunYuanVLMoTTextModel skips the left-pad offset when B == 1; always derive from attention_mask.
            kwargs.setdefault("position_ids", (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0))
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen), self._recorder:
            self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs)
        feats = self._recorder.outputs()
        if self.mode == "register":
            K = self.register_ids.numel()
            return self.fusion([f[:, -K:] for f in feats])
        # The frozen backbone stays bf16; deploy encodes Cognition-Sys1 outside autocast.
        dtype = self.fusion.proj.weight.dtype
        fused = self.fusion([(f.detach() if self.frozen else f).to(dtype) for f in feats])
        return self.compressor(fused, attention_mask.bool())


def augment_vlm_image(img: torch.Tensor) -> torch.Tensor:
    """Photometric + mild spatial augmentation of one CHW uint8 frame (Cognition-Sys1 input only)."""
    import torchvision.transforms.functional as TF

    x = img.float() / 255.0
    if random.random() < 0.8:
        x = TF.adjust_brightness(x, 1.0 + random.uniform(-0.3, 0.3))
        x = TF.adjust_contrast(x, 1.0 + random.uniform(-0.3, 0.3))
        x = TF.adjust_saturation(x, 1.0 + random.uniform(-0.3, 0.3))
        x = TF.adjust_hue(x, random.uniform(-0.05, 0.05))
    if random.random() < 0.5:
        _, h, w = x.shape
        scale = random.uniform(0.8, 1.0)
        ch, cw = max(1, int(h * scale)), max(1, int(w * scale))
        top, left = random.randint(0, h - ch), random.randint(0, w - cw)
        x = TF.resized_crop(x, top, left, ch, cw, [h, w], antialias=True)
    if random.random() < 0.3:
        x = TF.rotate(x, random.uniform(-8.0, 8.0))
    return (x.clamp(0, 1) * 255).round().to(torch.uint8)
