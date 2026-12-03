"""Text-only UMT5 Cognition-Sys1 encoder (``kind: umt5``) over bare instructions."""

from __future__ import annotations

import os

import torch
from torch import nn

from apexio_peraction.model.cognition_sys1.base import QueryPoolCompressor
from apexio_peraction.model.components.fusion import LayerConcatFusion, LayerOutputRecorder
from apexio_peraction.model.config import PROMPT_PREFIX, CognitionSys1Config

UMT5_MAX_TOKENS = 256  # instructions are far shorter; raise it if long task descriptions get cut


class UMT5InputEncoder:
    """Bare instruction (``PROMPT_PREFIX`` removed, no template / system prompt) -> trimmed-vocab ids.

    The tokenizer is the original UMT5 one; ``vocab_map`` (original id -> trimmed id, -1 = dropped) remaps its ids,
    dropped ones to the trimmed ``<unk>``. No module state, so it runs in DataLoader workers too."""

    def __init__(self, tokenizer, vocab_map, cfg: CognitionSys1Config) -> None:
        self.tokenizer = tokenizer
        self.vocab_map = torch.as_tensor(vocab_map, dtype=torch.long)
        self.unk = int(self.vocab_map[tokenizer.unk_token_id])
        self.cfg = cfg

    def text(self, instruction: str) -> str:
        return instruction[len(PROMPT_PREFIX) :] if instruction.startswith(PROMPT_PREFIX) else instruction

    def __call__(self, prompts: list[str]) -> dict:
        enc = self.tokenizer([self.text(p) for p in prompts], return_tensors="pt", padding=True, truncation=True,
                             max_length=UMT5_MAX_TOKENS)  # fmt: skip
        ids = self.vocab_map[enc["input_ids"]]
        return {"input_ids": torch.where(ids >= 0, ids, self.unk), "attention_mask": enc["attention_mask"]}


class UMT5Collator:
    """DataLoader ``collate_fn`` for the text Cognition-Sys1: one tokenizer call per batch, split into per-sample
    ``cognition_sys1_inputs`` (same padded length, merged back by :func:`merge_cognition_sys1_inputs`)."""

    def __init__(self, encoder: UMT5InputEncoder) -> None:
        self.encoder = encoder

    def __call__(self, samples: list[dict]) -> list[dict]:
        enc = self.encoder([s["instruction"] for s in samples])
        for i, s in enumerate(samples):
            s["cognition_sys1_inputs"] = {k: v[i] for k, v in enc.items()}
        return list(samples)


class UMT5CognitionSys1(nn.Module):
    """UMT5 encoder over the instruction -> multi-layer fusion -> ``QueryPoolCompressor`` -> ``[B, K, pool_dim]``.

    Images are ignored (train / deploy alike). The encoder sits at ``self.backbone`` so the core's frozen-module and
    checkpoint-exclusion rules (``cognition_sys1.backbone.*``) apply unchanged: frozen (default), it is rebuilt from
    ``model_path`` and never saved; ``pool_trainable`` trains it (fp32, ``lr x lr_scale``, vocabulary embedding frozen)
    and saves it.
    """

    mode = "pool"

    def __init__(self, cfg: CognitionSys1Config) -> None:
        super().__init__()
        import numpy as np
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.cfg = cfg
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
        self.encoder = UMT5InputEncoder(tokenizer, np.load(os.path.join(cfg.model_path, "vocab_map.npy")), cfg)
        self.frozen = not cfg.pool_trainable
        self.backbone = UMT5EncoderModel.from_pretrained(
            cfg.model_path, dtype=torch.bfloat16 if self.frozen else torch.float32
        )
        if self.frozen:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        else:
            self.backbone.get_input_embeddings().weight.requires_grad_(False)  # shared = encoder.embed_tokens
        self.hidden = int(self.backbone.config.d_model)
        blocks = self.backbone.encoder.block
        bad = [i for i in cfg.readout_layers if not -len(blocks) <= i < len(blocks)]
        if bad:
            raise ValueError(f"cognition_sys1.readout_layers {bad} out of range for {len(blocks)} UMT5 blocks")
        self._recorder = LayerOutputRecorder([blocks[i] for i in cfg.readout_layers])
        self.fusion = LayerConcatFusion(len(cfg.readout_layers), self.hidden, cfg.pool_dim, out_norm=False)
        self.compressor = QueryPoolCompressor(cfg.pool_dim, cfg.pool_dim, cfg.pool_queries, num_heads=cfg.pool_heads,
                                              ffn_mult=cfg.pool_ffn_mult, depth=cfg.pool_depth)  # fmt: skip
        self.out_dim = cfg.pool_dim

    def train(self, mode: bool = True) -> UMT5CognitionSys1:
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def fsdp_units(self) -> list[nn.Module]:
        return []

    def collate_fn(self) -> UMT5Collator:
        return UMT5Collator(self.encoder)

    def forward(  # the signature of VLMCognitionSys1.forward
        self, images: torch.Tensor | None, prompts: list[str], enc: dict | None = None
    ) -> torch.Tensor:
        device = self.fusion.proj.weight.device
        enc = self.encoder(prompts) if enc is None else enc
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen), self._recorder:
            self.backbone(input_ids=ids, attention_mask=mask)
        dtype = self.fusion.proj.weight.dtype
        fused = self.fusion([f.to(dtype) for f in self._recorder.outputs()])
        return self.compressor(fused, mask.bool())
