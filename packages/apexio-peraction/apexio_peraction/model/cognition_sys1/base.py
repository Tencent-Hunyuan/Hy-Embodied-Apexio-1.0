"""Shared Cognition-Sys1 building blocks: register embeddings, Perceiver compressor, processor helpers."""

from __future__ import annotations

import os

import torch
from torch import nn

PROCESSOR_DIR = "cognition_sys1_processor"  # in a run directory: the processor Cognition-Sys1 trained with

_ROW_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids")
_IMAGE_KEYS = ("pixel_values", "image_grid_thw")


def use_run_processor(model_cfg, checkpoint_dir: str) -> None:
    """Point ``cognition_sys1.processor_path`` at the run directory's ``PROCESSOR_DIR`` when it has one (training
    writes it): loading a run uses the processor it trained with, whatever its config's processor_path / model_path
    say."""
    from omegaconf import open_dict

    path = os.path.join(checkpoint_dir, PROCESSOR_DIR)
    if os.path.isdir(path):
        with open_dict(model_cfg):
            model_cfg.cognition_sys1.processor_path = path


def use_bundled_model(model_cfg, directory: str) -> None:
    """A relative ``cognition_sys1.model_path`` naming a directory inside ``directory`` becomes that directory's path:
    a pretrained directory ships the encoder its Cognition-Sys1 reads when no hub repository has it (the trimmed
    UMT5). Hub ids and every other path stay as they are."""
    from omegaconf import OmegaConf, open_dict

    path = OmegaConf.select(model_cfg, "cognition_sys1.model_path")
    if not path or os.path.isabs(path) or not os.path.isdir(os.path.join(directory, path)):
        return
    with open_dict(model_cfg):
        model_cfg.cognition_sys1.model_path = os.path.join(directory, path)


def use_pretrained_processor(model_cfg, init_weights: str | None) -> None:
    """A warm start from ``apexio-peraction checkpoint init``'s output reads the pretrained directory it was sliced from
    (the weights' metadata ``pretrained_dir``): its bundled encoder (:func:`use_bundled_model`) and, unless
    ``cognition_sys1.processor_path`` is set, its ``PROCESSOR_DIR``."""
    from omegaconf import OmegaConf, open_dict
    from safetensors import safe_open

    if not init_weights:
        return
    with safe_open(init_weights, "pt") as f:
        pretrained = (f.metadata() or {}).get("pretrained_dir")
    if not pretrained:
        return
    explicit = OmegaConf.select(model_cfg, "cognition_sys1.processor_path")
    if not os.path.isdir(pretrained):
        if explicit:
            return
        raise FileNotFoundError(
            f"{init_weights} was sliced from {pretrained}, which is gone: its {PROCESSOR_DIR}/ "
            "is the processor Cognition-Sys1 trained with (or set model.cognition_sys1.processor_path)"
        )
    use_bundled_model(model_cfg, pretrained)
    if explicit:
        return
    path = os.path.join(pretrained, PROCESSOR_DIR)
    if os.path.isdir(path):
        with open_dict(model_cfg):
            model_cfg.cognition_sys1.processor_path = path


def merge_cognition_sys1_inputs(parts: list[dict]) -> dict:
    """Per-sample parts of ONE processor call (same padded length) -> batched processor outputs."""
    enc = {k: torch.stack([p[k] for p in parts]) for k in _ROW_KEYS if k in parts[0]}
    enc.update({k: torch.cat([p[k] for p in parts]) for k in _IMAGE_KEYS if k in parts[0]})  # text-only: none
    return enc


class RegisterDeltaEmbedding(nn.Module):
    """Frozen base embedding + trainable delta rows for ids ``>= vocab_lo``."""

    def __init__(self, base: nn.Embedding, vocab_lo: int, num_rows: int) -> None:
        super().__init__()
        self.base = base
        self.vocab_lo = int(vocab_lo)
        self.delta = nn.Parameter(torch.zeros(num_rows, base.embedding_dim, dtype=torch.float32))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def embedding_dim(self) -> int:
        return self.base.embedding_dim

    @property
    def num_embeddings(self) -> int:
        return self.base.num_embeddings

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.base(input_ids)
        rows = (input_ids - self.vocab_lo).clamp(min=0)
        hit = (input_ids >= self.vocab_lo).unsqueeze(-1)
        return out + torch.where(hit, self.delta[rows].to(out.dtype), torch.zeros_like(out))


class QueryPoolBlock(nn.Module):
    """One Perceiver block: query self-attention -> cross-attention to the KV sequence -> FFN."""

    def __init__(self, dim: int, *, num_heads: int = 8, ffn_mult: int = 4) -> None:
        super().__init__()
        self.norm_q_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_q_cross = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * ffn_mult), nn.GELU(), nn.Linear(dim * ffn_mult, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        qn = self.norm_q_self(q)
        self_out, _ = self.self_attn(qn, qn, qn, need_weights=False)
        q = q + self_out
        qn = self.norm_q_cross(q)
        kvn = self.norm_kv(kv)
        cross_out, _ = self.cross_attn(qn, kvn, kvn, key_padding_mask=key_padding_mask, need_weights=False)
        q = q + cross_out
        return q + self.ffn(q)


class QueryPoolCompressor(nn.Module):
    """Perceiver-style resampler over a VLM / text encoder sequence.

    ``depth=1`` keeps the legacy layout (one cross-attn + FFN, no query self-attn) so pretrain
    compressor weights still load. ``depth>=2`` stacks that many :class:`QueryPoolBlock`s.
    """

    def __init__(
        self,
        input_dim: int,
        dim: int,
        num_queries: int,
        *,
        num_heads: int = 8,
        ffn_mult: int = 4,
        depth: int = 1,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"pool_depth must be >= 1, got {depth}")
        self.depth = int(depth)
        self.input_proj = nn.Identity() if input_dim == dim else nn.Linear(input_dim, dim)
        self.queries = nn.Parameter(torch.empty(num_queries, dim))
        nn.init.normal_(self.queries, std=0.02)
        self.out_norm = nn.LayerNorm(dim)
        if self.depth == 1:
            self.norm_kv = nn.LayerNorm(dim)
            self.norm_q = nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
            self.ffn = nn.Sequential(nn.Linear(dim, dim * ffn_mult), nn.GELU(), nn.Linear(dim * ffn_mult, dim))
            self.blocks = None
        else:
            self.kv_proj_norm = nn.LayerNorm(dim)
            self.blocks = nn.ModuleList(
                [QueryPoolBlock(dim, num_heads=num_heads, ffn_mult=ffn_mult) for _ in range(self.depth)]
            )

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``seq [B, L, input_dim]``, ``mask [B, L]`` (True = valid) -> ``[B, K, dim]``."""
        key_padding_mask = ~mask & mask.any(dim=1, keepdim=True)
        if self.blocks is None:
            x = self.norm_kv(self.input_proj(seq))
            q = self.norm_q(self.queries).unsqueeze(0).expand(x.shape[0], -1, -1)
            out, _ = self.attn(q, x, x, key_padding_mask=key_padding_mask, need_weights=False)
            q = q + out
            q = q + self.ffn(q)
            return self.out_norm(q)
        kv = self.kv_proj_norm(self.input_proj(seq))
        q = self.queries.unsqueeze(0).expand(kv.shape[0], -1, -1)
        for block in self.blocks:
            q = block(q, kv, key_padding_mask)
        return self.out_norm(q)
