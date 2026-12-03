"""HY-Embodied-0.5 (HunYuanVL-MoT) support for ``cognition_sys1``: Auto* registration and SDPA kernels.

``apexio_peraction._vendor.hunyuan_vl_mot`` is upstream's vendored code (Apache-2.0, Hy-Embodied-0.5-VLA), kept verbatim
apart from optional ``flash_attn`` / ``timm`` fallbacks. Both replacements below are installed by rebinding the module
globals it calls through, so the vendored files stay upgradable:

* ``_flash_attention_forward_mot``: upstream runs a causal varlen pass and then overwrites each image's rows with a
  second, bidirectional one. One masked SDPA is the same attention for every batch size, and masks padding exactly
  instead of relying on upstream's ``B > 1``-only unpad plus zeroed pad keys washing out of softmax. At our prompt
  length the mask is ~1 MB and is built once per forward, not once per layer.
* ``_mask_apply``: upstream loops over the batch and syncs on ``.any()`` twice per modality per call (~2k syncs per
  forward at batch 10 x 32 layers). Flattening the batch avoids those syncs; the attention mask covers padding and the
  decoder layer still zeroes pad positions at the end of every layer.
* ``flash_attn_func`` / ``flash_attn_varlen_func`` (the ViT's own attention): SDPA as well, so training and
  flash-attn-free deployment run the same kernels.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch import nn

_MASK_KEY = "peraction_sdpa_mask"  # memo inside the per-forward mask dict the text model builds


def _sdpa(query, key, value, attn_mask=None, scale=None, is_causal=False):
    """``[*, H, S, D]`` SDPA with grouped-query broadcast."""
    rep = query.shape[-3] // key.shape[-3]
    if rep > 1:
        key, value = key.repeat_interleave(rep, -3), value.repeat_interleave(rep, -3)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, scale=scale, is_causal=is_causal)


def modality_attention_mask(attention_mask: dict, batch: int, q_len: int, kv_len: int, device) -> torch.Tensor:
    """``[B, 1, Sq, Sk]`` bool: causal over text, bidirectional inside each image, no padding keys.

    ``attention_mask`` is the dict the vendored text model passes down: ``v_seqlens`` (per-sample ``[start, end)``
    image spans, a bare tensor when ``B == 1``) and ``padding_mask``.
    """
    cached = attention_mask.get(_MASK_KEY)
    if cached is not None and cached.shape[-2:] == (q_len, kv_len):
        return cached

    mask = torch.ones(q_len, kv_len, dtype=torch.bool, device=device)
    if q_len == kv_len:  # a decode step (q_len 1) sees the whole cached prefix
        mask = mask.tril()
    mask = mask.expand(batch, q_len, kv_len).clone()

    segments = attention_mask["v_seqlens"]
    if q_len == kv_len:
        if not isinstance(segments, list):
            segments = [segments] * batch
        for b, spans in enumerate(segments):
            for start, end in spans.tolist():
                end = min(end, kv_len)  # upstream's segment ends run two tokens past the image
                if end > start:
                    mask[b, start:end, :] = False  # an image attends inside itself only
                    mask[b, start:end, start:end] = True

    padding_mask = attention_mask.get("padding_mask")
    if padding_mask is not None and padding_mask.shape[-1] == kv_len:
        mask &= padding_mask.bool()[:, None, :]
    # A left-pad query row ends up with no visible key, and SDPA turns that into NaN, which survives the layer's
    # `* padding_mask`. Let such rows see themselves; their output is masked out downstream.
    mask |= ~mask.any(-1, keepdim=True) & torch.eye(q_len, kv_len, dtype=torch.bool, device=device)

    mask = mask[:, None]
    attention_mask[_MASK_KEY] = mask
    return mask


def attention_forward_mot(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Drop-in for the vendored ``_flash_attention_forward_mot``: ``[B, H, S, D]`` in, ``[B, S, H, D]`` out."""
    batch, _, q_len, _ = query.shape
    mask = modality_attention_mask(attention_mask, batch, q_len, key.shape[2], query.device)
    return _sdpa(query, key, value, attn_mask=mask, scale=scaling).transpose(1, 2), None


def mask_apply(hidden_states, mask, text_funcs, vision_funcs, out_dims=None, padding_mask=None):
    """Drop-in for the vendored ``_mask_apply``: route text / vision tokens to their own projections."""
    batch, seq, dim = hidden_states.shape
    flat = hidden_states.reshape(batch * seq, dim)
    vision = mask.reshape(batch * seq).bool()
    dims = [dim] * len(text_funcs) if out_dims is None else out_dims
    parts = [
        (rows, [fn(flat[rows]) for fn in funcs]) for rows, funcs in ((~vision, text_funcs), (vision, vision_funcs))
    ]
    # The buffer follows the projections, not the input: under autocast they return bf16 from fp32 weights.
    out = [torch.zeros(batch * seq, d, device=flat.device, dtype=parts[0][1][0].dtype) for d in dims]
    for rows, values in parts:
        for i, value in enumerate(values):
            out[i][rows] = value
    return [o.view(batch, seq, -1) for o in out]


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    """ViT attention, ``[B, S, H, D]`` in and out."""
    out = _sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=softmax_scale, is_causal=causal)
    return out.transpose(1, 2)


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q=None,
    max_seqlen_k=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    **_,
):
    """ViT attention over concatenated images, ``[total, H, D]`` in and out."""
    starts_q, starts_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    lengths = [b - a for a, b in zip(starts_q, starts_q[1:])]
    if len(set(lengths)) == 1 and lengths[0:1] == [starts_k[1] - starts_k[0]]:  # equal-size images: one batched SDPA
        n, length = len(lengths), lengths[0]
        shape = (n, length, *q.shape[1:])
        out = flash_attn_func(q.view(shape), k.view(shape), v.view(shape), softmax_scale=softmax_scale, causal=causal)
        return out.reshape(q.shape)
    out = torch.empty_like(q)
    for i, length in enumerate(lengths):
        if length:
            qs, ks = starts_q[i], starts_k[i]
            seg = _sdpa(
                q[qs : qs + length].transpose(0, 1),
                k[ks : starts_k[i + 1]].transpose(0, 1),
                v[ks : starts_k[i + 1]].transpose(0, 1),
                scale=softmax_scale,
                is_causal=causal,
            )
            out[qs : qs + length] = seg.transpose(0, 1)
    return out


def register_hunyuan_vl_mot() -> None:
    """Register the HunYuanVL-MoT Auto* classes and install the SDPA kernels. Idempotent."""
    from apexio_peraction._vendor.hunyuan_vl_mot import (
        modeling_hunyuan_vl_mot as modeling,  # registers Auto* on import
    )

    modeling._mask_apply = mask_apply
    modeling._flash_attention_forward_mot = attention_forward_mot
    modeling.flash_attn_func = flash_attn_func
    modeling.flash_attn_varlen_func = flash_attn_varlen_func


def unfreeze_vision_tower(visual: nn.Module) -> None:
    """``HYViT2_400MAnyRes`` loads its ViT frozen and runs it under ``no_grad``; train it instead.

    Without this, the ViT parameters take optimizer slots and never receive a gradient.
    """
    for param in visual.parameters():
        param.requires_grad_(True)

    def forward(self, images, cal_attn_pool=False):
        features, sizes, _cls = self._forward_func(images, cal_attn_pool=cal_attn_pool)
        if isinstance(images, list):
            return [self.merger(x, s).squeeze(0) for x, s in zip(features, sizes)]
        features = self.merger(features, sizes)
        return [features.reshape(-1, features.shape[-1])]

    visual.forward = types.MethodType(forward, visual)
