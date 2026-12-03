"""Mixture-of-Transformers backbone: per-expert adaLN / QKV / FFN, one joint attention per layer.

Token layout (contiguous blocks, see ``SequenceLayout``)::

    perception : [V_ctx | S_ctx]                          clean
    action     : [G_t | R | Q | A_tgt]                    G_t, R, Q clean
    prediction : [A_cond | S_tgt | V_tgt]

G_t = Cognition-Sys1 cached goal tokens, R = readout rows, Q = intent query rows. Static block mask (rank order
perception 0, cognition_sys1 1, readout / intent_queries 2, a_tgt 3, a_cond 5, s_tgt 6, v_tgt 7): query q sees key k
iff rank(k) <= rank(q), and prediction rows (rank >= 5) never see action-branch rows (rank 1-3). So G_t reads the
perception rows but neither perception nor prediction rows read G_t (strict goal isolation: no prediction loss reaches
Cognition-Sys1 or the Action Expert); A_tgt reads G_t, R and Q.

Every layer entry point goes through ``forward(mode=...)`` so FSDP2 unshard hooks always fire.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from apexio_peraction.model.config import EXPERTS

# block name -> (expert, rank). Dict order fixes the block-embedding row (checkpoints depend on it); rows stop at
# "cognition_sys1": the intent query rows are learnable, so they have none.
BLOCKS = {
    "v_ctx": ("perception", 0),
    "s_ctx": ("perception", 0),
    "readout": ("action", 2),
    "a_tgt": ("action", 3),
    "a_cond": ("prediction", 5),
    "s_tgt": ("prediction", 6),
    "v_tgt": ("prediction", 7),
    "cognition_sys1": ("action", 1),
    "intent_queries": ("action", 2),
}
BLOCK_INDEX = {name: i for i, name in enumerate(BLOCKS)}
ACTION_BRANCH_RANKS = (1, 3)
PREDICTION_MIN_RANK = 5


def swiglu_hidden(dim: int, mult: float, multiple: int = 256) -> int:
    """SwiGLU hidden width matching a GELU FFN of ``mult * dim`` (2/3 rule, rounded)."""
    return max(multiple, int(round(2 * mult * dim / 3 / multiple)) * multiple)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


def low_rank_adaln(dim: int, out_dim: int, rank: int) -> nn.Sequential:
    """``SiLU -> Linear(d, r) -> Linear(r, out)`` with a zero-initialised up-projection (adaLN-Zero)."""
    module = nn.Sequential(nn.SiLU(), nn.Linear(dim, rank, bias=False), nn.Linear(rank, out_dim))
    nn.init.zeros_(module[-1].weight)
    nn.init.zeros_(module[-1].bias)
    return module


# ----------------------------------------------------------------------------- RoPE


def rope_tables(coords: torch.Tensor, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """3D (t, y, x) RoPE tables for ``coords [L, 3]`` -> ``(cos, sin)`` of shape [L, 3 * per_axis].

    Each axis rotates ``per_axis`` channels in interleaved pairs; the remaining channels pass through.
    """
    per_axis = (head_dim // 3) // 2 * 2
    half = per_axis // 2
    inv_freq = 1.0 / (theta ** (torch.arange(half, dtype=torch.float32, device=coords.device) / half))
    cos, sin = [], []
    for axis in range(3):
        angles = coords[:, axis : axis + 1].float() * inv_freq
        cos.append(torch.repeat_interleave(torch.cos(angles), 2, dim=-1))
        sin.append(torch.repeat_interleave(torch.sin(angles), 2, dim=-1))
    return torch.cat(cos, dim=-1), torch.cat(sin, dim=-1)


def _rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``x [B, H, L, hd]``; ``cos/sin [L, r]`` with ``r <= hd``."""
    r = cos.shape[-1]
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    rotated = x[..., :r] * cos + _rotate_pairs(x[..., :r]) * sin
    return torch.cat([rotated, x[..., r:]], dim=-1) if r < x.shape[-1] else rotated


# ----------------------------------------------------------------------------- layout


@dataclass(frozen=True)
class TokenBlockSpec:
    """A run of tokens inside an expert span that shares one adaLN condition."""

    start: int  # relative to the span start
    end: int
    cond: str  # key into the per-forward condition dict


@dataclass(frozen=True)
class TokenSpan:
    expert: str
    start: int
    end: int
    pieces: tuple[TokenBlockSpec, ...]


@dataclass(frozen=True)
class TokenBlock:
    name: str
    start: int
    end: int
    cond: str


class SequenceLayout:
    """Contiguous block layout for one sequence view (``full``, ``prefix`` or ``query``)."""

    def __init__(self, blocks: list[tuple[str, int, str]]) -> None:
        cursor = 0
        self.blocks: list[TokenBlock] = []
        for name, length, cond in blocks:
            if length <= 0:
                continue
            self.blocks.append(TokenBlock(name, cursor, cursor + length, cond))
            cursor += length
        self.length = cursor
        spans: list[TokenSpan] = []
        for block in self.blocks:
            expert = BLOCKS[block.name][0]
            if spans and spans[-1].expert == expert:
                prev = spans[-1]
                last = prev.pieces[-1]
                if last.cond == block.cond:
                    pieces = prev.pieces[:-1] + (TokenBlockSpec(last.start, block.end - prev.start, last.cond),)
                else:
                    pieces = prev.pieces + (
                        TokenBlockSpec(block.start - prev.start, block.end - prev.start, block.cond),
                    )
                spans[-1] = TokenSpan(expert, prev.start, block.end, pieces)
            else:
                spans.append(
                    TokenSpan(expert, block.start, block.end, (TokenBlockSpec(0, block.end - block.start, block.cond),))
                )
        if len({s.expert for s in spans}) != len(spans):
            raise ValueError("each expert must occupy one contiguous span")
        self.spans = tuple(spans)

    def block(self, name: str) -> TokenBlock:
        for block in self.blocks:
            if block.name == name:
                return block
        raise KeyError(name)

    def has(self, name: str) -> bool:
        return any(b.name == name for b in self.blocks)

    def ranks(self) -> torch.Tensor:
        ranks = torch.empty(self.length, dtype=torch.long)
        for block in self.blocks:
            ranks[block.start : block.end] = BLOCKS[block.name][1]
        return ranks

    def attention_mask(self) -> torch.Tensor:
        """Bool ``[L, L]``, True = query row may attend to key column."""
        r = self.ranks()
        return _visible(r[:, None], r[None, :])

    def block_mask(self, device: torch.device, rows: tuple[int, int] | None = None):
        """``attention_mask`` (query ``rows[0]:rows[1]`` only, if given) as a flex-attention ``BlockMask`` (fully
        masked tiles are skipped)."""
        from torch.nn.attention.flex_attention import create_block_mask

        start, end = rows if rows is not None else (0, self.length)
        r = self.ranks().to(device)

        def mask_mod(_b, _h, q_idx, kv_idx):
            return _visible(r[q_idx + start], r[kv_idx])

        return create_block_mask(mask_mod, B=None, H=None, Q_LEN=end - start, KV_LEN=self.length, device=device)

    def camera_block_mask(self, keys: torch.Tensor, block: int = 128):
        """``block_mask`` that also hides the key columns where ``keys`` (``[B, L]`` bool) is False. ``keys`` is read
        by the kernel, so rewriting it in place reuses this mask (one object: no recompiles). No tile is marked full:
        a full tile skips ``mask_mod`` and would let absent-camera keys through."""
        from torch.nn.attention.flex_attention import BlockMask

        r = self.ranks().to(keys.device)

        def mask_mod(b, _h, q_idx, kv_idx):
            return _visible(r[q_idx], r[kv_idx]) & keys[b, kv_idx]

        n = -(-self.length // block)
        dense = torch.zeros(n * block, n * block, dtype=torch.bool)
        dense[: self.length, : self.length] = self.attention_mask()
        tiles = dense.view(n, block, n, block).any(dim=3).any(dim=1)
        order = torch.argsort((~tiles).int(), dim=-1, stable=True)  # visible tiles first
        return BlockMask.from_kv_blocks(
            tiles.sum(-1).int()[None, None].to(keys.device),
            order.int()[None, None].to(keys.device),
            BLOCK_SIZE=block,
            mask_mod=mask_mod,
            seq_lengths=(self.length, self.length),
        )


def _visible(rq: torch.Tensor, rk: torch.Tensor) -> torch.Tensor:
    key_action = (rk >= ACTION_BRANCH_RANKS[0]) & (rk <= ACTION_BRANCH_RANKS[1])
    return (rk <= rq) & ~((rq >= PREDICTION_MIN_RANK) & key_action)


_FLEX_COMPILED = None


def _flex_attention(q, k, v, block_mask):
    """``flex_attention`` only emits a fused kernel when compiled; outside a compile region wrap it once."""
    global _FLEX_COMPILED
    from torch.nn.attention.flex_attention import flex_attention

    if torch.compiler.is_compiling():
        return flex_attention(q, k, v, block_mask=block_mask)
    if _FLEX_COMPILED is None:
        configure_compile()
        _FLEX_COMPILED = torch.compile(flex_attention)
    return _FLEX_COMPILED(q, k, v, block_mask=block_mask)


# ----------------------------------------------------------------------------- modules


class MoTExpert(nn.Module):  # used through its own methods, not forward
    def __init__(self, dim: int, heads: int, ffn_hidden: int, adaln_rank: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.adaln = low_rank_adaln(dim, 6 * dim, adaln_rank)
        self.norm_attn = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = nn.Linear(dim, dim, bias=False)
        self.norm_ffn = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden)

    def qkv_heads(self, h: torch.Tensor):
        B, L, _ = h.shape
        q, k, v = self.qkv(h).view(B, L, 3, self.heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q.transpose(1, 2))
        k = self.k_norm(k.transpose(1, 2))
        return q, k, v.transpose(1, 2)


def _by_piece(t: torch.Tensor, pieces: tuple[TokenBlockSpec, ...], fn) -> torch.Tensor:
    if len(pieces) == 1:
        return fn(t, pieces[0].cond)
    return torch.cat([fn(t[:, p.start : p.end], p.cond) for p in pieces], dim=1)


class MoTLayer(nn.Module):
    """adaLN self-attention (joint across experts) -> adaLN FFN (one GEMM chain per expert span)."""

    def __init__(  # `compile` is the keyword callers pass
        self, dim: int, heads: int, ffn_hidden: dict[str, int], adaln_rank: int, *, compile: bool = False
    ) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.compiled = compile
        if compile:
            configure_compile()
        self.experts = nn.ModuleDict({name: MoTExpert(dim, heads, ffn_hidden[name], adaln_rank) for name in EXPERTS})

    def _mods(self, layout: SequenceLayout, conds: dict[str, torch.Tensor]):
        mods: dict[tuple[str, str], tuple[torch.Tensor, ...]] = {}
        for span in layout.spans:
            expert = self.experts[span.expert]
            for piece in span.pieces:
                key = (span.expert, piece.cond)
                if key not in mods:
                    mods[key] = tuple(m.unsqueeze(1) for m in expert.adaln(conds[piece.cond]).chunk(6, dim=-1))
        return mods

    def _self_attention(self, x, layout, mods, rope, attn_mask, prefix_kv, probe=None):
        qs, ks, vs = [], [], []
        for span in layout.spans:
            expert = self.experts[span.expert]
            h = expert.norm_attn(x[:, span.start : span.end])

            def modulate(t, cond, e=span.expert):
                scale, shift = mods[(e, cond)][0], mods[(e, cond)][1]
                return t * (1 + scale) + shift

            q, k, v = expert.qkv_heads(_by_piece(h, span.pieces, modulate))
            qs.append(q)
            ks.append(k)
            vs.append(v)
        q, k, v = torch.cat(qs, dim=2), torch.cat(ks, dim=2), torch.cat(vs, dim=2)
        cos, sin = rope
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        q, k = q.to(v.dtype), k.to(v.dtype)
        own_kv = (k, v)
        if prefix_kv is not None:
            k = torch.cat([prefix_kv[0], k], dim=2)
            v = torch.cat([prefix_kv[1], v], dim=2)
        if probe is not None:
            scores = q.float() @ k.float().transpose(-1, -2) * q.shape[-1] ** -0.5
            if isinstance(attn_mask, torch.Tensor):  # dense (static or with absent-camera keys hidden)
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            elif hasattr(attn_mask, "mask_mod"):  # flex BlockMask (static or with absent-camera keys hidden)
                i = torch.arange(scores.shape[-1], device=scores.device)
                b = torch.arange(scores.shape[0], device=scores.device)[:, None, None]
                visible = attn_mask.mask_mod(b, 0, i[None, :, None], i[None, None, :])
                scores = scores.masked_fill(~visible[:, None], float("-inf"))
            elif prefix_kv is None:  # full / prefix sequence: the static block mask (query rows see their whole prefix)
                scores = scores.masked_fill(~layout.attention_mask().to(scores.device), float("-inf"))
            probe(torch.softmax(scores, -1).mean(1))
        if attn_mask is None or isinstance(attn_mask, torch.Tensor):
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            attn = _flex_attention(q, k, v, attn_mask)
        attn = attn.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.dim)
        out = []
        for span in layout.spans:
            expert = self.experts[span.expert]
            y = expert.out(attn[:, span.start : span.end])

            def gate(t, cond, e=span.expert):
                return mods[(e, cond)][2] * t

            out.append(x[:, span.start : span.end] + _by_piece(y, span.pieces, gate))
        return torch.cat(out, dim=1) if len(out) > 1 else out[0], own_kv

    def _ffn(self, x, layout, mods):
        out = []
        for span in layout.spans:
            expert = self.experts[span.expert]
            xs = x[:, span.start : span.end]

            def modulate(t, cond, e=span.expert):
                return t * (1 + mods[(e, cond)][3]) + mods[(e, cond)][4]

            def gate(t, cond, e=span.expert):
                return mods[(e, cond)][5] * t

            h = expert.norm_ffn(xs)
            # One FFN GEMM chain per expert span; only the adaLN modulation / gate differ per piece.
            y = _by_piece(expert.ffn(_by_piece(h, span.pieces, modulate)), span.pieces, gate)
            out.append(xs + y)
        return torch.cat(out, dim=1) if len(out) > 1 else out[0]

    def forward(
        self,
        x: torch.Tensor,
        *,
        mode: str,
        layout: SequenceLayout,
        conds: dict[str, torch.Tensor],
        rope: tuple[torch.Tensor, torch.Tensor],
        attn_mask: torch.Tensor | None = None,
        prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        probe=None,
    ):
        """``mode``: ``full`` (training sequence), ``prefix`` (returns x and its own K/V), ``query`` (action or
        prediction rows against a cached prefix K/V). ``probe(t)`` (eager) is called with the head-mean attention
        ``[B, queries, keys]``."""
        if mode == "full" and self.compiled and probe is None and not torch.compiler.is_compiling():
            # Compiled inside forward, so FSDP2's unshard / reshard hooks stay outside the graph. Inside an outer
            # compile the layer is traced inline: nesting this graph breaks flex lowering.
            return _compiled_full(self, x, layout, conds, rope, attn_mask)
        mods = self._mods(layout, conds)
        x, own_kv = self._self_attention(
            x, layout, mods, rope, attn_mask, prefix_kv if mode == "query" else None, probe
        )
        x = self._ffn(x, layout, mods)
        if mode == "prefix":
            return x, own_kv
        return x


def _full_body(layer: MoTLayer, x, layout, conds, rope, attn_mask):
    mods = layer._mods(layout, conds)
    x, _ = layer._self_attention(x, layout, mods, rope, attn_mask, None)
    return layer._ffn(x, layout, mods)


# One graph shared by every layer (parameters are graph inputs, not guarded by identity).
_compiled_full = torch.compile(_full_body)

_COMPILE_CONFIGURED = False


def configure_hip_inductor() -> None:
    """Hygon DCU (HIP/DTK) inductor knobs so the compiled MoT layer builds and runs; no-op on CUDA.

    - ``alignment_asserts`` off: ROCm flash attention returns its philox seed/offset as views of one
      int64 buffer (``storage_offset=1``), which trips inductor's 16-byte output assert although no
      generated kernel reads them.
    - Hygon's ``TRITON_MAX_BLOCK['Y']`` is 2048 while pointwise heuristics can emit ``YBLOCK=4096`` on
      long sequences (``YBLOCK too large``): clamp generated tiles and skip the pointwise autotune.
    - mix-order reduction off: fusing RMSNorm's row reduction (dx) with its column reduction (weight
      grad over tokens) into one ``MixOrderReductionGrid`` kernel aborts the HCU
      ``TritonAMDGPUCanonicalizePointers`` pass (SIGABRT). ``TORCHINDUCTOR_MIX_ORDER_REDUCTION=1`` keeps it.
    """
    if not getattr(torch.version, "hip", None):
        return
    import torch._inductor.config as inductor_config

    inductor_config.alignment_asserts = False
    mix_order = os.environ.get("TORCHINDUCTOR_MIX_ORDER_REDUCTION") == "1"
    owners = [c for c in (inductor_config.triton, inductor_config) if hasattr(c, "mix_order_reduction")]
    for owner in owners:
        owner.mix_order_reduction = mix_order
    if not owners:
        import warnings

        warnings.warn(
            "inductor has no mix_order_reduction knob; export TORCHINDUCTOR_MIX_ORDER_REDUCTION=0", stacklevel=2
        )
    inductor_config.triton.autotune_pointwise = False
    nthreads = max(1, int(os.environ.get("TORCHINDUCTOR_COMPILE_THREADS", "1")))
    inductor_config.compile_threads = nthreads
    try:
        from torch._inductor.runtime import triton_heuristics
        from torch._inductor.runtime.hints import TRITON_MAX_BLOCK
    except ImportError:
        return
    orig_config, orig_check = triton_heuristics.triton_config, triton_heuristics.check_max_block

    def clamped_config(size_hints, x, y=None, z=None, **kwargs):
        x = min(int(x), int(TRITON_MAX_BLOCK["X"]))
        y = None if y is None else min(int(y), int(TRITON_MAX_BLOCK["Y"]))
        z = None if z is None else min(int(z), int(TRITON_MAX_BLOCK["Z"]))
        return orig_config(size_hints, x, y, z, **kwargs)

    def clamp_then_check(cfg):
        for var, val in list(cfg.items()):
            cap = TRITON_MAX_BLOCK.get(var[: -len("BLOCK")]) if var.endswith("BLOCK") else None
            if isinstance(val, int) and cap is not None and val > int(cap):
                cfg[var] = int(cap)
        return orig_check(cfg)

    triton_heuristics.triton_config = clamped_config
    triton_heuristics.check_max_block = clamp_then_check


def configure_compile() -> None:
    """Global torch knobs for the per-layer compile (perf/robustness only, numerics untouched). Idempotent."""
    global _COMPILE_CONFIGURED
    if _COMPILE_CONFIGURED:
        return
    import torch._inductor.config as inductor_config
    from torch import _dynamo

    _dynamo.config.optimize_ddp = False  # DDPOptimizer would re-split the layer graph into buckets
    # Unsupported once automatic-dynamic shapes kick in (sequence length varies across batches).
    if hasattr(inductor_config.triton, "coalesce_tiling_analysis"):  # absent before torch 2.8
        inductor_config.triton.coalesce_tiling_analysis = False
    configure_hip_inductor()
    _COMPILE_CONFIGURED = True


class MoTFinalLayer(nn.Module):
    """RMSNorm with adaLN shift/scale (zero-init), applied per piece."""

    def __init__(self, dim: int, adaln_rank: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.adaln = low_rank_adaln(dim, 2 * dim, adaln_rank)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaln(cond).unsqueeze(1).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


def init_linear_(module: nn.Module) -> None:
    """Xavier-uniform init for Linear layers, leaving explicitly zero-initialised ones at zero."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            if not torch.any(m.weight):
                continue
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
