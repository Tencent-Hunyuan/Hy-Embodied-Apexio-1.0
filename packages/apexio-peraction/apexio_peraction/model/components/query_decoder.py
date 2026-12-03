"""Train-only spatial cross-attention Query Decoder for intent queries Q (``layout.num_intent_queries`` rows).

N clean learnable rows of the Action Expert (the ``intent_queries`` block, see ``mot.BLOCKS``) form a deterministic
intent latent; during training this decoder maps their last-layer states into per-patch goal-directed visual feature
residuals ``v_{t+H} - v_t`` (supervised by MSE, ``loss.intent``). Each query (one per future frame, camera and patch)
is a position embedding plus the current-frame feature at its own patch; it cross-attends to the N intent latents
only, never to the other patches. Discarded at inference by default.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from apexio_peraction.model.components.mot import RMSNorm, SwiGLU, swiglu_hidden


class QueryDecoder(nn.Module):
    def __init__(self, dim: int, unit_dims: list[int], unit_tokens: list[int], num_future: int) -> None:
        """``unit_dims`` / ``unit_tokens``: per camera, the target width and token count (``_target_units`` order)."""
        super().__init__()
        self.width = width = max(dim // 2, 1)
        self.heads = max(1, width // 64)
        self.unit_tokens = tuple(unit_tokens)
        self.num_future = num_future
        self.kv_norm = RMSNorm(dim)
        self.kv = nn.Linear(dim, 2 * width, bias=False)
        self.cur_in = nn.ModuleList(nn.Linear(d, width) for d in unit_dims)
        self.pos = nn.Parameter(torch.randn(num_future * sum(unit_tokens), width) * 0.02)
        self.q_norm = RMSNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.mlp_norm = RMSNorm(width)
        self.mlp = SwiGLU(width, swiglu_hidden(width, 4, multiple=min(256, width)))
        self.out_norm = RMSNorm(width)
        self.out = nn.ModuleList(nn.Linear(width, d) for d in unit_dims)
        for head in self.out:  # predicts a zero residual (= copy the current frame) at init
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, latents: torch.Tensor, current: list[torch.Tensor]) -> list[torch.Tensor]:
        """``latents [B, N, D]``, ``current``: per camera ``[B, P_c, d_c]`` -> per (future frame, camera) float
        residuals ``[B, P_c, d_c]`` (``_target_units`` order)."""
        dtype = self.kv.weight.dtype
        B, n_cam = latents.shape[0], len(current)
        query = torch.cat([self.cur_in[c](current[c].to(dtype)) for _ in range(self.num_future) for c in range(n_cam)],
                          dim=1) + self.pos.to(dtype)  # fmt: skip
        hd = self.width // self.heads

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, t.shape[1], self.heads, hd).transpose(1, 2)

        k, v = self.kv(self.kv_norm(latents).to(dtype)).chunk(2, dim=-1)
        attn = F.scaled_dot_product_attention(heads(self.q(self.q_norm(query))), heads(k), heads(v))
        h = query + self.o(attn.transpose(1, 2).reshape(B, -1, self.width))
        h = self.out_norm(h + self.mlp(self.mlp_norm(h)))
        out, cursor = [], 0
        for _ in range(self.num_future):
            for c in range(n_cam):
                n = self.unit_tokens[c]
                out.append(self.out[c](h[:, cursor : cursor + n]).float())
                cursor += n
        return out
