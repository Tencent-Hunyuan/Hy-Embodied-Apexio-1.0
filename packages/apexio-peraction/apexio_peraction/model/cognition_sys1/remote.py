"""Weightless deploy stand-in for remote Cognition-Sys1 serving."""

from __future__ import annotations

import torch
from torch import nn

from apexio_peraction.model.config import CognitionSys1Config


class RemoteCognitionSys1(nn.Module):
    """Weightless deploy stand-in for :class:`VLMCognitionSys1`: ``fetch(images, prompts) -> [B, K, out_dim]`` asks a
    Cognition-Sys1 server, which holds the VLM backbone + fusion + compressor (UMT5 is text-only, not worth a hop)."""

    frozen = False

    def __init__(self, cfg: CognitionSys1Config, fetch) -> None:
        super().__init__()
        if cfg.kind == "umt5":
            raise ValueError("RemoteCognitionSys1 supports multimodal VLMs only (UMT5 is text-only)")
        self.out_dim = cfg.fused_dim if cfg.mode == "register" else cfg.pool_dim
        self.fetch = fetch
        self.register_buffer("_anchor", torch.empty(0), persistent=False)  # follows .to(device)

    def fsdp_units(self) -> list[nn.Module]:
        return []

    def forward(  # the signature of VLMCognitionSys1.forward
        self, images: torch.Tensor, prompts: list[str], enc: dict | None = None
    ) -> torch.Tensor:
        return self.fetch(images, prompts).to(self._anchor.device)
