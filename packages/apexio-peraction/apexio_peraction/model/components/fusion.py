"""Multi-layer readout fusion shared by Cognition-Sys1 and the vision input path."""

from __future__ import annotations

import torch
from torch import nn


class LayerConcatFusion(nn.Module):
    """Per-layer LayerNorm -> concat along features -> Linear (-> optional LayerNorm).

    The inputs are intermediate residual streams whose scale grows with depth, so every
    layer gets its own learnable LayerNorm before the concat.
    """

    def __init__(self, num_layers: int, in_dim: int, out_dim: int, *, out_norm: bool) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(in_dim) for _ in range(num_layers))
        self.proj = nn.Linear(num_layers * in_dim, out_dim)
        self.out_norm = nn.LayerNorm(out_dim) if out_norm else nn.Identity()

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        if len(feats) != len(self.norms):
            raise ValueError(f"expected {len(self.norms)} layers, got {len(feats)}")
        x = torch.cat([norm(f) for norm, f in zip(self.norms, feats)], dim=-1)
        return self.out_norm(self.proj(x))


class LayerOutputRecorder:
    """Forward hooks that record the outputs of selected sub-modules (e.g. decoder layers).

    Independent of HF ``output_hidden_states`` index conventions, which differ between
    transformers versions.
    """

    def __init__(self, modules: list[nn.Module]) -> None:
        self._outputs: list[torch.Tensor | None] = [None] * len(modules)
        self._handles = [m.register_forward_hook(self._make_hook(i)) for i, m in enumerate(modules)]
        self.active = False

    def _make_hook(self, index: int):
        def hook(_module, _args, output):
            if self.active:
                self._outputs[index] = output[0] if isinstance(output, (tuple, list)) else output

        return hook

    def start(self) -> None:
        self._outputs = [None] * len(self._outputs)
        self.active = True

    def stop(self) -> None:
        self.active = False

    def __enter__(self) -> LayerOutputRecorder:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def outputs(self) -> list[torch.Tensor]:
        missing = [i for i, o in enumerate(self._outputs) if o is None]
        if missing:
            raise RuntimeError(f"layer hooks {missing} did not fire")
        out = list(self._outputs)
        self._outputs = [None] * len(self._outputs)
        return out
