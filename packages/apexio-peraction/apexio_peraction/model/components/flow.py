"""Flow-matching schedule, numerically aligned with the reference flow-matching ``ActionScheduler``.

Convention: ``x_sigma = (1 - sigma) * x0 + sigma * noise`` (sigma = 1 is pure noise); the
network predicts ``noise - x0``; Euler steps ``x <- x + (sigma_next - sigma) * v``.
"""

from __future__ import annotations

import math

import torch


def shifted_sigmas(num_steps: int, shift: float) -> torch.Tensor:
    sigmas = torch.linspace(1.0, 0.0, num_steps + 1)[:-1]
    return shift * sigmas / (1 + (shift - 1) * sigmas)


class FlowScheduler:
    def __init__(self, shift: float = 5.0, num_train_timesteps: int = 1000) -> None:
        self.shift = float(shift)
        self.num_train_timesteps = int(num_train_timesteps)
        self.sigmas = shifted_sigmas(self.num_train_timesteps, self.shift)
        self.timesteps = self.sigmas * self.num_train_timesteps
        self.weights = self._bell_shaped_timestep_weights(self.timesteps, self.num_train_timesteps)
        self._tables: dict = {}  # device -> stacked (sigma, timestep, weight) float32 tables

    @staticmethod
    def _bell_shaped_timestep_weights(timesteps: torch.Tensor, steps: int) -> torch.Tensor:
        y = torch.exp(-2 * ((timesteps - steps / 2) / steps) ** 2)
        y_shifted = y - y.min()
        return y_shifted * (steps / y_shifted.sum())

    def lookup(self, ids: torch.Tensor, device):
        """Table ids (a shared uniform draw) -> (sigma, timestep, loss weight) under this schedule's shift."""
        device = torch.device(device)
        key = str(device)
        if key not in self._tables:
            self._tables[key] = torch.stack([self.sigmas, self.timesteps, self.weights]).to(device, torch.float32)
        sigma, timestep, weight = self._tables[key][:, ids.to(device)]
        return sigma, timestep, weight

    def inference_sigmas(self, num_steps: int) -> list[float]:
        """Sigma grid for ``num_steps`` sync Euler steps, terminated with 0."""
        return [float(s) for s in shifted_sigmas(int(num_steps), self.shift)] + [0.0]


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of ``t`` (sigma * 1000), shape [..., dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float().unsqueeze(-1) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
