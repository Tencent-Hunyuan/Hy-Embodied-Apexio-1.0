"""Optimizer parameter grouping, gradient-accumulation windowing, and LR schedule builders."""

from __future__ import annotations

import itertools
import logging
import math

logger = logging.getLogger(__name__)

# Learned tokens / embedding rows: 2-D but not weight matrices, so no decay either.
NO_DECAY_NAME_PARTS = ("embed", "_pos", "tokens", "queries", ".delta", "_token", "_null")

__all__ = [
    "NO_DECAY_NAME_PARTS",
    "accumulation_windows",
    "base_lr",
    "build_cosine_lambda_scheduler",
    "build_cosine_scheduler",
    "opt_steps_at",
    "split_no_decay_groups",
]


def base_lr(optimizer) -> float:
    """The LR the progress bar and logs show: the highest group's (Cognition-Sys1's group runs at its ``lr_scale``,
    0.1 of it, and comes first)."""
    return max(float(g["lr"]) for g in optimizer.param_groups)


def split_no_decay_groups(groups: list[dict], named: dict) -> list[dict]:
    """Split each param group into a decayed group and a ``<name>/no_decay`` group (weight_decay=0)."""
    names = {id(p): n for n, p in named.items()}
    out = []
    for g in groups:
        decay, keep = [], []
        for p in g["params"]:
            name = names.get(id(p), "")
            (keep if p.ndim < 2 or any(s in name for s in NO_DECAY_NAME_PARTS) else decay).append(p)
        base = {k: v for k, v in g.items() if k != "params"}
        if decay:
            out.append({**base, "params": decay})
        if keep:
            out.append({**base, "params": keep, "weight_decay": 0.0, "name": f"{base.get('name', 'group')}/no_decay"})
    return out


def accumulation_windows(batches, first_batch: int, grad_accum: int, window_fn):
    """Yield ``(batch_in_epoch, batch, window_fn(window), sync)`` one gradient-accumulation window at a time."""
    it, i = iter(batches), first_batch
    while window := list(itertools.islice(it, grad_accum - i % grad_accum)):
        value = window_fn(window)
        for j, batch in enumerate(window):
            i += 1
            yield i, batch, value, j == len(window) - 1


def opt_steps_at(global_step: int, batches_per_epoch: int, grad_accum: int) -> int:
    epochs, rest = divmod(int(global_step), max(int(batches_per_epoch), 1))
    return epochs * math.ceil(batches_per_epoch / grad_accum) + rest // grad_accum


def _lr_shape(cfg) -> tuple[float, float, float]:
    t = cfg.training
    return float(t.learning_rate), float(getattr(t, "warmup_ratio", 0.05)), float(getattr(t, "lr_min_ratio", 0.01))


def build_cosine_scheduler(optimizer, *, total_opt_steps: int, cfg, num_processes: int = 1):
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    base_lr, warmup_ratio, min_ratio = _lr_shape(cfg)
    scale = max(int(num_processes), 1)
    warmup_steps = int(total_opt_steps * warmup_ratio)
    ramp = warmup_steps * scale
    floor = base_lr * min_ratio
    rise = LinearLR(optimizer, start_factor=1.0 / max(ramp, 1), total_iters=ramp)
    fall = CosineAnnealingLR(optimizer, T_max=max(total_opt_steps - warmup_steps, 1) * scale, eta_min=floor)
    schedule = SequentialLR(optimizer, schedulers=[rise, fall], milestones=[ramp])
    logger.info("LR: cosine over %d optimizer steps, %d of warmup, down to %.2e", total_opt_steps, warmup_steps, floor)
    return schedule


def build_cosine_lambda_scheduler(
    optimizer, *, total_opt_steps: int, cfg, num_processes: int = 1, start_opt_step: int = 0
):
    from torch.optim.lr_scheduler import LambdaLR

    _, warmup_ratio, min_ratio = _lr_shape(cfg)
    scale = max(int(num_processes), 1)
    ramp = int(total_opt_steps * warmup_ratio) * scale
    descent = max(total_opt_steps * scale - ramp, 1)
    already = int(start_opt_step) * scale

    def factor(it: int) -> float:
        it += already
        if it < ramp:
            return (it + 1) / max(ramp, 1)
        done = min((it - ramp) / descent, 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * done))

    logger.info(
        "LR: cosine per param group over %d optimizer steps, %d of warmup, down to %.3f of each group's LR",
        total_opt_steps,
        ramp // scale,
        min_ratio,
    )
    return LambdaLR(optimizer, factor)
