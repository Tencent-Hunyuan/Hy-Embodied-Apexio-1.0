"""Every-step gradient-norm record, per-part norms and grad-norm spike reports (``training.grad_diagnostics``).

The trainer only syncs the host on logged steps (``metrics_log_steps``), so a spike between two logged steps was
invisible. Here every optimizer step's grad norm (and, under HSDP, the per-part norms ``hsdp.clip_grad_norm_`` takes
from the same pass) is appended to a GPU buffer, and ``flush`` copies the whole window to the host once per logged
step: swanlab gets the window mean / max, ``metrics.jsonl`` every step.

A spike is a step whose grad norm exceeds ``spike_ratio`` x the median of the last ``spike_history`` steps (none
before ``MIN_HISTORY`` steps: warmup norms are large anyway). Under HSDP the gradient is already rank-averaged, so
the report locates the suspect batch by each rank's *local mean* loss and its sources: the loss the model returns is
divided by the window-global ``loss_norm`` denominator, i.e. proportional to the local sum, and is rescaled to
``loss * loss_norm / local valid count`` before ranks are compared. A high loss points at a batch, not a cause.
"""

from __future__ import annotations

import logging
from collections import Counter, deque

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

LOSS_KEYS = ("action", "state", "vision")
MIN_HISTORY = 200
MIN_PART_SHARE = 0.01


def _world() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


def parameter_parts(named_parameters) -> tuple[list[str], dict[int, int]]:
    """Part = first name segment (``<part>.``: ``layers``, ``cognition_sys1``, ...); parts holding < 1% of the trainable
    parameters (``block_embed`` and the like) are merged into ``misc``. Returns ``(part names, id(param) -> part
    index)``."""
    named = [(n.split(".")[0], p) for n, p in named_parameters if p.requires_grad]
    size = Counter()
    for part, p in named:
        size[part] += p.numel()
    total = sum(size.values())
    keep = sorted(k for k, v in size.items() if v >= MIN_PART_SHARE * total)
    names = keep + (["misc"] if len(keep) < len(size) else [])
    return names, {id(p): keep.index(part) if part in keep else len(keep) for part, p in named}


class GradDiagnostics:
    def __init__(self, *, spike_ratio: float, spike_history: int, parts: list[str] | None = None,
                 part_of: dict[int, int] | None = None, is_main: bool, run_dir: str | None) -> None:  # fmt: skip
        self.parts = list(parts or [])
        self.part_of = part_of if self.parts else None
        self.spike_ratio = float(spike_ratio)
        self.history: deque[float] = deque(maxlen=int(spike_history))
        self.is_main = is_main
        self.run_dir = run_dir
        self._micro: list[tuple] = []  # current accumulation window: (loss[3] gpu, norm[3] gpu, count[3] cpu)
        self._sources: Counter = Counter()
        self._steps: list[tuple] = []  # per optimizer step: (opt_step, [1 + n_parts] gpu, micro list, Counter)

    def observe_micro(self, batch, losses: dict, loss_norm: dict | None, counts: dict | None) -> None:
        """One micro-batch: its sources and local loss terms (kept on the device, no host sync)."""
        samples = batch if isinstance(batch, list) else [batch]
        # sample dicts may name their source (``_dataset_name``); other collates hand tensors
        self._sources.update(str(s.get("_dataset_name", "-")) if isinstance(s, dict) else "-" for s in samples)
        device = losses["total"].device
        extras = losses.get("extras") or {}
        # no host->device copies here: a blocking H2D copy synchronizes the stream every micro-batch
        nan = torch.full((), float("nan"), device=device)

        def scalar(v):
            return v.detach().float().reshape(()).to(device, non_blocking=True) if torch.is_tensor(v) else nan

        loss = torch.stack([scalar(losses.get("action")), scalar(extras.get("loss_state")),
                            scalar(extras.get("loss_vision"))])  # fmt: skip
        if loss_norm is None:  # the model averaged over the local samples itself
            norm, count = torch.ones(3, device=device), torch.ones(3)
        else:
            norm = torch.stack([scalar(loss_norm.get(k)) for k in LOSS_KEYS])
            count = torch.tensor([float(counts[k]) if counts and k in counts else float("nan") for k in LOSS_KEYS])
        self._micro.append((loss, norm, count))

    def observe_step(self, opt_step: int, grad_norm: torch.Tensor, parts: torch.Tensor | None = None) -> None:
        vec = grad_norm.detach().float().reshape(1)
        if parts is not None:
            vec = torch.cat([vec, parts.detach().float().to(vec.device)])
        self._steps.append((opt_step, vec, self._micro, self._sources))
        self._micro, self._sources = [], Counter()

    def flush(self, step: int) -> tuple[dict, dict]:
        """Every rank, at the same (logged) steps: a spike report is collective. Returns ``(scalars, record_extras)``:
        window statistics for swanlab + jsonl, and the per-step lists for jsonl only."""
        if not self._steps:
            return {}, {}
        steps, self._steps = self._steps, []
        vals = torch.stack([v for _, v, _, _ in steps]).cpu().numpy()  # the window's single host copy
        opt_steps = [s for s, _, _, _ in steps]
        gn = vals[:, 0]
        scalars = {"grad_norm_mean": float(gn.mean()), "grad_norm_max": float(gn.max())}
        extras = {"grad_norm_steps": [[s, float(g)] for s, g in zip(opt_steps, gn)]}
        for j, name in enumerate(self.parts):
            scalars[f"grad_norm/{name}"] = float(vals[:, 1 + j].mean())
            scalars[f"grad_norm_max/{name}"] = float(vals[:, 1 + j].max())
        if self.parts:
            extras["grad_norm_parts_steps"] = {name: vals[:, 1 + j].tolist() for j, name in enumerate(self.parts)}

        threshold = self.spike_ratio * float(np.median(self.history)) if len(self.history) >= MIN_HISTORY else None
        self.history.extend(gn.tolist())
        spikes = [i for i, g in enumerate(gn) if threshold is not None and g > threshold]
        worst = max(spikes, key=lambda i: gn[i]) if spikes else -1
        if _world() > 1:  # rank 0 decides: a rank that judged a borderline step differently would hang the gather
            flag = torch.tensor([worst], device=_device())
            dist.broadcast(flag, src=0)
            worst = int(flag.item())
        if spikes:
            extras["grad_spikes"] = [[opt_steps[i], float(gn[i])] for i in spikes]
        if worst >= 0:
            self._report(step, opt_steps[worst], vals[worst], threshold, steps[worst][2], steps[worst][3])
        return scalars, extras

    @staticmethod
    def local_mean(micro: list[tuple]) -> np.ndarray:
        """Window mean over micro-batches of ``loss * loss_norm / local count``; NaN where nothing was valid."""
        if not micro:
            return np.full(len(LOSS_KEYS), np.nan)
        loss = torch.stack([m[0] for m in micro]).cpu().numpy()
        norm = torch.stack([m[1] for m in micro]).cpu().numpy()
        count = torch.stack([m[2] for m in micro]).numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            per = np.where(count > 0, loss * norm / count, np.nan)
        return np.array([np.nanmean(c) if np.isfinite(c).any() else np.nan for c in per.T])

    def _report(self, step, opt_step, vec, threshold, micro, sources) -> None:
        mine = self.local_mean(micro)
        if _world() > 1:
            local = torch.tensor(mine, dtype=torch.float32, device=_device())
            table = [torch.empty_like(local) for _ in range(dist.get_world_size())]
            dist.all_gather(table, local)
            table = torch.stack(table).cpu().numpy()
            all_sources = [None] * dist.get_world_size()
            dist.all_gather_object(all_sources, dict(sources))
        else:
            table, all_sources = mine[None], [dict(sources)]
        if not self.is_main:
            return
        action = np.where(np.isfinite(table[:, 0]), table[:, 0], -np.inf)
        top = [int(r) for r in np.argsort(-action)[:3]]
        ranks = [{"rank": r, **{f"loss_{k}": float(table[r, i]) for i, k in enumerate(LOSS_KEYS)},
                  "sources": all_sources[r]} for r in top]  # fmt: skip
        parts = {name: float(vec[1 + j]) for j, name in enumerate(self.parts)}
        logger.warning(
            "[grad-spike] step=%d opt_step=%d grad_norm=%.4g (threshold %.4g) | parts: %s | top ranks by local "
            "loss_action: %s", step, opt_step, vec[0], threshold, " ".join(f"{k}={v:.3g}" for k, v in parts.items()),
            "; ".join(f"r{x['rank']}={x['loss_action']:.4g} {x['sources']}" for x in ranks),
        )  # fmt: skip
        from apexio_peraction.train.action_eval import append_metrics

        append_metrics(self.run_dir, {"step": step, "type": "grad_spike", "opt_step": opt_step,
                                          "grad_norm": float(vec[0]), "threshold": threshold, "parts": parts,
                                          "top_ranks": ranks})  # fmt: skip
