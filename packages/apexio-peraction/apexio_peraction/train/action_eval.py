"""In-training denoised-action evaluation (``eval_action_l1`` and instruction-swap sensitivity probes).

Definition:

* subset: per task, ``samples_per_task`` evenly spaced indices of the val dataset's sample order
  (file order x stitched step; ``<= 0``: all of them), ranks take ``indices[rank::world]``;
* prediction: deploy path (target actions zeroed), ``denoise_steps`` Euler steps, one fixed
  ``N(0, I)`` draw from ``noise_seed`` shared by every sample;
* error: prediction and target both de-normalised to raw units (rad / gripper [0, 1]), pad steps
  dropped; ``l1`` = mean |diff|, ``l2`` = mean diff^2 (no sqrt), plus per-component l1 / l2 (``normalized: true``: both
  stay in the normalized action space instead, no hold baseline);
* sums are all-reduced across ranks before dividing;
* ``per_task``: ``by_task/<group>/l1@<k>``, ``by_task/<group>/rel_hold@<k>`` (over that group's hold l1, so groups
  with different units share one scale; < 1 beats doing nothing) and per-component l1 for ``denoise_steps[0]``;
* ``instruction_swap`` (optional): the first ``denoise_steps`` entry runs again with every sample's prompt replaced by
  the prompt of the next sample of its task group in the batch that has a different prompt (samples without one are
  left out). ``@<k>_swap`` is the error under the wrong instruction, ``@<k>_swapref`` under the right one on the same
  samples, ``eval_action_swap_ratio@<k>`` their l1 ratio: ~1 means the policy ignores its instruction.

``eval_action_errors(model, samples, denoise_steps=, noise_seed=, normalizer=)`` returns ``(diff, valid, attn)``:
``diff`` / ``valid`` of shape ``[B, T, D]`` in raw units (``normalizer`` is one ``Normalizer`` / ``None`` per sample),
``attn`` ``{"<query>/<key>": [B, depth]}`` (attention mass of the query rows on a key block, per layer), averaged over
the first ``denoise_steps`` entry's samples into ``attn_<query>/L<layer>/<key>`` for the first, middle and last layer
(``representative_layers``) and ``attn_<query>/<key>`` (mean over all layers).

Dataset contract (val split):

* ``task_of(i)`` -> group name, or ``task_groups()`` -> ``{group: sorted indices}`` (preferred on
  large sets; pretraining groups by ``<source>/<embodiment>``);
* ``normalizer_for(sample)`` (per-sample stats, e.g. per embodiment) or a single ``normalizer``;
* the hold baseline uses ``sample["hold_raw"]`` (the do-nothing action, for relative actions) or ``sample["state_raw"]``
  if present, else the unnormalized ``proprio``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import defaultdict
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


@torch.no_grad()
def eval_action_errors(model, samples: list[dict], *, denoise_steps: int, noise_seed: int, normalizer):
    """Deploy-path error in raw units -> ``(diff [B, Ha, A], valid [B, Ha, A], attn)`` on CPU.

    ``normalizer``: one shared ``Normalizer``, or a per-sample list (``None`` = already raw).
    ``attn``: ``{"<query>/<key>": [B, depth]}``, attention mass per layer (mean over heads and rows): query
    ``action`` (A_tgt, mean over denoising steps) on goal / vision / state, and ``pred_state`` / ``pred_vis``
    (S_tgt / V_tgt rows, ``PerActionCore.prediction_attention`` with the true actions) on action / vision / state;
    goal = Cognition-Sys1 cached goal tokens. Every model call goes through ``forward`` (FSDP).
    """
    from apexio_peraction.train.batch import build_model_batch

    batch = build_model_batch(samples, model.device)
    cuda = model.device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        pred_attn = model.prediction_attention(batch)
    gt = batch["action"].float().cpu().numpy()
    batch["action"] = torch.zeros_like(batch["action"])  # deploy sees no target actions
    lay = model.cfg.layout
    g = torch.Generator().manual_seed(int(noise_seed))
    noise = torch.randn(1, lay.action_horizon, lay.action_dim, generator=g).expand(gt.shape[0], -1, -1)
    probe = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        pred = model.sample(batch, num_steps=int(denoise_steps), noise=noise, probe=probe)
    pred = pred.float().cpu().numpy()
    norms = list(normalizer) if isinstance(normalizer, (list, tuple)) else [normalizer] * len(pred)
    diff = np.stack([
        (n.unnormalize(p) - n.unnormalize(g)) if n is not None else (p - g)
        for p, g, n in zip(pred, gt, norms)
    ])  # fmt: skip
    diff = torch.from_numpy(np.asarray(diff, dtype=np.float32))
    depth = len(model.layers)
    rows = torch.stack([p.mean(1) for p in probe])  # A_tgt rows -> [steps * depth, B, keys]
    attn = rows.view(-1, depth, *rows.shape[1:]).mean(0).transpose(0, 1).cpu()
    prefix = model.layout("prefix")
    blocks = {"goal": "cognition_sys1", "vision": "v_ctx", "state": "s_ctx"}
    attn = {f"action/{k}": attn[..., prefix.block(b).start : prefix.block(b).end].sum(-1)
            for k, b in blocks.items() if prefix.has(b)}  # fmt: skip
    attn.update({k: v.float().cpu() for k, v in pred_attn.items()})
    # Sources that only condition the world (no action loss) are not policy targets.
    valid = batch["action_mask"].bool() & batch["supervise_action"].view(-1, 1, 1)
    return diff, valid.cpu(), attn


def task_stratified_indices(dataset, per_task: int) -> list[int]:
    """Up to ``per_task`` evenly spaced samples of every task."""
    if hasattr(dataset, "task_groups"):
        by_task = dict(dataset.task_groups())
    else:
        by_task = defaultdict(list)
        for i in range(len(dataset)):
            by_task[dataset.task_of(i)].append(i)
    selected: list[int] = []
    for task in sorted(by_task):
        rows = np.asarray(by_task[task], dtype=np.int64)
        if 0 < per_task < len(rows):
            rows = rows[(np.arange(per_task) * len(rows)) // per_task]
        selected.extend(int(r) for r in rows)
    return selected


def representative_layers(depth: int) -> list[int]:
    """First, middle and last layer: input-side, mid-trunk and output-side attention."""
    return sorted({0, depth // 2, depth - 1})


def swap_partners(prompts: list[str], tasks: list[str], real) -> list[int]:
    """Per sample, the next real sample (cyclically) of the same task with a different prompt, else -1."""
    n = len(prompts)
    return [
        next((j for j in ((i + d) % n for d in range(1, n))
              if real[j] and tasks[j] == tasks[i] and prompts[j] != prompts[i]), -1) if real[i] else -1
        for i in range(n)
    ]  # fmt: skip


class _Batch(NamedTuple):
    samples: list
    tasks: list
    real: torch.Tensor  # False: padding
    normalizer: list  # per sample


def _add_attention(sums: dict, attn: dict, real: torch.Tensor) -> None:
    """``attn_<query>/<key>`` (all layers) and ``attn_<query>/L<layer>/<key>`` of the real samples into ``sums``."""
    for name, mass in attn.items():
        query, key = name.split("/")
        mass = mass.float() * real.view(-1, 1)
        sums[f"attn_{query}/{key}"] += float(mass.mean(1).sum())
        for layer in representative_layers(mass.shape[1]):
            sums[f"attn_{query}/L{layer:02d}/{key}"] += float(mass[:, layer].sum())


def _all_reduced(sums: dict, names: list[str], task_sums: np.ndarray, world: int) -> tuple[dict, np.ndarray]:
    """``sums[names]`` and the per-task sums, summed over the ranks: ``({name: total}, per-task array)``."""
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    totals = torch.tensor([sums[n] for n in names], dtype=torch.float64, device=device)
    task_tensor = torch.tensor(task_sums, dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(totals)
        dist.all_reduce(task_tensor)
    return dict(zip(names, totals.tolist())), task_tensor.cpu().numpy()


def _cfg(node, key, default):
    if node is None:
        return default
    value = node.get(key, default) if hasattr(node, "get") else getattr(node, key, default)
    return default if value is None else value


class ActionEvaluator:
    def __init__(self, eval_cfg, dataloader_cfg, embodiment, *, run_dir: str, dataset=None) -> None:
        from apexio_peraction.data.embodiment import load_embodiment

        embodiment = load_embodiment(embodiment)
        self.samples_per_task = int(_cfg(eval_cfg, "samples_per_task", 88))
        self.batch_size = int(_cfg(eval_cfg, "batch_size", 8))
        steps = _cfg(eval_cfg, "denoise_steps", [10])
        if isinstance(steps, (int, float, str)):
            steps = [steps]
        self.denoise_steps = [int(s) for s in steps]
        self.noise_seed = int(_cfg(eval_cfg, "noise_seed", 0))
        comps = _cfg(eval_cfg, "components", None)
        if not comps:
            comps = _cfg(dataloader_cfg, "eval_components", None) or embodiment.eval_components()
        self.components = {str(k): (int(v[0]), int(v[1])) for k, v in dict(comps).items()}
        self.per_task = bool(_cfg(eval_cfg, "per_task", True))
        self.hold_baseline = bool(_cfg(eval_cfg, "hold_baseline", True))
        self.instruction_swap = bool(_cfg(eval_cfg, "instruction_swap", False))
        # Errors in the model's normalized action space (no de-normalisation); the hold baseline needs raw units.
        self.normalized = bool(_cfg(eval_cfg, "normalized", False))
        if self.normalized:
            self.hold_baseline = False
        # Optional 5-sigma-clipped reference variant ("@k_clipped") for comparing against clipped-norm baselines.
        self.clip_ref = _load_clip_ref(_cfg(eval_cfg, "clip_ref_stats", None))
        self.run_dir = run_dir
        if dataset is None:
            from apexio_peraction.data.lerobot import LeRobotDataset

            dataset = LeRobotDataset.from_config(dataloader_cfg, embodiment, split="val")
        self.dataset = dataset
        self.indices = task_stratified_indices(self.dataset, self.samples_per_task)
        self.tasks = sorted({self.dataset.task_of(i) for i in self.indices})
        self._baseline_done = False
        self._hold_by_task: dict[str, float] = {}
        logger.info("[eval-action] %d samples from %d tasks (<= %d per task)", len(self.indices), len(self.tasks),
                    self.samples_per_task)  # fmt: skip

    def _normalizers(self, samples: list[dict]) -> list:
        if self.normalized:
            return [None] * len(samples)
        if hasattr(self.dataset, "normalizer_for"):
            return [self.dataset.normalizer_for(s) for s in samples]
        return [getattr(self.dataset, "normalizer", None)] * len(samples)

    def _hold(self, samples: list[dict], normalizers: list) -> torch.Tensor:
        """Current state in raw units ``[B, 1, D]``; ``hold_raw`` when actions are not states (relative actions)."""
        rows = []
        for s, norm in zip(samples, normalizers):
            if "hold_raw" in s:
                rows.append(np.asarray(s["hold_raw"], dtype=np.float32).reshape(-1))
            elif "state_raw" in s:
                rows.append(np.asarray(s["state_raw"], dtype=np.float32).reshape(-1))
            else:
                state = s["proprio"].float().numpy().reshape(-1)
                rows.append(np.asarray(norm.unnormalize(state) if norm is not None else state, dtype=np.float32))
        return torch.from_numpy(np.stack(rows)).unsqueeze(1)

    def _clip_roundtrip(self, x: torch.Tensor, key: str) -> torch.Tensor:
        mean, std = self.clip_ref[key]
        return torch.clamp((x - mean) / std, -5.0, 5.0) * std + mean

    def _names(self, suffix: str) -> list[str]:
        names = [f"samples{suffix}", f"count{suffix}", f"abs{suffix}", f"sq{suffix}"]
        for comp in self.components:
            names += [f"count/{comp}{suffix}", f"abs/{comp}{suffix}", f"sq/{comp}{suffix}"]
        return names

    def _accumulate(self, sums, task_sums, suffix, diff, valid, tasks, real):
        valid = valid & real.view(-1, 1, 1)
        diff = diff.float()
        sums[f"samples{suffix}"] += float(real.sum())
        sums[f"count{suffix}"] += float(valid.sum())
        sums[f"abs{suffix}"] += float(diff.abs()[valid].sum())
        sums[f"sq{suffix}"] += float(diff.pow(2)[valid].sum())
        for comp, (lo, hi) in self.components.items():
            part = valid[..., lo:hi]
            sums[f"count/{comp}{suffix}"] += float(part.sum())
            sums[f"abs/{comp}{suffix}"] += float(diff[..., lo:hi].abs()[part].sum())
            sums[f"sq/{comp}{suffix}"] += float(diff[..., lo:hi].pow(2)[part].sum())
        for b, task in enumerate(tasks):
            if real[b]:
                row = task_sums[suffix][self.tasks.index(task)]
                row[0] += float(diff[b].abs()[valid[b]].sum())
                row[1] += float(valid[b].sum())
                row[-1] += float(diff[b].pow(2)[valid[b]].sum())
                for j, (lo, hi) in enumerate(self.components.values()):
                    part = valid[b, :, lo:hi]
                    row[2 + 3 * j] += float(diff[b, :, lo:hi].abs()[part].sum())
                    row[3 + 3 * j] += float(part.sum())
                    row[4 + 3 * j] += float(diff[b, :, lo:hi].pow(2)[part].sum())

    @torch.no_grad()
    def run(self, architecture, *, step: int) -> dict:
        from apexio_peraction.train.hsdp import unsharded_for_eval

        t0 = time.time()
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        per_rank = math.ceil(len(self.indices) / world)
        mine = self.indices[rank::world]
        mine = mine + [-1] * (per_rank - len(mine))  # equal call counts on every rank (FSDP collectives)
        unwrapped = architecture
        suffixes = [f"@{k}" for k in self.denoise_steps]
        do_baseline = self.hold_baseline and not self._baseline_done
        suffixes_all, swap = self._suffixes(suffixes, do_baseline)
        sums: dict[str, float] = defaultdict(float)
        task_sums = {s: np.zeros((len(self.tasks), 3 + 3 * len(self.components)), dtype=np.float64)
                     for s in suffixes_all}  # fmt: skip

        was_training = unwrapped.training
        unwrapped.eval()
        try:
            with unsharded_for_eval(architecture):
                for start in range(0, per_rank, self.batch_size):
                    batch = self._batch(mine[start : start + self.batch_size])
                    self._eval_batch(architecture, batch, suffixes, swap, do_baseline, (sums, task_sums))
        finally:
            unwrapped.train(was_training)

        attn_names = sorted(n for n in sums if n.startswith("attn_"))
        names = [n for s in suffixes_all for n in self._names(s)] + attn_names
        total, task_tensor = _all_reduced(sums, names, np.stack([task_sums[s] for s in suffixes_all]), world)
        metrics, per_task = self._metrics(total, task_tensor, attn_names, suffixes, suffixes_all, swap, do_baseline)
        self._baseline_done = True
        metrics["eval_seconds"] = time.time() - t0
        if rank == 0:
            record = {"step": step, "type": "eval", **metrics}
            if per_task:
                record["per_task_l1"] = per_task
            append_metrics(self.run_dir, record)
        return metrics

    def _metrics(self, total, task_tensor, attn_names, suffixes, suffixes_all, swap, do_baseline) -> tuple:
        """The all-reduced sums -> ``(metrics, per_task l1)``."""
        metrics: dict[str, float] = {n: total[n] / total[f"samples{suffixes[0]}"] for n in attn_names}
        per_task: dict[str, dict[str, float]] = {}
        for si, suffix in enumerate(suffixes_all):
            self._suffix_metrics(metrics, total, suffix)
            if self.per_task:
                per_task[suffix] = {
                    task: float(task_tensor[si, t, 0] / task_tensor[si, t, 1])
                    for t, task in enumerate(self.tasks)
                    if task_tensor[si, t, 1] > 0
                }
        if self.per_task:
            self._by_task_metrics(
                metrics, per_task, task_tensor[suffixes_all.index(suffixes[0])], suffixes, do_baseline
            )
        if swap and f"eval_action_l1{swap[1]}" in metrics and metrics[f"eval_action_l1{swap[1]}"] > 0:
            metrics[f"eval_action_swap_ratio{suffixes[0]}"] = (
                metrics.get(f"eval_action_l1{swap[0]}", 0.0) / metrics[f"eval_action_l1{swap[1]}"]
            )
        return metrics, per_task

    def _suffixes(self, suffixes: list[str], do_baseline: bool) -> tuple[list[str], list[str]]:
        """Every metric suffix of this run (``@k``, ``@hold``, their ``_clipped``, the swap pair), and the swap pair."""
        suffixes_all = suffixes + ["@hold"] if do_baseline else list(suffixes)
        if self.clip_ref is not None:
            suffixes_all += [s + "_clipped" for s in suffixes_all]
        swap = [f"{suffixes[0]}_swap", f"{suffixes[0]}_swapref"] if self.instruction_swap else []
        return suffixes_all + swap, swap

    def _batch(self, chunk: list[int]) -> _Batch:
        """Dataset indices, -1 = padding (``indices[0]``, masked out by ``real``)."""
        samples = [self.dataset[i if i >= 0 else self.indices[0]] for i in chunk]
        tasks = [self.dataset.task_of(i if i >= 0 else self.indices[0]) for i in chunk]
        return _Batch(samples, tasks, torch.tensor([i >= 0 for i in chunk]), self._normalizers(samples))

    def _eval_batch(self, architecture, b: _Batch, suffixes, swap, do_baseline, acc) -> None:
        """Every error of one batch into ``acc`` = ``(sums, task_sums)``; the model calls are the same on every rank."""
        sums, task_sums = acc
        gt = torch.from_numpy(
            np.stack(
                [
                    np.asarray(
                        n.unnormalize(s["action"].float().numpy()) if n is not None else s["action"].float().numpy(),
                        dtype=np.float32,
                    )
                    for s, n in zip(b.samples, b.normalizer)
                ]
            )
        )
        gt_clipped = self._clip_roundtrip(gt, "action") if self.clip_ref is not None else None
        for k, suffix in zip(self.denoise_steps, suffixes):
            diff, valid, *attn = eval_action_errors(
                architecture, b.samples, denoise_steps=k, noise_seed=self.noise_seed, normalizer=b.normalizer
            )
            if attn and suffix == suffixes[0]:
                _add_attention(sums, attn[0], b.real)
            self._accumulate(sums, task_sums, suffix, diff, valid, b.tasks, b.real)
            if gt_clipped is not None:  # pred - gt_clipped = diff + gt - gt_clipped
                self._accumulate(sums, task_sums, suffix + "_clipped", diff + gt - gt_clipped, valid, b.tasks, b.real)
            if swap and suffix == suffixes[0]:
                self._eval_swap(architecture, b, k, swap, diff, valid, acc)
        if do_baseline:
            hold = self._hold(b.samples, b.normalizer)
            valid = torch.stack([s["action_mask"] for s in b.samples]).bool()
            valid &= torch.tensor([bool(s.get("supervise_action", True)) for s in b.samples]).view(-1, 1, 1)
            self._accumulate(sums, task_sums, "@hold", hold - gt, valid, b.tasks, b.real)
            if gt_clipped is not None:
                hold_clipped = self._clip_roundtrip(hold, "state")
                self._accumulate(sums, task_sums, "@hold_clipped", hold_clipped - gt_clipped, valid, b.tasks, b.real)

    def _eval_swap(self, architecture, b: _Batch, k: int, swap: list[str], diff, valid, acc) -> None:
        """The same samples under another sample's instruction (``swap[0]``) and their own (``swap[1]``)."""
        sums, task_sums = acc
        partner = swap_partners([s.get("instruction", "") for s in b.samples], b.tasks, b.real)
        paired = b.real & torch.tensor([p >= 0 for p in partner])
        wrong = [dict(s, instruction=b.samples[p]["instruction"]) if p >= 0 else s for s, p in zip(b.samples, partner)]
        wdiff, wvalid, *_ = eval_action_errors(  # every rank calls (FSDP collectives)
            architecture, wrong, denoise_steps=k, noise_seed=self.noise_seed, normalizer=b.normalizer
        )
        self._accumulate(sums, task_sums, swap[0], wdiff, wvalid, b.tasks, paired)
        self._accumulate(sums, task_sums, swap[1], diff, valid, b.tasks, paired)

    def _suffix_metrics(self, metrics: dict, total: dict, suffix: str) -> None:
        metrics[f"eval_action_num_samples{suffix}"] = total[f"samples{suffix}"]
        if total[f"count{suffix}"] > 0:
            metrics[f"eval_action_l1{suffix}"] = total[f"abs{suffix}"] / total[f"count{suffix}"]
            metrics[f"eval_action_l2{suffix}"] = total[f"sq{suffix}"] / total[f"count{suffix}"]
        for comp in self.components:
            if total[f"count/{comp}{suffix}"] > 0:
                metrics[f"eval_action_l1_{comp}{suffix}"] = (
                    total[f"abs/{comp}{suffix}"] / total[f"count/{comp}{suffix}"]
                )
                metrics[f"eval_action_l2_{comp}{suffix}"] = total[f"sq/{comp}{suffix}"] / total[f"count/{comp}{suffix}"]

    def _by_task_metrics(self, metrics, per_task, first_sums, suffixes, do_baseline) -> None:
        """``by_task/<group>/l1@k``, ``rel_hold@k`` (l1 over the group's hold l1: comparable across sources whose
        units differ) and, for ``denoise_steps[0]`` only, ``l2`` and per-component l1 (``<comp>``) / l2
        (``<comp>_l2``)."""
        if do_baseline:
            self._hold_by_task = dict(per_task.get("@hold", {}))
        for suffix in suffixes + (["@hold"] if do_baseline else []):
            for task, l1 in per_task.get(suffix, {}).items():
                metrics[f"by_task/{task}/l1{suffix}"] = l1
                hold = self._hold_by_task.get(task)
                if suffix != "@hold" and hold:
                    metrics[f"by_task/{task}/rel_hold{suffix}"] = l1 / hold
        for t, task in enumerate(self.tasks):
            if first_sums[t, 1] > 0:
                metrics[f"by_task/{task}/l2{suffixes[0]}"] = float(first_sums[t, -1] / first_sums[t, 1])
            for j, comp in enumerate(self.components):
                total, count, sq = first_sums[t, 2 + 3 * j : 5 + 3 * j]
                if count > 0:
                    metrics[f"by_task/{task}/{comp}{suffixes[0]}"] = float(total / count)
                    metrics[f"by_task/{task}/{comp}_l2{suffixes[0]}"] = float(sq / count)


def _load_clip_ref(path) -> dict | None:
    """Chunk-wise gaussian stats -> ``{"action": (mean[15, D], std), "state": (mean[D], std)}`` for optional
    5-sigma-clipped action-eval comparison."""
    if not path:
        return None
    stats = json.load(open(path, encoding="utf-8"))
    act_m, act_s = (torch.tensor(stats["action"][k], dtype=torch.float32)[5:20] for k in ("mean", "std"))
    st_m, st_s = (torch.tensor(stats["state"][k], dtype=torch.float32)[5] for k in ("mean", "std"))
    return {"action": (act_m, act_s), "state": (st_m, st_s)}


def append_metrics(run_dir: str | None, record: dict) -> None:
    if not run_dir:
        return
    with open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
