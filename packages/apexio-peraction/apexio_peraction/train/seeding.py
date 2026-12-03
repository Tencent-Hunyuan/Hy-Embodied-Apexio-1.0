"""Seeding of a training run with ``project.seed``.

A seeded run draws everything reproducibly: the processes' global RNGs (``seed_process``), the DataLoader's shuffle
(``build_dataloader_generator``, ``wire_sampler_seed``), its workers' Python and NumPy RNGs
(``dataloader_worker_init_fn``) and each training step's RNG (``per_step_seed``). cudnn and cuBLAS stay free to pick
nondeterministic kernels unless the launcher asks for ``seed_everything``: FSDP and the fused attention kernels need
them. A run without a seed is not touched, and stays stochastic.

Every rank draws from its own window of seeds: ``seed + RANK_OFFSET * rank``, plus the step for ``per_step_seed``.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Wider than any run's step count, so a rank's per-step seeds never reach the next rank's window.
RANK_OFFSET: int = 1_000_000
_NUMPY_SEED_LIMIT = 2**32 - 1  # numpy.random.seed takes seeds below 2**32


def _rank_seed(seed: int, rank: int) -> int:
    return int(seed) + RANK_OFFSET * int(rank)


def seed_process(seed: int, *, rank: int = 0) -> None:
    """Python, NumPy and torch (CPU and every GPU) RNGs of this process from the rank's seed. cudnn and cuBLAS are left
    as they are, so autotuning, FSDP and the fused attention kernels keep working."""
    value = _rank_seed(seed, rank)
    random.seed(value)
    np.random.seed(value % _NUMPY_SEED_LIMIT)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def seed_everything(seed: int, *, rank: int = 0) -> None:
    """``seed_process``, plus deterministic cudnn (no benchmark) and a fixed cuBLAS workspace; called before the model
    is built, so its initial weights are reproducible too. ``torch.use_deterministic_algorithms`` stays off: some FSDP
    and attention paths have no deterministic kernel and would raise. What then remains is bf16 reduction noise."""
    seed_process(seed, rank=rank)
    if torch.cuda.is_available():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS matmuls (CUDA >= 10.2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dataloader_worker_init_fn(_worker_id: int) -> None:
    """``DataLoader(worker_init_fn=...)``: a worker's Python and NumPy RNGs from the seed torch gave the worker (it
    changes every epoch), so the dataset's transforms are reproducible and still differ from epoch to epoch."""
    worker = torch.utils.data.get_worker_info()
    if worker is None:
        return
    value = worker.seed % _NUMPY_SEED_LIMIT
    random.seed(value)
    np.random.seed(value)


def build_dataloader_generator(seed: int, *, rank: int = 0) -> torch.Generator:
    """The shuffle generator of one rank's DataLoader.

    Through ``accelerator.prepare`` it becomes the loader's synchronized generator: at every epoch rank 0's state is
    copied to all ranks, which then share rank 0's permutation (``BatchSamplerShard`` gives each a slice of it), so
    there the rank offset does not change the order. It does for a loader that is not prepared.
    """
    generator = torch.Generator()
    generator.manual_seed(_rank_seed(seed, rank))
    return generator


def per_step_seed(seed: int, *, rank: int = 0, step: int = 0) -> int:
    """The seed of one training step on one rank, for the ``torch.manual_seed`` before the forward pass (where the
    timesteps and the noise are drawn). The parts add up, so step ``j`` of run seed ``S + k`` repeats step ``j + k`` of
    run seed ``S``: the seeds of an ablation are best far apart (0 / 1000 / 2000), not 42 / 43 / 44."""
    return _rank_seed(seed, rank) + int(step)


def _samplers(dataloader) -> list:
    """Every sampler a DataLoader holds, outermost first. ``accelerator.prepare`` rebuilds a loader around
    ``batch_sampler=BatchSamplerShard(...)``: its ``.sampler`` is then torch's unused default, and the sampler that
    iterates sits at ``.batch_sampler.batch_sampler.sampler``."""
    found = []
    if getattr(dataloader, "sampler", None) is not None:
        found.append(dataloader.sampler)
    level = getattr(dataloader, "batch_sampler", None)
    for _ in range(4):  # accelerate nests one level
        if level is None:
            break
        inner = getattr(level, "sampler", None)
        if inner is not None and inner not in found:
            found.append(inner)
        level = getattr(level, "batch_sampler", None)
    return found


def wire_sampler_seed(dataloader, run_seed: int, *, rank: int = 0) -> None:
    """Make a prepared DataLoader's shuffle follow ``run_seed``. Call it before the loader's first iteration: each
    ``__iter__`` copies rank 0's generator state in, ``initial_seed()`` included.

    A sampler with a ``.seed`` (``DistributedSampler``, accelerate's ``SeedableRandomSampler``) gets ``run_seed``; the
    one ``prepare`` adds keeps its default 0 otherwise, and every run would shuffle alike. A ``RandomSampler`` driven by
    ``build_dataloader_generator`` (``Trainer.build_dataloader``) follows it already. When neither holds, a warning.
    """
    found = _samplers(dataloader)
    for sampler in found:
        if hasattr(sampler, "seed"):
            before = sampler.seed
            sampler.seed = int(run_seed)
            logger.info("%s.seed set from project.seed: %s -> %d", type(sampler).__name__, before, run_seed)
            return
    expected = build_dataloader_generator(run_seed, rank=rank).initial_seed()  # as torch reads a negative seed too
    for sampler in found:
        generator = getattr(sampler, "generator", None)
        if generator is not None and generator.initial_seed() == expected:
            logger.info("the shuffle follows project.seed through %s.generator (initial_seed=%d); accelerate "
                        "resyncs it from rank 0 every epoch", type(sampler).__name__, expected)  # fmt: skip
            return
    kinds = "[" + ", ".join(type(s).__name__ for s in found) + "]" if found else "None"
    logger.warning("project.seed=%d is set, but no sampler of the prepared dataloader has a .seed or a generator "
                   "seeded from it (found %s): the shuffle order is the library default and ignores project.seed.",
                   run_seed, kinds)  # fmt: skip
