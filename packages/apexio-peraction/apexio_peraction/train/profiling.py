"""Training runtime instrumentation: torch.profiler window, input timing breakdown, and rank-synced GC."""

from __future__ import annotations

import gc
import json
import logging
import os
import time
from collections import Counter

import torch

logger = logging.getLogger(__name__)

__all__ = ["InputTiming", "StepProfiler", "SyncedGc", "clear_dtensor_caches"]


def clear_dtensor_caches() -> int:
    """Drop the DTensor sharding-propagation and FakeTensorMode dispatch caches; returns dropped fake-cache size."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.distributed.tensor import debug as dtensor_debug

    n = len(FakeTensorMode.cache)
    dtensor_debug._clear_fast_path_sharding_prop_cache()
    dtensor_debug._clear_python_sharding_prop_cache()
    FakeTensorMode.cache.clear()
    return n


class SyncedGc:
    """Disable automatic GC; young-generation collect every ``interval`` steps, full collect every ``full_interval``."""

    def __init__(self, interval: int, full_interval: int | None, *, clear_dtensor: bool, is_main: bool) -> None:
        self.interval = int(interval)
        self.full_interval = int(full_interval or 0)
        self.clear_dtensor = clear_dtensor
        self.is_main = is_main
        gc.collect()
        gc.freeze()
        gc.disable()
        os.register_at_fork(after_in_child=gc.enable)
        if is_main:
            logger.info(
                "[gc] automatic GC off (%d startup objects frozen); gen-1 collect every %d steps, "
                "full collect%s every %s steps",
                gc.get_freeze_count(),
                self.interval,
                " + DTensor cache clear" if clear_dtensor else "",
                self.full_interval or "never",
            )

    def step(self, global_step: int) -> None:
        full = bool(self.full_interval) and global_step % self.full_interval == 0
        if not full and global_step % self.interval:
            return
        t0 = time.perf_counter()
        dropped = 0
        if full and self.clear_dtensor:
            try:
                dropped = clear_dtensor_caches()
            except (AttributeError, ImportError) as e:
                logger.warning("[gc] cannot clear DTensor caches (%s); disabling the clear", e)
                self.clear_dtensor = False
        gc.collect(2 if full else 1)
        if full and self.is_main:
            with open("/proc/self/statm", encoding="utf-8") as f:
                rss = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
            logger.info(
                "[gc] step %d: full collect %.2fs, dropped %d fake-tensor cache entries, rss %.1f GB",
                global_step,
                time.perf_counter() - t0,
                dropped,
                rss,
            )


class StepProfiler:
    """Optional torch.profiler window over a few training steps (``training.profile``)."""

    def __init__(self, cfg, run_dir: str, rank: int) -> None:
        self.start = int(cfg.get("start_step", 40))
        self.stop = self.start + int(cfg.get("num_steps", 5))
        self.enabled = rank in {int(r) for r in (cfg.get("ranks") or [0])}
        self.dir = os.path.join(run_dir, "profile")
        self.rank = rank
        self._prof = None

    def step(self, done: int) -> None:
        if not self.enabled:
            return
        if done == self.start and self._prof is None:
            from torch.profiler import ProfilerActivity, profile

            torch.cuda.synchronize()
            self._prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False)
            self._prof.__enter__()
            return
        if self._prof is None or done != self.stop:
            return
        torch.cuda.synchronize()
        self._prof.__exit__(None, None, None)
        os.makedirs(self.dir, exist_ok=True)
        self._prof.export_chrome_trace(os.path.join(self.dir, f"trace_rank{self.rank}.json.gz"))
        table = self._prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=80, max_name_column_width=90)
        with open(os.path.join(self.dir, f"ops_rank{self.rank}.txt"), "w", encoding="utf-8") as f:
            f.write(f"steps [{self.start}, {self.stop})\n{table}\n")
        logger.info("[profile] rank %d wrote %s", self.rank, self.dir)
        self._prof = None
        self.enabled = False


class InputTiming:
    """Bounded, opt-in input/collective/compute timing breakdown (``training.input_timing_steps``)."""

    def __init__(self, steps: int, run_dir: str, rank: int):
        self.steps = int(steps)
        self.run_dir = run_dir
        self.rank = rank
        self.enabled = self.steps > 0
        self.rows: list[dict] = []
        self.data_sec = 0.0
        self.norm_sec = 0.0
        self.sources: Counter = Counter()
        self.compute_start = time.perf_counter()

    @staticmethod
    def synchronize():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def batches(self, batches):
        iterator = iter(batches)
        while True:
            if self.enabled:
                self.synchronize()
                start = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            if self.enabled:
                self.data_sec += time.perf_counter() - start
                if isinstance(batch, list):
                    self.sources.update(
                        s["_dataset_name"] for s in batch if isinstance(s, dict) and "_dataset_name" in s
                    )
            yield batch

    def norm(self, window, function):
        if not self.enabled:
            return function(window)
        start = time.perf_counter()
        value = function(window)
        self.synchronize()
        self.norm_sec += time.perf_counter() - start
        self.compute_start = time.perf_counter()
        return value

    def finish(self, step: int):
        if not self.enabled:
            return
        self.synchronize()
        now = time.perf_counter()
        self.rows.append(
            {
                "step": step,
                "data_sec": self.data_sec,
                "norm_sec": self.norm_sec,
                "compute_sec": now - self.compute_start,
                "sources": dict(self.sources),
            }
        )
        self.data_sec = self.norm_sec = 0.0
        self.sources.clear()
        self.compute_start = now
        if len(self.rows) >= self.steps:
            directory = os.path.join(self.run_dir, "input_timing")
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"rank{self.rank}.json")
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"rank": self.rank, "rows": self.rows}, f)
            os.replace(path + ".tmp", path)
            self.enabled = False
