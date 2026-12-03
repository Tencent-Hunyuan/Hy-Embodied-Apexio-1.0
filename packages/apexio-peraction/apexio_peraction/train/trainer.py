"""The PerAction trainer: ``Trainer(cfg, accelerator, dataset).train()``.

The constructor seeds, builds the model (from the live config, or from a finetune / resume run directory) and
warm-starts it. ``train`` reads its plan from ``cfg.training``, builds the optimizer, the DataLoader and the LR
schedule, sets up the run directory, hands everything to Accelerate (under HSDP the model is FSDP2-sharded first),
resumes when asked, runs the gradient-accumulation loop (loss, backward, clip, step; metrics, evals, checkpoints) and
finishes the run (final weights, retention, swanlab). Every draw from an RNG happens in a fixed order, so a seeded run
repeats.

The helpers without training state are ``optim`` (parameter groups, the LR schedule), ``metrics``, ``run_dir`` and
``seeding``.
"""

import contextlib
import itertools
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

import torch
from omegaconf import DictConfig
from torch.profiler import record_function

from apexio_peraction.artifacts import STATE_PREFIX
from apexio_peraction.config import get_cfg
from apexio_peraction.train.batch import build_model_batch, count_valid_losses
from apexio_peraction.train.metrics import (
    init_swanlab,
    log_parameter_counts,
    reduce_step_metrics,
    write_debug_loss_row,
)
from apexio_peraction.train.optim import (
    accumulation_windows,
    base_lr,
    build_cosine_scheduler,
    opt_steps_at,
    split_no_decay_groups,
)
from apexio_peraction.train.run_dir import (
    STATE_MARKER,
    compute_resume_position,
    create_run_dir,
    finalize_keep_weights_only,
    find_latest_accel_state,
    load_full_state,
    manage_checkpoints,
    save_cognition_sys1_processor,
    save_config,
    save_full_state,
    save_normalization_stats,
    save_weights,
    verify_resume_normalization_stats,
    write_deploy_info_from_dataset,
)
from apexio_peraction.train.seeding import per_step_seed, seed_process, wire_sampler_seed

logger = logging.getLogger(__name__)

DEBUG_STEPS, DEBUG_SAVE_STEPS = 20, 10  # training.debug: a short run, weights written halfway, constant LR
# training.* keys an HSDP resume must not change: its schedule is restored, not rebuilt
_HSDP_RESUME_FIXED = (
    "lr_scheduler",
    "learning_rate",
    "warmup_ratio",
    "lr_min_ratio",
    "max_steps",
    "num_epochs",
    "debug",
)
_SHARED_FS = (
    "every rank writes into the run dir and reads it on a resume, so multi-node training needs one file system all "
    "nodes mount at the same path, and the same working directory on every node for relative paths"
)


def _ranks_unlike_rank0(value) -> list[int]:
    """The ranks whose ``value`` is not rank 0's; the same list on every rank (a collective: every rank calls it)."""
    import torch.distributed as dist

    seen = [None] * dist.get_world_size()
    dist.all_gather_object(seen, value)
    return [rank for rank, v in enumerate(seen) if v != seen[0]]


@dataclass
class _TrainingPlan:
    """What one ``train()`` runs, from ``cfg.training`` and its arguments."""

    debug: bool
    num_epochs: int | None  # None: the run is counted in steps only
    max_steps: int | None  # in batches (global_step), not optimizer steps
    batch_size: int  # per GPU
    grad_accum: int
    start_step: int  # continue the step count, LR schedule and per-step seeds of another run (fresh optimizer)
    resume_path: str | None
    save_steps: int | None
    keep_last_k: int
    save_full_states: bool
    max_grad_norm: float | None


@dataclass
class _TrainingHooks:
    """The optional parts of a run: action evals, world visualizations, gradient diagnostics, profiling, input timing
    and synced GC."""

    log_every: int
    eval_steps: int | None
    eval_at: set
    evaluator: Any = None
    prediction_visualizer: object = None
    grad_diagnostics: object = None
    profiler: object = None
    input_timing: object = None
    synced_gc: object = None


@dataclass
class _RunState:
    """The state of the training loop."""

    plan: _TrainingPlan
    hooks: _TrainingHooks
    optimizer: object
    dataloader: object
    scheduler: object
    run_dir: str
    swanlab: object
    is_main: bool
    params: list = field(default_factory=list)
    global_step: int = 0
    opt_step: int = 0
    start_epoch: int = 0
    skip_first: int = 0
    first_step: int = 0  # global_step this launch started at
    save_pending: bool = False
    pbar: object = None
    step_clock: float = 0.0  # when the last step ended
    window_clock: float = 0.0  # when the last logged step ended
    window_steps: int = 0  # steps since then


class Trainer:
    """``cfg``: the composed Hydra config (model, training, data, embodiment, project); ``accelerator``: an
    Accelerate ``Accelerator``; ``dataset``: the training dataset, whose stats file and deploy info go into the run."""

    def __init__(self, cfg: DictConfig, accelerator=None, dataset=None):
        self.cfg, self.accelerator, self.dataset = cfg, accelerator, dataset
        t = cfg.training
        self._rank = int(os.environ.get("RANK", 0))
        seed = getattr(getattr(cfg, "project", None), "seed", None)
        self._run_seed = None if seed is None else int(seed)
        if self._run_seed is not None:
            # Before the model is built, so its initial weights follow the seed. The rank stride is the one of
            # per_step_seed and of the launcher's seed_everything (cudnn stays as the launcher set it).
            seed_process(self._run_seed, rank=self._rank)
            if self._rank == 0:
                logger.info("seeded run: project.seed=%d", self._run_seed)
        # training.distributed: hsdp_zero2 (the default: FSDP2, sharded in a node, replicated across nodes) | deepspeed
        self._hsdp = str(get_cfg(t, "distributed", "hsdp_zero2")) == "hsdp_zero2"
        self._hsdp_mesh = None
        if self._hsdp:  # each rank shards its own copy: the copies must start identical
            seed_process(0 if self._run_seed is None else self._run_seed, rank=0)
        self.architecture = self._build_model()
        if self._hsdp:  # back to one stream per rank, so timesteps and noise differ across ranks
            own = self._run_seed if self._run_seed is not None else int.from_bytes(os.urandom(4), "little")
            seed_process(own, rank=self._rank)
        # With initialize_model_on_cpu and a real Accelerator, DeepSpeed's prepare() moves the model itself.
        if not (bool(t.get("initialize_model_on_cpu", False)) and self.accelerator is not None):
            self.architecture.to(torch.device("cuda"))
        log_parameter_counts(self.architecture, is_main=self.accelerator is None or self.accelerator.is_main_process)

    def _build_model(self):
        """The PerActionCore to train. A finetune builds it from its run directory (that config with the live one over it,
        and its weights), a resume from its run directory's config (the weights arrive with the state, after
        ``prepare``; HSDP restores after sharding, so it builds from the live config), anything else from the live
        config; ``training.init_weights_path`` is then loaded into it (with ``training.start_step``, a run continues
        from another's weights)."""
        from apexio_peraction.model.core import PerActionCore

        cfg, t = self.cfg, self.cfg.training
        finetune = get_cfg(t, "finetune_checkpoint_path", None) or None
        resume = get_cfg(t, "resume_checkpoint_path", None) or None
        if finetune and resume:
            raise ValueError(
                "training.finetune_checkpoint_path and training.resume_checkpoint_path exclude each other: set one"
            )
        source = finetune or (None if self._hsdp else resume)
        if source is not None:
            from apexio_peraction.train.resume_loader import (
                build_architecture_from_checkpoint_dir,
                warn_live_model_cfg_ignored,
            )

            # A finetune starts a new run (its config is merged into cfg.model, so save_config writes the model built
            # here); a resume continues one, whose config.yaml stays as it is.
            model, checkpoint_cfg = build_architecture_from_checkpoint_dir(
                source, weights_required=finetune is not None, override_cfg=cfg if finetune is not None else None
            )
            if finetune is None:
                warn_live_model_cfg_ignored(checkpoint_cfg, cfg, source)
        else:
            from apexio_peraction.model.cognition_sys1 import use_pretrained_processor, use_run_processor

            if resume:  # an HSDP resume: the live config, with the run's copy of the processor
                use_run_processor(cfg.model, resume)
            else:
                use_pretrained_processor(cfg.model, get_cfg(t, "init_weights_path", None) or None)
            model = PerActionCore.from_config(cfg.model)
        init = get_cfg(t, "init_weights_path", None) or None
        if init:
            if source is not None or resume:
                raise ValueError(
                    "training.init_weights_path excludes finetune_checkpoint_path and resume_checkpoint_path"
                )
            fresh = tuple(get_cfg(t, "init_weights_new_prefixes", None) or ())
            if fresh:
                model.load_checkpoint(init, new_prefixes=fresh)
            else:
                model.load_checkpoint(init)
            logger.info("[init] weights from %s", init)
        return model

    # ------------------------------------------------------------------ train()

    def train(self, num_epochs: int = None, max_steps: int = None):
        """Train as ``cfg.training`` says: a fresh run, a warm start (weights loaded by the constructor) or a resume
        (the full state, loaded after ``prepare``). ``num_epochs`` / ``max_steps`` override the config's."""
        plan = self._plan(num_epochs, max_steps)
        if self._hsdp:
            self.setup_hsdp()
        optimizer = self.build_optimizer()
        dataloader = self.build_dataloader(plan.batch_size)
        total_opt_steps, start_opt_step = self._schedule_length(plan, len(dataloader))
        scheduler = self.build_lr_scheduler(optimizer, total_opt_steps, debug=plan.debug, start_opt_step=start_opt_step)
        run_dir, resume_state_dir = self.setup_run_dir(plan.debug, plan.resume_path)
        optimizer, dataloader, scheduler = self.prepare_accelerate(optimizer, dataloader, scheduler)
        if self._hsdp:
            self._hsdp_optimizer, self._hsdp_scheduler = optimizer, scheduler
            self._hsdp_last_saved_step = None
            self._hsdp_progress = None
        if self._run_seed is not None:
            wire_sampler_seed(dataloader, int(self._run_seed), rank=self._rank)
        is_main = self.accelerator is None or self.accelerator.is_main_process
        swanlab_run = None if (plan.debug or not is_main) else init_swanlab(self.cfg, run_dir)
        self._run_dir = run_dir
        run = _RunState(plan=plan, hooks=self._build_hooks(plan, run_dir, is_main), optimizer=optimizer, dataloader=dataloader,
                   scheduler=scheduler, run_dir=run_dir, swanlab=swanlab_run, is_main=is_main,
                   params=[p for group in optimizer.param_groups for p in group["params"]])  # fmt: skip
        if not self._start_position(run, resume_state_dir):
            return
        if run.hooks.evaluator is not None and run.global_step > 0 and run.global_step in run.hooks.eval_at:
            self._evaluate(run, run.global_step)  # an eval_at_steps entry at the starting step: the loaded weights
        self._loop(run)

    def _plan(self, num_epochs, max_steps) -> _TrainingPlan:
        t = self.cfg.training
        epochs = num_epochs or get_cfg(t, "num_epochs", None)
        steps = max_steps or getattr(t, "max_steps", None)
        debug = bool(getattr(t, "debug", False))
        if debug:
            steps = DEBUG_STEPS
            logger.info("debug run: %d steps, weights at step %d, constant LR", DEBUG_STEPS, DEBUG_SAVE_STEPS)
        if epochs is None and not steps:
            raise ValueError("training.num_epochs and training.max_steps are both unset: set num_epochs, or max_steps "
                             "for a run counted in steps only")  # fmt: skip
        resume = get_cfg(t, "resume_checkpoint_path", None) or None
        start_step = int(get_cfg(t, "start_step", 0) or 0)
        if start_step and resume:
            raise ValueError("training.start_step and training.resume_checkpoint_path exclude each other")
        grad_accum = int(t.gradient_accumulation_steps)
        if grad_accum < 1:
            raise ValueError("training.gradient_accumulation_steps must be at least 1")
        save_steps = getattr(t, "save_steps", None)
        return _TrainingPlan(
            debug=debug,
            num_epochs=None if epochs is None else int(epochs),
            max_steps=steps,
            batch_size=int(t.batch_size),
            grad_accum=grad_accum,
            start_step=start_step,
            resume_path=resume,
            save_steps=DEBUG_SAVE_STEPS if debug else (None if save_steps is None else int(save_steps)),
            keep_last_k=int(getattr(t, "keep_last_k_checkpoints", 3)),
            save_full_states=bool(getattr(t, "save_full_states_for_resume", False)),
            max_grad_norm=float(t.max_grad_norm) if getattr(t, "max_grad_norm", None) else None,
        )

    def _schedule_length(self, plan: _TrainingPlan, batches: int) -> tuple[int, int]:
        """``(optimizer steps the LR schedule spans, the optimizer step it starts at)``, both per process."""
        n_proc = self.accelerator.num_processes
        accum = plan.grad_accum
        per_process = math.ceil(batches / n_proc)  # prepare() gives each process about 1/n_proc of the batches
        cap = math.ceil(plan.max_steps / accum) if plan.max_steps else None
        if plan.num_epochs is None:
            total = cap
        else:
            total = math.ceil(math.ceil(batches / accum) / n_proc) * plan.num_epochs
            if cap:
                total = min(total, cap)
        start = self._check_hsdp_resume(plan.resume_path) if (self._hsdp and plan.resume_path) else plan.start_step
        if self._hsdp and accum > 1 and plan.max_steps:
            # Every epoch ends with a window of its own (accumulation_windows): count the windows exactly.
            left = max(0, plan.max_steps - start)
            if plan.num_epochs is not None:
                left = min(left, max(0, plan.num_epochs - start // per_process) * per_process)
            whole, tail = divmod(left, per_process)
            total = (opt_steps_at(start, per_process, accum) + whole * math.ceil(per_process / accum)
                     + math.ceil(tail / accum))  # fmt: skip
        return total, opt_steps_at(start, per_process, accum)

    def _check_hsdp_resume(self, resume_path: str) -> int:
        """An HSDP resume builds the model from this launch's config and restores the state non-strictly, while the run
        keeps its ``config.yaml`` (what ``apexio-peraction serve core`` rebuilds from): a changed model key would train on unnoticed
        and leave a checkpoint its own config does not describe. The model config and the schedule settings must be
        the run's; returns the run's ``training.start_step``."""
        from omegaconf import OmegaConf

        from apexio_peraction.train.resume_loader import diff_model_cfgs

        run_dir = os.path.normpath(resume_path)
        if os.path.basename(run_dir).startswith(STATE_PREFIX):
            run_dir = os.path.dirname(run_dir)
        run_cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
        changed = diff_model_cfgs(run_cfg.model, self.cfg.model)[0]
        if changed:
            shown = ", ".join(f"model.{k} ({was!r} -> {now!r})" for k, was, now in changed[:8])
            raise ValueError(
                f"an HSDP resume needs the run's model config ({run_dir}/config.yaml); this launch changes {shown}. "
                "Relaunch with the run's values, or start a new run from its weights (training.init_weights_path / "
                "finetune_checkpoint_path)"
            )
        for key in _HSDP_RESUME_FIXED:
            if get_cfg(run_cfg.training, key, None) != get_cfg(self.cfg.training, key, None):
                raise ValueError(f"an HSDP resume needs training.{key} unchanged; start a new run from the weights "
                                 "instead")  # fmt: skip
        return int(get_cfg(run_cfg.training, "start_step", 0) or 0)

    def _build_hooks(self, plan: _TrainingPlan, run_dir: str, is_main: bool) -> _TrainingHooks:
        """The optional parts the config turns on, built in a fixed order (some draw from the RNGs)."""
        t = self.cfg.training
        eval_steps = get_cfg(t, "eval_steps", None)
        hooks = _TrainingHooks(log_every=int(get_cfg(t, "metrics_log_steps", 10) or 0),
                     eval_steps=int(eval_steps) if eval_steps else None,
                     eval_at={int(s) for s in (get_cfg(t, "eval_at_steps", None) or [])})  # fmt: skip
        if hooks.eval_steps:
            from apexio_peraction.train.action_eval import ActionEvaluator

            hooks.evaluator = ActionEvaluator(
                get_cfg(t, "action_eval", None), self.cfg.data, self.cfg.embodiment, run_dir=run_dir
            )
            if get_cfg(t, "prediction_visualizer", None):
                from apexio_peraction.train.prediction_visualizer import PredictionVisualizer

                hooks.prediction_visualizer = PredictionVisualizer(
                    t.prediction_visualizer,
                    hooks.evaluator.dataset,
                    run_dir=run_dir,
                    batch_size=plan.batch_size,
                )
        if get_cfg(t, "grad_diagnostics", True) and hooks.log_every and plan.max_grad_norm is not None:
            from apexio_peraction.train.grad_diagnostics import GradDiagnostics, parameter_parts

            parts, part_of = parameter_parts(self.architecture.named_parameters()) if self._hsdp else ([], None)
            hooks.grad_diagnostics = GradDiagnostics(
                spike_ratio=float(get_cfg(t, "grad_spike_ratio", 5.0)),
                spike_history=int(get_cfg(t, "grad_spike_history", 2000)),
                parts=parts,
                part_of=part_of,
                is_main=is_main,
                run_dir=run_dir,
            )
            if is_main and parts:
                logger.info("[grad-diag] per-part grad norms: %s", parts)
        if get_cfg(t, "profile", None):
            from apexio_peraction.train.profiling import StepProfiler

            hooks.profiler = StepProfiler(t.profile, run_dir, self._rank)
        if get_cfg(t, "input_timing_steps", 0):
            from apexio_peraction.train.profiling import InputTiming

            hooks.input_timing = InputTiming(t.input_timing_steps, run_dir, self._rank)
        if get_cfg(t, "gc_interval", None):
            from apexio_peraction.train.profiling import SyncedGc

            hooks.synced_gc = SyncedGc(
                int(t.gc_interval),
                get_cfg(t, "gc_full_interval", None),
                clear_dtensor=self._hsdp,
                is_main=is_main,
            )
        return hooks

    def _start_position(self, run: _RunState, resume_state_dir: str | None) -> bool:
        """Where the loop starts: a resumed state, ``training.start_step``, or step 0; False when a resumed run is
        complete already (it has been finished)."""
        plan, batches = run.plan, len(run.dataloader)
        if resume_state_dir is not None:
            run.global_step, run.opt_step, run.start_epoch, run.skip_first = self.resume_if_configured(
                resume_state_dir, run.dataloader, plan.grad_accum
            )
            epochs_done = plan.num_epochs is not None and run.start_epoch >= plan.num_epochs
            if epochs_done or (plan.max_steps and run.global_step >= plan.max_steps):
                logger.info("[resume] step %d: the run is complete; finishing it", run.global_step)
                self.finish_training(run.run_dir, run.global_step, plan.save_steps, plan.keep_last_k, run.is_main,
                                     run.swanlab)  # fmt: skip
                return False
            if run.skip_first > 0 and self._run_seed is None:
                logger.warning(
                    "[resume] resuming mid-epoch (skip_first=%d) without project.seed: the DataLoader shuffle does not "
                    "repeat, so the resumed epoch's batches differ from the original run's and some samples may be "
                    "trained twice or not at all. Set project.seed for an exact mid-epoch resume.",
                    run.skip_first,
                )
        if plan.start_step:
            run.global_step, run.opt_step = plan.start_step, opt_steps_at(plan.start_step, batches, plan.grad_accum)
            run.start_epoch = plan.start_step // max(batches, 1)
            logger.info("[start_step] global_step=%d opt_step=%d epoch=%d lr=%s", run.global_step, run.opt_step,
                        run.start_epoch, [f"{g['lr']:.4e}" for g in run.optimizer.param_groups])  # fmt: skip
        if self._hsdp and plan.save_full_states and plan.max_steps and plan.max_steps > run.global_step:
            left = plan.max_steps - run.global_step
            if plan.num_epochs is not None:
                left = min(left, (plan.num_epochs - run.start_epoch) * batches - run.skip_first)
            if ((run.skip_first + left) % batches) % plan.grad_accum:
                raise ValueError("HSDP max_steps must end at an optimizer step (a state is saved there): use "
                                 "num_epochs with max_steps=null, or a max_steps on a window boundary")  # fmt: skip
        return True

    # ------------------------------------------------------------------ the loop

    def _loop(self, run: _RunState) -> None:
        from tqdm import tqdm

        plan = run.plan
        batches = len(run.dataloader)
        if plan.num_epochs is None:
            total = plan.max_steps
        else:
            total = batches * plan.num_epochs if not plan.max_steps else min(batches * plan.num_epochs, plan.max_steps)
        run.first_step = run.global_step
        run.step_clock = run.window_clock = time.monotonic()
        if run.is_main:
            run.pbar = tqdm(total=total, desc="Training", unit="step", initial=min(run.global_step, total))
        assert self.accelerator is not None, "Trainer requires an Accelerator"
        set_train_step = self._model().set_train_step
        epochs = (
            itertools.count(run.start_epoch) if plan.num_epochs is None else range(run.start_epoch, plan.num_epochs)
        )
        for epoch in epochs:
            for batch_in_epoch, batch, loss_norm, sync in self._epoch_windows(run, epoch):
                losses, grad_norm = self._micro_step(run, batch, loss_norm, sync, set_train_step)
                if self._after_step(run, epoch, batch_in_epoch, losses, grad_norm):
                    return
        self._close_pbar(run)
        self.finish_training(run.run_dir, run.global_step, plan.save_steps, plan.keep_last_k, run.is_main,
                             run.swanlab)  # fmt: skip

    def _epoch_windows(self, run: _RunState, epoch: int):
        """The epoch's batches as gradient-accumulation windows (``accumulation_windows``); on the resumed epoch the
        batches consumed before the checkpoint are skipped."""
        loader = run.dataloader
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        resumed = epoch == run.start_epoch
        if resumed and run.skip_first > 0:
            from accelerate import skip_first_batches

            batches = skip_first_batches(loader, run.skip_first)
        else:
            batches = loader
        if hasattr(batches, "set_epoch"):
            batches.set_epoch(epoch)
        timing, accum = run.hooks.input_timing, run.plan.grad_accum
        if timing is not None:
            batches = timing.batches(batches)

        def window_norm(window):
            if timing is not None:
                return timing.norm(window, lambda w: self.loss_norm(w, accum))
            return self.loss_norm(window, accum)

        return accumulation_windows(batches, run.skip_first if resumed else 0, accum, window_norm)

    def _micro_step(self, run: _RunState, batch, loss_norm, sync: bool, set_train_step):
        """Forward and backward of one micro-batch; on the window's last one, the clip and the optimizer step.
        ``(losses, the gradient norm before clipping, 0 between optimizer steps)``."""
        if self._run_seed is not None:
            # The timesteps and noise of this (rank, step): the same across runs and ZeRO stages, different per rank.
            seed = per_step_seed(self._run_seed, rank=self._rank, step=run.global_step)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        set_train_step(run.opt_step)
        acc, diag = self.accelerator, run.hooks.grad_diagnostics
        acc.gradient_state._set_sync_gradients(sync)  # not accumulate(): its end-of-epoch sync trips on the prefetch
        with contextlib.nullcontext() if sync else acc.no_sync(self.architecture):
            with record_function("train/forward"):
                losses = self.compute_loss(batch, loss_norm)
            if diag is not None:
                diag.observe_micro(
                    batch, losses, loss_norm, count_valid_losses(batch) if loss_norm is not None else None
                )
            with record_function("train/backward"):
                acc.backward(losses["total"])
            grad_norm, grad_parts = torch.tensor(0.0, device=losses["total"].device), None
            if acc.sync_gradients:
                with record_function("train/optimizer"):
                    grad_norm, grad_parts = self._clip(run, grad_norm)
                    run.optimizer.step()
                    if run.scheduler is not None:
                        run.scheduler.step()
                    run.optimizer.zero_grad()
                run.opt_step += 1
                if diag is not None:
                    diag.observe_step(run.opt_step, grad_norm, grad_parts)
        return losses, grad_norm

    def _clip(self, run: _RunState, unclipped):
        """Clip the gradients to ``max_grad_norm``: ``(their norm before, the per-part norms under HSDP with
        grad_diagnostics)``. Without a max norm nothing is clipped and ``unclipped`` (0) is the reported norm."""
        limit = run.plan.max_grad_norm
        if limit is None:
            return unclipped, None
        if not self._hsdp:
            return torch.tensor(
                float(self.accelerator.clip_grad_norm_(run.params, limit)), device=unclipped.device
            ), None
        from apexio_peraction.train.hsdp import clip_grad_norm_

        diag = run.hooks.grad_diagnostics
        if diag is not None and diag.part_of:
            norm, parts = clip_grad_norm_(run.params, limit, self._hsdp_mesh, part_of=diag.part_of,
                                          n_parts=len(diag.parts))  # fmt: skip
            return norm.detach(), parts
        return clip_grad_norm_(run.params, limit, self._hsdp_mesh).detach(), None

    def _after_step(self, run: _RunState, epoch: int, batch_in_epoch: int, losses: dict, grad_norm) -> bool:
        """The bookkeeping of a finished micro-batch: metrics, logs, evals, checkpoints. True when ``max_steps`` is
        reached; the run is then finished."""
        plan, hooks = run.plan, run.hooks
        run.global_step += 1
        step = run.global_step
        if hooks.input_timing is not None:
            hooks.input_timing.finish(step)
        if self._hsdp:
            self._hsdp_progress = {
                "opt_step": run.opt_step,
                "epoch": epoch,
                "batch_in_epoch": batch_in_epoch,
                "batches_per_epoch": len(run.dataloader),
            }
        if hooks.synced_gc is not None:
            hooks.synced_gc.step(step)
        self._log_after_step(run, step, epoch, losses, grad_norm)
        if hooks.profiler is not None:
            hooks.profiler.step(step - run.first_step)
        self._eval_and_save(run, step, epoch)
        if plan.max_steps and step >= plan.max_steps:
            self._close_pbar(run)
            self.finish_training(run.run_dir, step, plan.save_steps, plan.keep_last_k, run.is_main, run.swanlab)
            return True
        return False

    def _log_after_step(self, run: _RunState, step: int, epoch: int, losses: dict, grad_norm) -> None:
        plan, hooks, acc = run.plan, run.hooks, self.accelerator
        # The host syncs and the ranks gather on logged steps only (a condition every rank evaluates alike), so the
        # host can queue the next step while the GPU finishes this one.
        log_now = bool(hooks.log_every) and (step % hooks.log_every == 0 or step == run.first_step + 1)
        metrics = reduce_step_metrics(acc, losses, grad_norm) if (log_now or plan.debug) else None
        diag, diag_record = (
            hooks.grad_diagnostics.flush(step) if (hooks.grad_diagnostics is not None and log_now) else ({}, {})
        )
        lr = base_lr(run.optimizer)
        now = time.monotonic()
        steps_per_sec = 1.0 / max(now - run.step_clock, 1e-9)
        run.step_clock = now
        run.window_steps += 1
        self.log_step(metrics=metrics, global_step=step, opt_step=run.opt_step, epoch=epoch, lr=lr,
                      steps_per_sec=steps_per_sec, batch_size=plan.batch_size, pbar=run.pbar, swanlab_run=run.swanlab,
                      debug=plan.debug, run_dir=run.run_dir, grad_diagnostics=diag)  # fmt: skip
        if log_now:
            self.log_metrics_jsonl(losses, metrics, step, epoch, run.optimizer, steps_per_sec, run.is_main,
                                   sec_per_step=(now - run.window_clock) / run.window_steps,
                                   extra={**diag, **diag_record})  # fmt: skip
            run.window_clock, run.window_steps = now, 0

    def _eval_and_save(self, run: _RunState, step: int, epoch: int) -> None:
        plan, hooks, acc = run.plan, run.hooks, self.accelerator
        if hooks.evaluator is not None and (step % hooks.eval_steps == 0 or step in hooks.eval_at):
            self._evaluate(run, step)
            run.step_clock = run.window_clock = time.monotonic()
            run.window_steps = 0
        if plan.save_steps and step % plan.save_steps == 0:
            run.save_pending = True
        # A save with HSDP full states waits for an optimizer step: its data cursor must sit on a window boundary.
        if run.save_pending and (not (self._hsdp and plan.save_full_states) or acc.sync_gradients):
            self._save(run, step, epoch)

    def _save(self, run: _RunState, step: int, epoch: int) -> None:
        """The weights, the resumable state when the run keeps them, then retention over both."""
        save_weights(self.accelerator, self.architecture, run.run_dir, step, final=False)
        if run.plan.save_full_states and self._hsdp:
            self.save_hsdp_state(run.run_dir, step)
        elif run.plan.save_full_states:
            save_full_state(self.accelerator, run.run_dir, step, run.opt_step, epoch)
        if run.is_main:
            manage_checkpoints(run.run_dir, run.plan.keep_last_k)
        run.save_pending = False

    def _evaluate(self, run: _RunState, step: int) -> None:
        hooks = run.hooks
        results = hooks.evaluator.run(self.architecture, step=step)
        if run.is_main:
            shown = {k: round(v, 6) for k, v in results.items() if "/L" not in k and not k.startswith("by_task/")}
            logger.info("[eval-action] step %d: %s", step, shown)
            if run.swanlab is not None:
                run.swanlab.log({f"eval/{k}": v for k, v in results.items()}, step=step)
        if hooks.prediction_visualizer is not None:
            images = hooks.prediction_visualizer.run(self.architecture, step=step)
            if run.swanlab is not None and images:
                run.swanlab.log(images, step=step)

    @staticmethod
    def _close_pbar(run: _RunState) -> None:
        if run.pbar is not None:
            run.pbar.update(run.global_step - run.pbar.n)
            run.pbar.close()

    def _model(self):
        """The PerActionCore module itself. Under HSDP Accelerate never wraps it, and it is not asked to unwrap it:
        ``unwrap_model`` imports deepspeed whenever that is installed, and deepspeed fails to import on a machine
        without the CUDA toolkit (pip's torch brings none), which stopped every HSDP run there."""
        if self._hsdp or self.accelerator is None:
            return self.architecture
        return self.accelerator.unwrap_model(self.architecture)

    # ------------------------------------------------------------------ what train() builds

    def build_optimizer(self) -> torch.optim.Optimizer:
        """AdamW over ``PerActionCore.param_groups``, each group at its ``lr_scale`` of the LR (Cognition-Sys1 at 0.1x)."""
        t = self.cfg.training
        model = self._model()
        lr = float(t.learning_rate)
        groups = [
            {"params": g["params"], "lr": lr * float(g.get("lr_scale", 1.0)), "name": g.get("name", str(i))}
            for i, g in enumerate(model.param_groups())
            if g["params"]
        ]
        if not get_cfg(t, "decay_1d_params", True):
            groups = split_no_decay_groups(groups, dict(model.named_parameters()))
        for g in groups:
            logger.info("[optimizer] group %s: %.1fM params, lr=%.2e", g["name"],
                        sum(p.numel() for p in g["params"]) / 1e6, g["lr"])  # fmt: skip
        betas = tuple(getattr(t, "adam_betas", [0.9, 0.95]))
        decay = float(t.weight_decay)
        if self._hsdp:
            # Fused, on the local shards: an optimizer step dispatched through DTensor leaks (see LocalShardAdamW).
            from apexio_peraction.train.hsdp import LocalShardAdamW

            return LocalShardAdamW(groups, lr=lr, weight_decay=decay, betas=betas, fused=True)
        fused = {"fused": True} if get_cfg(t, "adam_fused", False) else {}  # one kernel per group, not ~10 foreach ops
        return torch.optim.AdamW(groups, lr=lr, weight_decay=decay, betas=betas, **fused)

    def build_dataloader(self, batch_size: int) -> torch.utils.data.DataLoader:
        """The shuffled training DataLoader; a seeded run gets a per-rank generator and a ``worker_init_fn``, so the
        dataset's randomness repeats across runs and still changes per epoch and worker."""
        t = self.cfg.training
        workers = int(t.dataset_num_workers)
        options: dict = {
            "batch_size": batch_size,
            "shuffle": True,
            "num_workers": workers,
            "collate_fn": self.architecture.cognition_sys1.collate_fn(),
            "pin_memory": True,
        }
        if not get_cfg(t, "dataset_in_order", True):
            options["in_order"] = False
            logger.warning("Ready-batch delivery enabled: batch order and mid-epoch resume are not exact.")
        prefetch = get_cfg(t, "dataset_prefetch_factor", None)
        if workers > 0 and prefetch is not None:
            if int(prefetch) < 1:
                raise ValueError("training.dataset_prefetch_factor must be positive")
            options["prefetch_factor"] = int(prefetch)
        if self._run_seed is not None:
            from apexio_peraction.train.seeding import build_dataloader_generator, dataloader_worker_init_fn

            options["generator"] = build_dataloader_generator(self._run_seed, rank=self._rank)
            options["worker_init_fn"] = dataloader_worker_init_fn
        return torch.utils.data.DataLoader(self.dataset, **options)

    def build_lr_scheduler(self, optimizer, total_opt_steps: int, debug: bool = False, start_opt_step: int = 0):
        """Linear warmup then cosine (``training.lr_scheduler: cosine``), or ``None``: a constant LR (null, and debug
        runs). Param groups at different LRs, or a schedule that starts later, take the per-group ``LambdaLR`` form."""
        kind = getattr(self.cfg.training, "lr_scheduler", None)
        if kind not in (None, "cosine"):
            raise ValueError(f"training.lr_scheduler must be cosine or null (constant), got {kind!r}")
        if debug or kind is None:
            return None
        common = {"total_opt_steps": total_opt_steps, "cfg": self.cfg, "num_processes": self.accelerator.num_processes}
        if len({g["lr"] for g in optimizer.param_groups}) > 1 or start_opt_step:
            from apexio_peraction.train.optim import build_cosine_lambda_scheduler

            return build_cosine_lambda_scheduler(optimizer, start_opt_step=start_opt_step, **common)
        return build_cosine_scheduler(optimizer, **common)

    def setup_run_dir(self, debug: bool, resume_path: str | None) -> tuple[str, str | None]:
        """``(run dir, resume state dir or None)``, absolute. A resume reuses its run dir (the deploy assets are there
        already); otherwise rank 0 creates a timestamped one, writes the deploy assets and tells the other ranks. Every
        rank then looks for itself (the resume state, or the new run dir's ``config.yaml``) and the ranks compare what
        they found: a node that does not share the file system, or resolves a relative path elsewhere, raises on every
        rank now, instead of a checkpoint split across nodes later or some ranks left waiting in a collective."""
        state_dir = find_latest_accel_state(resume_path) if resume_path else None
        if resume_path and self._hsdp and os.path.basename(os.path.normpath(resume_path)).startswith(STATE_PREFIX):
            # HSDP may resume one named state rather than the run's latest
            named = os.path.isfile(os.path.join(resume_path, STATE_MARKER))
            state_dir = resume_path if named else None
        state_dir = state_dir and os.path.abspath(state_dir)
        if resume_path:
            differ = _ranks_unlike_rank0(state_dir)
            if differ:
                raise RuntimeError(
                    f"ranks {differ} find another resume state than rank 0 in training.resume_checkpoint_path={resume_path} "
                    f"(this rank: {state_dir}): {_SHARED_FS}"
                )
        if resume_path and state_dir is None:
            raise FileNotFoundError(
                f"training.resume_checkpoint_path={resume_path} holds no complete {STATE_PREFIX}*: resumable states are "
                "written only with training.save_full_states_for_resume=true, and a finished run drops them. "
                "training.finetune_checkpoint_path warm-starts a new run from the weights instead."
            )
        if state_dir is not None:
            run_dir = os.path.dirname(state_dir)
            logger.info("[resume] run dir %s, state %s", run_dir, os.path.basename(state_dir))
            if self.dataset is not None:  # the run dir's stats stay; they must still be the dataset's
                verify_resume_normalization_stats(run_dir, self.dataset)
            return run_dir, state_dir
        run_dir = None
        if self.accelerator.is_main_process:
            from datetime import datetime

            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ("_debug" if debug else "")
            run_dir = create_run_dir(getattr(self.cfg.training, "output_path", "./models"), stamp)
            # A self-contained deployment: the config, the processor, the stats and the deploy info beside the weights.
            save_config(run_dir, self.cfg)
            save_cognition_sys1_processor(run_dir, self.architecture)
            if self.dataset is not None:
                save_normalization_stats(run_dir, self.dataset)
                write_deploy_info_from_dataset(run_dir, self.dataset)
        import torch.distributed as dist

        shared = [run_dir]
        dist.broadcast_object_list(shared, src=0)
        run_dir = shared[0]
        blind = _ranks_unlike_rank0(os.path.isfile(os.path.join(run_dir, "config.yaml")))
        if blind:
            raise RuntimeError(f"ranks {blind} do not see {run_dir}/config.yaml, which rank 0 wrote: {_SHARED_FS}")
        logger.info("run dir: %s", run_dir)
        return run_dir, None

    def prepare_accelerate(self, optimizer, dataloader, scheduler):
        """Hand the optimizer, the DataLoader and the scheduler (and, but under HSDP, the model) to ``prepare``."""
        acc = self.accelerator
        rest = [optimizer, dataloader] + ([scheduler] if scheduler is not None else [])
        if self._hsdp:  # the model is sharded already (setup_hsdp); Accelerate shards the data only
            prepared = acc.prepare(*rest)
            logger.info("architecture HSDP-sharded (intra-node ZeRO-2), device=%s", acc.device)
        else:
            self.architecture, *prepared = acc.prepare(self.architecture, *rest)
            # self.architecture is now the engine the loop runs forward / backward through; set up the module itself
            acc.unwrap_model(self.architecture).to(acc.device)
            logger.info("model prepared as %s on %s", type(self.architecture).__name__, acc.device)
        optimizer, dataloader = prepared[0], prepared[1]
        return optimizer, dataloader, (prepared[2] if scheduler is not None else None)

    def setup_hsdp(self) -> None:
        """Shard the (on-device, identically initialised) architecture in-node, replicate across nodes."""
        from apexio_peraction.train.hsdp import apply_hsdp, build_hsdp_mesh, check_replicas_identical

        arch = self.architecture.to(self.accelerator.device)
        check_replicas_identical(arch)
        self._hsdp_mesh = build_hsdp_mesh(get_cfg(self.cfg.training, "hsdp_shard_size", None))
        self.architecture = apply_hsdp(arch, self._hsdp_mesh)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ per step

    def compute_loss(self, batch, loss_norm: dict | None = None) -> dict:
        """The branch-structured PerAction loss: ``total`` / ``pred`` / ``action``, and the remaining ``loss_*`` terms
        as ``extras``. Through ``__call__``: FSDP2 unshards on forward hooks, DeepSpeed runs its engine's forward."""
        kwargs = {} if loss_norm is None else {"loss_norm": loss_norm}
        out = self.architecture(build_model_batch(batch, self.accelerator.device), **kwargs)
        extras = {k: v for k, v in out.items() if k.startswith("loss_") and k not in ("loss_pred", "loss_action")}
        return {"total": out["loss"], "pred": out["loss_pred"], "action": out["loss_action"], "extras": extras}

    def loss_norm(self, window: list, grad_accum: int) -> dict | None:
        """Mean denominators of an accumulation window (valid samples per loss): the window's global count /
        (ranks * grad_accum), so the averaged gradient is the mean over its valid samples."""
        counts = [count_valid_losses(batch) for batch in window]
        keys = list(counts[0])
        total = torch.stack([sum(c[k] for c in counts) for k in keys]).float().to(self.accelerator.device)
        total = self.accelerator.reduce(total, reduction="sum")
        return dict(zip(keys, total.clamp(min=1) / (self.accelerator.num_processes * grad_accum)))

    def log_step(self, *, metrics, global_step, opt_step, epoch, lr, steps_per_sec, batch_size, pbar, swanlab_run,
                 debug, run_dir, grad_diagnostics: dict | None = None) -> None:  # fmt: skip
        """A logged step to the progress bar and swanlab and, in a debug run, the log and the loss CSV. With
        ``grad_diagnostics`` (every optimizer step since the last log) ``train/grad_norm`` is the window's mean, beside
        ``train/grad_norm_max`` and the per-part ``train/grad_norm{,_max}/<part>``. Unlogged steps (``metrics`` None)
        show nothing: the bar catches up at the next logged one."""
        if metrics is None:
            return
        extra_losses = [("action", "loss_action")]
        total, pred, norm = metrics["loss_total"], metrics["loss_pred"], metrics["grad_norm"]
        if pbar is not None:
            shown = {"loss": f"{total:.4f}", "pred": f"{pred:.4f}"}
            shown.update({name: f"{metrics[key]:.4f}" for name, key in extra_losses})
            shown.update(lr=f"{lr:.2e}", epoch=epoch)
            pbar.set_postfix(shown, refresh=False)
            pbar.update(global_step - pbar.n)
        if swanlab_run is not None:
            processes = self.accelerator.num_processes if self.accelerator is not None else 1
            record = {"train/loss": total, "train/loss_pred": pred, "train/grad_norm": norm, "train/lr": lr,
                      "performance/steps_per_sec": steps_per_sec,
                      "performance/samples_per_sec": steps_per_sec * batch_size * processes}  # fmt: skip
            record.update({f"train/loss_{name}": metrics[key] for name, key in extra_losses})
            if grad_diagnostics:
                record["train/grad_norm"] = grad_diagnostics["grad_norm_mean"]
                record.update({f"train/{k}": v for k, v in grad_diagnostics.items() if k != "grad_norm_mean"})
            swanlab_run.log(record, step=global_step)
        if not debug or not (self.accelerator is None or self.accelerator.is_main_process):
            return
        parts = " ".join(f"{name}={metrics[key]:.6f}" for name, key in extra_losses)
        line = (f"[debug][step {global_step:04d} opt {opt_step:04d}] loss={total:.6f} pred={pred:.6f} {parts} "
                f"grad_norm={norm:.6f} lr={lr:.3e} epoch={epoch} steps_per_sec={steps_per_sec:.3f}")  # fmt: skip
        logger.info(line)
        if pbar is not None:
            pbar.write(line)
        else:
            print(line, flush=True)
        if run_dir:
            write_debug_loss_row(run_dir, labels=extra_losses, metrics=metrics, global_step=global_step,
                                 opt_step=opt_step, epoch=epoch, lr=lr, steps_per_sec=steps_per_sec)  # fmt: skip

    def log_metrics_jsonl(self, losses, metrics, global_step, epoch, optimizer, steps_per_sec, is_main,
                          sec_per_step: float | None = None, extra: dict | None = None) -> None:  # fmt: skip
        """Append rank-averaged training losses to ``<run>/metrics.jsonl`` (alongside swanlab).

        ``steps_per_sec`` is the logged step alone; ``sec_per_step`` averages every step since the last log;
        ``extra`` (grad diagnostics) is merged into the record.
        """
        from apexio_peraction.train.action_eval import append_metrics

        extras = losses.get("extras") or {}
        names = sorted(extras)
        if names:
            vals = torch.stack([extras[n].detach().float().reshape(()) for n in names])
            if self.accelerator.num_processes > 1:
                vals = self.accelerator.reduce(vals, reduction="mean")
            extra_vals = dict(zip(names, vals.tolist()))
        else:
            extra_vals = {}
        if torch.cuda.is_available():  # peak over ranks, since the last log
            mem = torch.tensor([torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30],
                               device=torch.device("cuda", torch.cuda.current_device()))  # fmt: skip
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(mem, op=torch.distributed.ReduceOp.MAX)
            torch.cuda.reset_peak_memory_stats()
            extra_vals["max_mem_alloc_gb"], extra_vals["max_mem_reserved_gb"] = mem.tolist()
        if not is_main:
            return
        record = {
            "step": global_step,
            "type": "train",
            "epoch": epoch,
            "loss": metrics["loss_total"],
            "loss_action": metrics["loss_action"],
            "loss_pred": metrics["loss_pred"],
            "grad_norm": metrics["grad_norm"],
            "steps_per_sec": steps_per_sec,
            **extra_vals,
        }
        if sec_per_step is not None:
            record["sec_per_step"] = sec_per_step
        record.update(extra or {})
        for group in optimizer.param_groups:
            record[f"lr/{group.get('name', 'group')}"] = group["lr"]
        append_metrics(self._run_dir, record)

    # ------------------------------------------------------------------ resume and finish

    def resume_if_configured(self, resume_state_dir: str, dataloader, grad_accum: int) -> tuple[int, int, int, int]:
        """Restore a resumable state (after ``prepare``): ``(global_step, opt_step, start_epoch, batches to skip)``."""
        batches = len(dataloader)
        if self.accelerator.is_main_process:
            logger.info("[resume] restoring %s", resume_state_dir)
        if self._hsdp:
            from apexio_peraction.train.hsdp import load_training_state, resume_position

            meta = load_training_state(self.architecture, self._hsdp_optimizer, self._hsdp_scheduler, resume_state_dir,
                                       batch_size=int(self.cfg.training.batch_size), grad_accum=grad_accum,
                                       batches_per_epoch=batches)  # fmt: skip
            global_step, opt_step = int(meta["global_step"]), int(meta["opt_step"])
            start_epoch, skip = resume_position(meta, batches, grad_accum)
            self.accelerator.step = 0
            self._hsdp_last_saved_step = global_step
        else:
            saved = int(load_full_state(self.accelerator, resume_state_dir).get("global_step", 0))
            start_epoch, skip, global_step = compute_resume_position(saved, batches, grad_accum)
            opt_step = opt_steps_at(global_step, batches, grad_accum)
        if self.accelerator.is_main_process:
            logger.info("[resume] at global_step=%d opt_step=%d epoch=%d, skipping %d batches", global_step, opt_step,
                        start_epoch, skip)  # fmt: skip
        return global_step, opt_step, start_epoch, skip

    def save_hsdp_state(self, run_dir: str, global_step: int) -> None:
        from apexio_peraction.train.hsdp import save_training_state

        if self._hsdp_last_saved_step == global_step:
            return
        if self._hsdp_progress is None:
            raise ValueError("Cannot save HSDP state without a training data cursor")
        save_training_state(
            self.accelerator,
            self.architecture,
            self._hsdp_optimizer,
            self._hsdp_scheduler,
            run_dir,
            global_step,
            **self._hsdp_progress,
            batch_size=int(self.cfg.training.batch_size),
            grad_accum=int(self.cfg.training.gradient_accumulation_steps),
        )
        self._hsdp_last_saved_step = global_step

    def finish_training(self, run_dir: str, global_step: int, save_steps, keep_last_k: int, is_main: bool,
                        swanlab_run) -> None:  # fmt: skip
        """The end of every run: the final weights (a run that saves nothing writes none), retention (a finished run
        keeps no resumable state, unless HSDP keeps them for a later resume) and swanlab closed."""
        keeps_states = self._hsdp and get_cfg(self.cfg.training, "save_full_states_for_resume", False)
        if save_steps:
            save_weights(self.accelerator, self.architecture, run_dir, global_step, final=True)
            if keeps_states and global_step > 0:
                self.save_hsdp_state(run_dir, global_step)
        self.accelerator.wait_for_everyone()
        if is_main:
            if keeps_states:
                manage_checkpoints(run_dir, keep_last_k)
            else:
                finalize_keep_weights_only(run_dir, keep_last_k)
        if swanlab_run is not None:
            swanlab_run.finish()
