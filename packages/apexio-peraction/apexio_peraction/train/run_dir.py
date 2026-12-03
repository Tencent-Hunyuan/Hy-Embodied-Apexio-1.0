"""What a training run writes into its run directory, and how it finds it again.

A run directory holds the deploy assets (written once, at the start: ``config.yaml``, the stats file, the
Cognition-Sys1 processor, ``deploy_info.json``), ``checkpoint_step_<N>.safetensors`` weights and, with
``training.save_full_states_for_resume``, ``accel_state_step_<N>/`` resumable states, pruned together.
"""

import glob
import json
import logging
import os
import shutil

from apexio_peraction.artifacts import STATE_PREFIX, WEIGHTS_PREFIX, step_of

logger = logging.getLogger(__name__)

STATE_MARKER = "trainer_state.json"  # written last into a resumable state: a directory without it is incomplete


# ------------------------------------------------------------------ deploy assets, written once


def create_run_dir(output_path: str, name: str) -> str:
    """A new, empty ``<output_path>/<name>``, absolute; ``<name>_2``, ``<name>_3``, ... when the name is taken. The
    names are timestamps to the second, and two runs in one directory would keep the first one's deploy assets (they are
    written once) beside the second one's weights."""
    base = os.path.abspath(os.path.join(output_path, name))
    path, n = base, 1
    while True:
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            n += 1
            path = f"{base}_{n}"


def save_cognition_sys1_processor(run_dir: str, model) -> None:
    """Cognition-Sys1's processor (tokenizer, chat template, image processor) into the run dir as ``PROCESSOR_DIR``,
    so deploying, finetuning or resuming the run uses the one it trained with. Written once; an encoder without a
    processor (umt5) writes nothing."""
    from apexio_peraction.model.cognition_sys1 import PROCESSOR_DIR

    processor = getattr(getattr(model, "cognition_sys1", None), "processor", None)
    dst = os.path.join(run_dir, PROCESSOR_DIR)
    if processor is None or os.path.exists(dst):
        return
    processor.save_pretrained(dst)
    logger.info("Saved the Cognition-Sys1 processor to %s", dst)


def save_config(run_dir: str, cfg) -> None:
    """The run's Hydra config as ``config.yaml`` (what deployment rebuilds the model from); written once."""
    from omegaconf import OmegaConf

    path = os.path.join(run_dir, "config.yaml")
    if os.path.exists(path):
        return
    os.makedirs(run_dir, exist_ok=True)
    OmegaConf.save(cfg, path)
    logger.info("run config -> %s", path)


def save_normalization_stats(run_dir: str, dataset) -> None:
    """A copy of the dataset's stats file (``apexio-peraction data stats``) as ``STATS_FILE``, with its
    ``{<embodiment>, <embodiment>_state}`` groups, from which deployment normalizes. Written once; a dataset without a
    stats file copies nothing."""
    from apexio_peraction.data.transforms.normalize import STATS_FILE

    dst = os.path.join(run_dir, STATS_FILE)
    if os.path.exists(dst):
        logger.info("[normalizer] the run dir has its %s already (%s): not copied again", STATS_FILE, dst)
        return
    src = getattr(dataset, "normalization_stats_path", None)
    if not src:
        logger.info("[normalizer] the dataset names no normalization_stats_path: no stats copied into the run dir")
        return
    if not os.path.exists(src):
        logger.warning("[normalizer] the dataset's normalization_stats_path %s does not exist: no stats copied", src)
        return
    os.makedirs(run_dir, exist_ok=True)
    shutil.copyfile(src, dst)
    logger.info("[normalizer] stats %s -> %s", src, dst)


def write_deploy_info_from_dataset(run_dir: str, dataset) -> None:
    """``deploy_info.json`` and its frames (``data.deploy_info``) from the dataset the run trains on. Written once;
    a failure is logged, not raised: the run trains without it and ``apexio-peraction data export-deploy-info`` writes it later."""
    from apexio_peraction.data.deploy_info import DEPLOY_INFO_FILE, build_deploy_info, save_deploy_info

    root = getattr(dataset, "root", None)
    if root is None or os.path.exists(os.path.join(run_dir, DEPLOY_INFO_FILE)):
        return
    try:
        info, frames = build_deploy_info(str(root), dataset.embodiment, step=dataset.step)
        save_deploy_info(run_dir, info, frames)
    except Exception as e:  # noqa: BLE001 - deploy metadata must not cost the training run
        logger.warning(
            "[deploy-info] not written (apexio-peraction data export-deploy-info writes it later): %s: %s",
            type(e).__name__,
            e,
        )
        return
    logger.info("[deploy-info] %d instructions, %d frames -> %s", len(info["instructions"]), len(frames), run_dir)


def _same_stats(a, b) -> bool:
    """Exact equality of two ``load_stats`` payloads, NaN equal to NaN. No tolerance: a resumed run must normalize
    exactly as its weights and optimizer state were trained, and regenerated stats differ in the last bits."""
    import numpy as np

    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_stats(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_stats(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        x, y = np.asarray(a), np.asarray(b)
        floats = np.issubdtype(x.dtype, np.floating) or np.issubdtype(y.dtype, np.floating)
        return x.shape == y.shape and bool(np.array_equal(x, y, equal_nan=floats))
    return a == b


def verify_resume_normalization_stats(run_dir: str, dataset) -> None:
    """Refuse a resume whose run-dir stats file is missing, unreadable or not the dataset's.

    A resume keeps the run directory's ``STATS_FILE`` (deployment reads it) and its weights and optimizer state, which
    live in that file's coordinates; training on with other dataset stats would normalize one way and deploy another.
    The way out is ``finetune_checkpoint_path``, which starts a new run with freshly copied stats.
    """
    from safetensors import SafetensorError

    from apexio_peraction.data.transforms.normalize import STATS_FILE, load_stats

    src = getattr(dataset, "normalization_stats_path", None)
    if not src:
        return
    kept = os.path.join(run_dir, STATS_FILE)
    if not os.path.isfile(kept):
        raise FileNotFoundError(
            f"resume blocked: {kept} is missing, while the dataset normalizes with {src}. Restore the run's "
            f"{STATS_FILE}, or warm-start a new run from its weights with training.finetune_checkpoint_path."
        )
    if not os.path.isfile(src):
        raise FileNotFoundError(f"resume blocked: the dataset's normalization_stats_path {src} does not exist ({kept} "
                                "is what it would be compared with)")  # fmt: skip
    try:
        same = _same_stats(load_stats(kept), load_stats(src))
    except (OSError, ValueError, SafetensorError) as exc:
        raise ValueError(f"resume blocked: cannot read the stats to compare (run dir: {kept}, dataset: {src}): {exc}. "
                         "Warm-start with training.finetune_checkpoint_path instead.") from exc  # fmt: skip
    if not same:
        raise ValueError(
            f"resume blocked: the run's {STATS_FILE} is not the dataset's stats file: the restored weights and "
            "optimizer state were trained in other normalization coordinates than the dataset now gives. Warm-start "
            f"with training.finetune_checkpoint_path instead.\n  run dir: {kept}\n  dataset: {src}"
        )


# ------------------------------------------------------------------ weights and resumable states


def save_weights(accelerator, architecture, run_dir: str, global_step: int, *, final: bool) -> None:
    """``checkpoint_step_<global_step>.safetensors``, the deploy artifact; pruning is the caller's, after the full state
    is written too, so both lines stay in step.

    Under HSDP gathering the full state dict is collective: every rank takes part, rank 0 gets the CPU copy and writes
    it in bf16. Under ZeRO-1 / 2 every rank holds the full bf16 parameters, so only rank 0 builds the state dict: all
    ranks copying it to host memory at once can exhaust a node.
    """
    import torch
    from tqdm import tqdm

    from apexio_peraction.train.hsdp import full_state_dict, is_hsdp

    path = os.path.join(run_dir, f"{WEIGHTS_PREFIX}{global_step}.safetensors")
    kind = "final " if final else ""
    if is_hsdp(architecture):
        gathered = full_state_dict(architecture)
        if accelerator.is_main_process:
            logger.info("[checkpoint] writing %sstep %d -> %s", kind, global_step, path)
            as_bf16 = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in gathered.items()}
            architecture.save_checkpoint(path, state_dict=as_bf16)
            tqdm.write(f"[checkpoint] {kind}weights written: {path}")
        accelerator.wait_for_everyone()
        return
    if not accelerator.is_main_process:
        return
    start = f"[checkpoint] writing {kind}step {global_step} -> {path}"
    logger.info(start)
    tqdm.write(start)
    accelerator.unwrap_model(architecture).save_checkpoint(path, state_dict=accelerator.get_state_dict(architecture))
    done = f"[checkpoint] {kind}weights written: {path}"
    logger.info(done)
    tqdm.write(done)


def save_full_state(accelerator, run_dir: str, global_step: int, opt_step: int, epoch: int) -> None:
    """The full Accelerate state (optimizer, scheduler, RNGs, model) as ``accel_state_step_<global_step>/``, for a
    resume. Every rank writes its part (DeepSpeed shards the optimizer state); rank 0 then writes ``STATE_MARKER``
    atomically, last, so ``find_latest_accel_state`` never picks a half-written state."""
    state_dir = os.path.join(run_dir, f"{STATE_PREFIX}{global_step}")
    if accelerator.is_main_process:
        os.makedirs(state_dir, exist_ok=True)
    accelerator.wait_for_everyone()
    accelerator.save_state(state_dir)
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return
    marker = os.path.join(state_dir, STATE_MARKER)
    with open(marker + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"global_step": int(global_step), "opt_step": int(opt_step), "epoch": int(epoch)}, f)
    os.replace(marker + ".tmp", marker)


def load_full_state(accelerator, state_dir: str) -> dict:
    """Restore a ``save_full_state`` directory (after ``prepare``); its ``STATE_MARKER`` contents (global_step,
    opt_step, epoch), zeros when it has none."""
    accelerator.load_state(state_dir)
    marker = os.path.join(state_dir, STATE_MARKER)
    if not os.path.isfile(marker):
        return {"global_step": 0, "opt_step": 0, "epoch": 0}
    with open(marker, encoding="utf-8") as f:
        return json.load(f)


def find_latest_accel_state(run_dir: str) -> str | None:
    """The highest-step complete ``accel_state_step_<N>/`` of ``run_dir``, or ``None``. Complete = it holds
    ``STATE_MARKER``, which ``save_full_state`` writes only after ``accelerator.save_state`` returned (DeepSpeed's
    ``save_state`` writes no RNG files that could tell)."""
    if not run_dir or not os.path.isdir(run_dir):
        return None
    complete = [
        (step_of(name, STATE_PREFIX), os.path.join(run_dir, name))
        for name in os.listdir(run_dir)
        if name.startswith(STATE_PREFIX) and os.path.isfile(os.path.join(run_dir, name, STATE_MARKER))
    ]
    return max(complete, key=lambda entry: entry[0])[1] if complete else None


def compute_resume_position(global_step: int, batches_per_epoch: int, grad_accum: int) -> tuple[int, int, int]:
    """Where a resumed run picks up after ``global_step`` batches: ``(start_epoch, batches to skip in it, the aligned
    global_step)``. The skip is rounded down to a gradient-accumulation boundary, so the first optimizer step after the
    resume accumulates a full window; global_step moves back by as much, so those batches are trained again under the
    same per-step seeds instead of being lost."""
    per_epoch = max(batches_per_epoch, 1)
    epoch, skip = divmod(global_step, per_epoch)
    if grad_accum > 1:
        skip -= skip % grad_accum
    return epoch, skip, epoch * per_epoch + skip


# ------------------------------------------------------------------ retention


def _by_step(run_dir: str, prefix: str, suffix: str = "") -> list[str]:
    return sorted(glob.glob(os.path.join(run_dir, f"{prefix}*{suffix}")), key=lambda p: step_of(p, prefix))


def _drop_state_dir(path: str, why: str) -> None:
    try:
        shutil.rmtree(path)
        logger.info("Removed %s accelerate state dir: %s", why, path)
    except OSError as e:
        logger.warning("Failed to remove accelerate state dir %s: %s", path, e)


def manage_checkpoints(run_dir: str, keep_last_k: int) -> None:
    """Keep the ``keep_last_k`` most recent weights files and resumable states, pruned together so a kept weights file
    keeps its state. Leftovers of crashed saves (``*.safetensors.tmp``, an HSDP ``.accel_state_step_*.*``) go first and
    count for nothing."""
    for partial in glob.glob(os.path.join(run_dir, f"{WEIGHTS_PREFIX}*.safetensors.tmp")):
        os.remove(partial)
    weights = _by_step(run_dir, WEIGHTS_PREFIX, ".safetensors")
    for old in weights[: max(0, len(weights) - keep_last_k)]:
        if os.path.isfile(old):
            os.remove(old)
            logger.info("pruned %s", old)
    for partial in glob.glob(os.path.join(run_dir, f".{STATE_PREFIX}*.*")):
        shutil.rmtree(partial, ignore_errors=True)
    states = [p for p in _by_step(run_dir, STATE_PREFIX) if os.path.isdir(p)]
    for old in states[: max(0, len(states) - keep_last_k)]:
        _drop_state_dir(old, "old")


def finalize_keep_weights_only(run_dir: str, keep_last_k: int = 1) -> None:
    """A finished run: every resumable state removed, the ``keep_last_k`` most recent weights files kept. Rank 0 only;
    the caller guards."""
    for state in glob.glob(os.path.join(run_dir, f"{STATE_PREFIX}*")):
        if os.path.isdir(state):
            _drop_state_dir(state, "finished run's")
    weights = _by_step(run_dir, WEIGHTS_PREFIX, ".safetensors")
    for old in weights[: max(0, len(weights) - keep_last_k)]:
        if os.path.isfile(old):
            os.remove(old)
            logger.info("pruned %s (training finished)", old)
