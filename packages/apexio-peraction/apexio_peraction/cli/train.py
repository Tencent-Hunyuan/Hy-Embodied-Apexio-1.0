"""``apexio-peraction train``: post-training under torchrun, one process per GPU."""

from __future__ import annotations

import faulthandler
import logging
import os
import sys
import traceback
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf


def _report_uncaught(exc_type, exc, tb) -> None:
    rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "?"
    sys.stderr.write(f"\n[rank {rank}] uncaught {exc_type.__name__}:\n")
    sys.stderr.write("".join(traceback.format_exception(exc_type, exc, tb)))
    for stream in (sys.stderr, sys.stdout):
        stream.flush()


PROJECT_ROOT = Path(__file__).resolve().parent.parent

_STARTUP_PROBES = ("gcc -pthread ", "NCCL version ")


def _keep_record(record: logging.LogRecord) -> bool:
    return record.name != "root" or not record.getMessage().startswith(_STARTUP_PROBES)


def _configure_rank_logging(local_rank: int) -> None:
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        handler.addFilter(_keep_record)
    if local_rank != 0:
        root_logger.setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


def _build_accelerator(cfg: DictConfig):
    import accelerate

    t = cfg.training
    grad_accum = int(t.gradient_accumulation_steps)
    max_grad_norm = getattr(t, "max_grad_norm", None)
    mixed_precision = str(t.mixed_precision)
    if os.environ.get("LOCAL_RANK", "0") == "0":
        logger.info("mixed_precision = %s (from cfg.training.mixed_precision)", mixed_precision)

    if str(t.get("distributed", "deepspeed")) == "hsdp_zero2":
        return accelerate.Accelerator(gradient_accumulation_steps=grad_accum, mixed_precision="no")

    plugin = accelerate.DeepSpeedPlugin(
        zero_stage=int(t.zero_stage),
        gradient_accumulation_steps=grad_accum,
        gradient_clipping=float(max_grad_norm) if max_grad_norm else 0.0,
        offload_optimizer_device=str(t.offload_optimizer_device),
    )

    return accelerate.Accelerator(
        gradient_accumulation_steps=grad_accum,
        deepspeed_plugin=plugin,
        mixed_precision=mixed_precision,
    )


def check_image_size(cfg) -> None:
    """Verify the dataset frame size matches ``model.vision``."""
    vis, data_cfg = cfg.model.vision, cfg.data
    have = (int(data_cfg.get("image_height", 192)), int(data_cfg.get("image_width", 256)))
    if have != (int(vis.image_height), int(vis.image_width)):
        raise ValueError(
            f"data image {have[0]}x{have[1]} != model.vision {vis.image_height}x{vis.image_width}: set both"
        )


def _run_training(cfg: DictConfig) -> None:
    if OmegaConf.is_missing(cfg.model, "backbone"):
        raise SystemExit(
            "no model picked: post-training builds the pretrained directory's model, "
            "--config-dir <pretrained directory> model=<name> (configs/model/base.yaml)"
        )
    from apexio_peraction.data.embodiment import load_embodiment
    from apexio_peraction.data.lerobot import LeRobotDataset
    from apexio_peraction.train.seeding import seed_everything
    from apexio_peraction.train.trainer import Trainer

    project_seed = OmegaConf.select(cfg, "project.seed", default=None)
    if project_seed is not None:
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
        seed_everything(int(project_seed), rank=rank)

    accelerator = _build_accelerator(cfg)

    embodiment = load_embodiment(cfg.embodiment)
    embodiment.apply_to_model(cfg.model)
    check_image_size(cfg)
    dataset = LeRobotDataset.from_config(cfg.data, embodiment, split="train")

    trainer = Trainer(cfg, accelerator=accelerator, dataset=dataset)
    trainer.train()


@hydra.main(version_base=None, config_path=str(PROJECT_ROOT / "configs"), config_name="train")
def main(cfg: DictConfig) -> None:
    faulthandler.enable(file=sys.stderr, all_threads=True)
    sys.excepthook = _report_uncaught
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    _configure_rank_logging(local_rank)

    if local_rank == 0:
        logger.info("%s\nPerAction post-training\n%s\n%s\n%s", "=" * 60, "=" * 60, OmegaConf.to_yaml(cfg), "=" * 60)

    try:
        _run_training(cfg)
    except BaseException:
        rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "?"))
        sys.stderr.write(f"\n===== RANK {rank} EXCEPTION (pre-destroy) =====\n")
        sys.stderr.write(traceback.format_exc())
        sys.stderr.flush()
        sys.stdout.flush()
        raise
    finally:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":  # pragma: no cover
    main()
