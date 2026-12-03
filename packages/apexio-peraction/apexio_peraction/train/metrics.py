"""Training metrics reduction, parameter reporting, SwanLab initialization, and debug CSV logging."""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_STEP_METRICS = ("loss_total", "loss_pred", "loss_action", "grad_norm")


def log_parameter_counts(model, *, is_main: bool) -> None:
    """``PerActionCore.parameter_report`` on rank 0, printed: Hydra's logging setup would filter a log record, and
    the gate holds whatever the launcher does with the other ranks' stdout."""
    if not is_main:
        return
    rule = "=" * 60
    lines = [rule, "Parameter counts"]
    lines += [f"  {name:<30}: {millions:7.1f}M" for name, millions in model.parameter_report().items()]
    print("\n".join([*lines, rule]), flush=True)


def init_swanlab(cfg, run_dir: str | None = None):
    """Init a swanlab run from cfg.project.swanlab. Returns the run or None.

    The run id is kept in ``<run_dir>/swanlab_run_id``: a resume reuses the run dir, so a restarted job keeps
    logging to the same experiment instead of opening a new one. ``SWANLAB_RUN_ID`` in the environment still wins.
    """
    swanlab_cfg = cfg.project.get("swanlab", None)
    if swanlab_cfg is None:
        return None
    project = getattr(swanlab_cfg, "project", None)
    if not project:
        return None
    try:
        import swanlab
    except ImportError:
        logger.warning("swanlab not installed, skipping swanlab logging")
        return None

    run_name = getattr(swanlab_cfg, "run_name", None)
    workspace = getattr(swanlab_cfg, "workspace", None)
    from omegaconf import OmegaConf

    id_file = os.path.join(run_dir, "swanlab_run_id") if run_dir else None
    run_id = os.environ.get("SWANLAB_RUN_ID") or None
    if not run_id and id_file and os.path.isfile(id_file):
        with open(id_file, encoding="utf-8") as f:
            run_id = f.read().strip() or None
    run = swanlab.init(
        project=project,
        name=run_name,
        workspace=workspace,
        config=OmegaConf.to_container(cfg, resolve=True),
        resume="allow",
        id=run_id,
        reinit=True,
    )
    if id_file and run_id != run.id:
        with open(id_file, "w", encoding="utf-8") as f:
            f.write(run.id)
    logger.info("swanlab initialized: %s/%s (id=%s%s)", project, run.name, run.id, ", resumed" if run_id else "")
    return run


def _number(value) -> float:
    return value.item() if isinstance(value, torch.Tensor) else float(value)


def reduce_step_metrics(accelerator, losses: dict, grad_norm) -> dict:
    """The step's total / prediction / action loss and gradient norm as floats, the mean over ranks when there are
    several (one gather of a 4-vector)."""
    total = losses["total"]
    row = [total.detach().float().item(), _number(losses["pred"]), _number(losses["action"]), grad_norm.item()]
    if accelerator is not None and accelerator.num_processes > 1:
        local = torch.tensor(row, device=total.device, dtype=torch.float32).reshape(1, -1)
        row = accelerator.gather(local).mean(dim=0).tolist()
    return dict(zip(_STEP_METRICS, row))


def write_debug_loss_row(run_dir, *, labels, metrics, global_step, opt_step, epoch, lr, steps_per_sec) -> None:
    """One row of ``debug_loss_history.csv`` (debug runs), the header first when the file is new. ``labels``: the
    extra loss columns, ``[(column name, metrics key)]``."""
    path = os.path.join(run_dir, "debug_loss_history.csv")
    columns = [
        "step",
        "opt_step",
        "epoch",
        "loss",
        "loss_pred",
        *(f"loss_{name}" for name, _ in labels),
        "grad_norm",
        "lr",
        "steps_per_sec",
    ]
    numbers = [
        metrics["loss_total"],
        metrics["loss_pred"],
        *(metrics[key] for _, key in labels),
        metrics["grad_norm"],
        lr,
        steps_per_sec,
    ]
    row = [str(global_step), str(opt_step), str(epoch), *(f"{v:.10g}" for v in numbers)]
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(",".join(columns) + "\n")
        f.write(",".join(row) + "\n")
