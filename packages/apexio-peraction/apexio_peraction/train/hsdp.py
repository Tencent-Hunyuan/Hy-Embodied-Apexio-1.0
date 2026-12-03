"""Intra-node ZeRO-2 via FSDP2 HSDP (``training.distributed: hsdp_zero2``).

Parameters, gradients and optimizer state are sharded across the GPUs of one node and replicated
across nodes (2-D mesh ``(replicate=num_nodes, shard=gpus_per_node)``). ``reshard_after_forward=False``
keeps the unsharded parameters from forward through backward, i.e. ZeRO-2 semantics: one intra-node
all-gather per step, a reduce-scatter in backward and a cross-node all-reduce of the gradient shards.

``PerActionCore`` is the root; it provides ``fsdp_units()`` (modules sharded as their own groups) and
``fsdp_ignored_params()`` (frozen pretrained weights kept as plain replicated tensors), and routes
every entry point through ``forward`` so the FSDP unshard hooks fire.
"""

from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def build_hsdp_mesh(shard_size: int | None = None):
    from torch.distributed.device_mesh import init_device_mesh

    world = dist.get_world_size()
    shard = int(shard_size or os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
    if world % shard:
        raise ValueError(f"world size {world} is not a multiple of the shard size {shard}")
    return init_device_mesh("cuda", (world // shard, shard), mesh_dim_names=("replicate", "shard"))


def apply_hsdp(architecture, mesh, *, param_dtype=torch.bfloat16, reduce_dtype=torch.float32):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    unit_mp = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype)
    # The root receives raw samples (float targets / proprio): never down-cast them.
    root_mp = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=False)
    units = architecture.fsdp_units()
    for unit in units:
        fully_shard(unit, mesh=mesh, reshard_after_forward=False, mp_policy=unit_mp)
    ignored = architecture.fsdp_ignored_params()
    fully_shard(architecture, mesh=mesh, reshard_after_forward=False, mp_policy=root_mp, ignored_params=ignored)
    architecture._hsdp = True
    architecture._hsdp_mesh = mesh
    n_ignored = sum(p.numel() for p in ignored) / 1e6
    logger.info(
        "[hsdp] mesh=%s units=%d ignored(frozen, replicated)=%.1fM params", tuple(mesh.shape), len(units), n_ignored
    )
    return architecture


def is_hsdp(module) -> bool:
    return bool(getattr(module, "_hsdp", False))


def reshard_all(module) -> None:
    """Free unsharded parameters left behind by forward-only calls (e.g. evaluation)."""
    from torch.distributed.fsdp import FSDPModule

    for m in module.modules():
        if isinstance(m, FSDPModule):
            m.reshard()


@contextmanager
def unsharded_for_eval(module):
    """Unshard root FSDP2 parameters around non-``forward`` eval methods, then reshard all FSDP units."""
    if is_hsdp(module):
        from torch.distributed.fsdp import FSDPModule

        if isinstance(module, FSDPModule):
            module.unshard()
    try:
        yield
    finally:
        if is_hsdp(module):
            reshard_all(module)


_PART_INDEX: dict = {}


def _part_index(params, groups, part_of, device) -> dict:
    """Per dtype group, the device tensor of ``1 + part`` per gradient; built once per parameter set (a fresh
    host->device copy every step would synchronize the stream before the optimizer is queued)."""
    key = (tuple(id(p) for p in params), str(device))
    if key not in _PART_INDEX:
        _PART_INDEX.clear()
        _PART_INDEX[key] = {dtype: torch.tensor([1 + part_of[id(params[i])] for i in sel], device=device)
                            for dtype, sel in groups.items()}  # fmt: skip
    return _PART_INDEX[key]


@torch.no_grad()
def clip_grad_norm_(parameters, max_norm: float, mesh, part_of: dict | None = None, n_parts: int = 0):
    """Global L2 grad-norm clip for HSDP-sharded gradients (identical across the replicate dim).

    With ``part_of`` (``id(param) -> part index``) also returns the per-part norms ``[n_parts]``, taken from the same
    per-gradient norms and the same all-reduce: ``(total, parts)`` with sum(parts**2) == total**2.
    """
    from torch.distributed.tensor import DTensor

    params = [p for p in parameters if p.grad is not None]
    local_grads = [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params)]
    device = local_grads[0].device if local_grads else torch.device("cuda", torch.cuda.current_device())
    local = torch.zeros(1 + (n_parts if part_of is not None else 0), device=device, dtype=torch.float32)
    groups: dict[torch.dtype, list[int]] = {}
    for i, g in enumerate(local_grads):
        groups.setdefault(g.dtype, []).append(i)
    index = _part_index(params, groups, part_of, device) if part_of is not None else None
    # foreach kernels: one launch per dtype group instead of ~4 per gradient
    for dtype, sel in groups.items():
        sq = torch.stack(torch._foreach_norm([local_grads[i] for i in sel], 2.0, dtype=torch.float32)).pow(2)
        local[0] += sq.sum()
        if index is not None:
            local.index_add_(0, index[dtype], sq)
    dist.all_reduce(local, group=mesh.get_group("shard"))
    total = local[0].sqrt()
    if max_norm and math.isfinite(float(max_norm)):
        coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
        for dtype in {g.dtype for g in local_grads}:
            torch._foreach_mul_([g for g in local_grads if g.dtype == dtype], coef.to(dtype))
    return total if part_of is None else (total, local[1:].sqrt())


class LocalShardAdamW(torch.optim.AdamW):
    """Fused AdamW whose update runs on the local shards of DTensor params; state and checkpoints stay DTensor.

    On torch 2.10 / CUDA every optimizer op dispatched through DTensor (fused or foreach) leaves its argument
    schema alive in C++: the heap a full GC traverses grows ~4 s per 1000 steps, and fused also leaks ~1 GB host
    RAM per 1000 steps per rank. AdamW is elementwise and HSDP grads are identical across replicas, so updating
    the local shards is the same math as the DTensor path, minus the dispatch. Build with ``fused=True`` so a
    checkpoint load keeps ``step`` on the device like the fused optimizer the runs were started with.
    """

    @torch.no_grad()
    def step(self, closure=None):
        from torch.distributed.tensor import DTensor

        def local(t):
            return t.to_local() if isinstance(t, DTensor) else t

        loss = None if closure is None else torch.enable_grad()(closure)()
        for group in self.param_groups:
            if group["amsgrad"] or group["maximize"]:
                raise ValueError("LocalShardAdamW supports neither amsgrad nor maximize")
            by_kind: dict = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                lp = local(p)
                lists = by_kind.setdefault((lp.device, lp.dtype), ([], [], [], [], []))
                for out, t in zip(lists, (lp, local(p.grad), local(state["exp_avg"]), local(state["exp_avg_sq"]),
                                          state["step"])):  # fmt: skip
                    out.append(t)
            beta1, beta2 = group["betas"]
            for params, grads, exp_avgs, exp_avg_sqs, steps in by_kind.values():
                torch._foreach_add_(steps, 1)
                torch._fused_adamw_(params, grads, exp_avgs, exp_avg_sqs, [], steps, amsgrad=False, lr=group["lr"],
                                    beta1=beta1, beta2=beta2, weight_decay=group["weight_decay"], eps=group["eps"],
                                    maximize=False, grad_scale=None, found_inf=None)  # fmt: skip
        return loss


def full_state_dict(module) -> dict:
    """Collective: full (unsharded) state dict on rank 0 (CPU), empty dict elsewhere."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    return get_model_state_dict(module, options=StateDictOptions(full_state_dict=True, cpu_offload=True))


def check_replicas_identical(module, *, num_params: int = 8) -> None:
    """Raise if freshly built (pre-shard) weights differ across ranks (sharding assumes identical init)."""
    params = [p for p in module.parameters() if p.requires_grad][
        :: max(1, sum(1 for _ in module.parameters()) // num_params)
    ]
    probe = torch.stack([p.detach().float().sum() for p in params[:num_params]]).to("cuda")
    gathered = [torch.zeros_like(probe) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, probe)
    ref = gathered[0]
    bad = [r for r, g in enumerate(gathered) if not torch.allclose(g, ref)]
    if bad:
        raise RuntimeError(f"[hsdp] initial weights differ on ranks {bad}; seed model init identically on all ranks")


def _checkpoint_state(architecture, optimizer):
    from torch.distributed.checkpoint.state_dict import get_state_dict

    optimizer = getattr(optimizer, "optimizer", optimizer)
    model_state, optim_state = get_state_dict(architecture, optimizer)
    ignored = architecture.fsdp_ignored_params() if hasattr(architecture, "fsdp_ignored_params") else set()
    excluded = {name for name, param in architecture.named_parameters() if param in ignored}
    return {"model": {k: v for k, v in model_state.items() if k not in excluded}, "optim": optim_state}


_DCP_GROUP = None


def _dcp_group():
    # DCP gathers its save plan to rank 0 point-to-point; on NCCL that lazily opens new IB queue pairs
    # mid-training (ibv_create_qp / pinned host alloc failures), so coordinate over gloo instead.
    global _DCP_GROUP
    if _DCP_GROUP is None:
        _DCP_GROUP = dist.new_group(backend="gloo")
    return _DCP_GROUP


def resume_position(meta, batches_per_epoch, grad_accum):
    """Resolve an update-boundary checkpoint without rounding away consumed batches."""
    if batches_per_epoch <= 0 or grad_accum <= 0:
        raise ValueError("HSDP resume requires a nonempty dataloader and positive accumulation")
    if "batch_in_epoch" not in meta:
        if grad_accum != 1:
            raise ValueError("Accumulated HSDP checkpoints require an explicit data cursor")
        return divmod(int(meta["global_step"]), batches_per_epoch)
    if meta.get("batches_per_epoch") != batches_per_epoch:
        raise ValueError("HSDP resume requires unchanged dataloader length")
    epoch, batch = int(meta["epoch"]), int(meta["batch_in_epoch"])
    if (
        epoch < 0
        or not 0 <= batch <= batches_per_epoch
        or (batch != batches_per_epoch and batch % grad_accum)
        or meta.get("accumulation_boundary") is not True
    ):
        raise ValueError("HSDP checkpoint is not at an optimizer update boundary")
    return (epoch + 1, 0) if batch == batches_per_epoch else (epoch, batch)


def save_training_state(
    accelerator,
    architecture,
    optimizer,
    scheduler,
    run_dir,
    global_step,
    opt_step,
    epoch,
    *,
    batch_size,
    grad_accum,
    batch_in_epoch=None,
    batches_per_epoch=None,
):
    """HSDP-only checkpoint: DCP weights/optimizer plus per-rank scheduler and process RNG.

    Frozen pretrained modules are rebuilt from their original paths. DataLoader workers are not
    snapshotted. The completion marker is published only after every rank has finished writing.
    """
    import json
    import random
    import uuid

    import numpy as np
    import torch.distributed.checkpoint as dcp

    if not accelerator.sync_gradients:
        raise ValueError("HSDP state must be saved after an optimizer update")
    meta = {
        "format": "hsdp_dcp_v1",
        "global_step": global_step,
        "opt_step": opt_step,
        "epoch": epoch,
        "world_size": dist.get_world_size(),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
    }
    if batch_in_epoch is not None:
        meta.update(batch_in_epoch=batch_in_epoch, batches_per_epoch=batches_per_epoch, accumulation_boundary=True)
    if grad_accum != 1 or batch_in_epoch is not None:
        if batches_per_epoch is None:
            raise ValueError("Accumulated HSDP checkpoints require the dataloader length")
        resume_position(meta, batches_per_epoch, grad_accum)
    name = f"accel_state_step_{global_step}"
    token = [uuid.uuid4().hex if accelerator.is_main_process else None]
    dist.broadcast_object_list(token, src=0)
    temporary = os.path.join(run_dir, f".{name}.{token[0]}")
    destination = os.path.join(run_dir, name)
    if os.path.exists(destination):
        raise FileExistsError(f"Refusing to overwrite checkpoint {destination}")
    dcp.save(_checkpoint_state(architecture, optimizer), checkpoint_id=temporary, process_group=_dcp_group())
    raw_scheduler = getattr(scheduler, "scheduler", scheduler)
    torch.save(
        {
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scheduler_type": type(raw_scheduler).__name__,
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
            "python": random.getstate(),
            "numpy": np.random.get_state(),
        },
        os.path.join(temporary, f"runtime_rank{dist.get_rank()}.pt"),
    )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        with open(os.path.join(temporary, "trainer_state.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.rename(temporary, destination)
        logger.info("[hsdp] saved training state: %s", destination)
    accelerator.wait_for_everyone()


def load_training_state(
    architecture, optimizer, scheduler, state_dir, *, batch_size, grad_accum, batches_per_epoch=None
):
    """Resume an unchanged training layout; use weights-only initialization for a new training plan."""
    import json
    import random

    import numpy as np
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_state_dict

    with open(os.path.join(state_dir, "trainer_state.json"), encoding="utf-8") as f:
        meta = json.load(f)
    expected = {
        "format": "hsdp_dcp_v1",
        "world_size": dist.get_world_size(),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
    }
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(
            "HSDP resume requires the saved world size/batch/accumulation and hsdp_dcp_v1 format; "
            "use init_weights_path + start_step for weights-only migration"
        )
    if batches_per_epoch is not None or grad_accum != 1:
        if batches_per_epoch is None:
            raise ValueError("Accumulated HSDP resume requires the dataloader length")
        resume_position(meta, batches_per_epoch, grad_accum)
    # These files are produced locally alongside the DCP checkpoint and contain NumPy RNG objects.
    runtime = torch.load(
        os.path.join(state_dir, f"runtime_rank{dist.get_rank()}.pt"), map_location="cpu", weights_only=False
    )
    scheduler_type = type(getattr(scheduler, "scheduler", scheduler)).__name__
    if runtime["scheduler_type"] != scheduler_type:
        raise ValueError("Scheduler type changed since checkpoint; use the original training configuration")
    optimizer = getattr(optimizer, "optimizer", optimizer)
    state = _checkpoint_state(architecture, optimizer)
    # get_state_dict gives a fresh optimizer AdamW state for every trainable param, but a param that never got a
    # gradient (e.g. Cognition-Sys1's unused final norm) had none when the checkpoint was saved: don't ask DCP for it.
    saved = dcp.FileSystemReader(state_dir).read_metadata().state_dict_metadata
    optim_state = state["optim"]["state"]
    unsaved = [fqn for fqn, s in optim_state.items() if any(f"optim.state.{fqn}.{k}" not in saved for k in s)]
    if unsaved:
        logger.warning("[hsdp] no optimizer state saved for %d param(s), keeping them fresh: %s", len(unsaved), unsaved)
        for fqn in unsaved:
            del optim_state[fqn]
    dcp.load(state, checkpoint_id=state_dir, process_group=_dcp_group())
    set_state_dict(
        architecture,
        optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optim"],
        options=StateDictOptions(strict=False),
    )
    optimizer.zero_grad(set_to_none=True)
    if scheduler is not None:
        scheduler.load_state_dict(runtime["scheduler"])
    torch.set_rng_state(runtime["torch"])
    torch.cuda.set_rng_state(runtime["cuda"])
    random.setstate(runtime["python"])
    np.random.set_state(runtime["numpy"])
    return meta
