"""Training loss computations and valid-sample masking for :class:`~apexio_peraction.model.PerActionCore`."""

from __future__ import annotations

import torch
from torch.profiler import record_function


def broadcast_token_mask(mask: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Expand a ``[B, T]`` or ``[B, T, D]`` mask onto ``like`` (``[B, T, D]``)."""
    mask = mask.float()
    if mask.ndim == like.ndim - 1:
        mask = mask.unsqueeze(-1)
    return mask.expand_as(like)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Per-sample masked MSE ``[B]`` times its loss weight (0 for a sample without a valid cell)."""
    err = (pred - target.float()).pow(2) * mask
    return err.sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp(min=1) * weight


def valid_samples(batch: dict) -> dict[str, torch.Tensor]:
    """Per-loss bool ``[B]`` mask of the samples that carry the target; only these enter the mean. Every key is always
    present (all False without labels) so the trainer's cross-rank count has a fixed layout.

    Prediction is conditioned on actions only, so a sample without any valid action (video) trains neither vision loss;
    intent also needs the action to supervise the Action Expert."""
    has_action = batch["action_mask"].flatten(1).any(1)
    action = has_action
    if batch.get("supervise_action") is not None:
        action = action & batch["supervise_action"].to(action.device).bool()
    vision = batch["video_mask"][:, 1:].any(1) & has_action
    if batch.get("camera_mask") is not None:
        vision = vision & batch["camera_mask"].to(vision.device).bool().any(1)
    none = torch.zeros_like(action)
    return {
        "action": action,
        "state": batch["state_future_mask"].flatten(1).any(1),
        "vision": vision,
        "intent": action & vision,
        "progress": batch["progress_valid"].to(action.device).bool() if "progress_valid" in batch else none,
    }


def valid_mean(per_sample: torch.Tensor, valid: torch.Tensor, n: torch.Tensor | None = None) -> torch.Tensor:
    """Sum over the valid units / ``n``. The trainer passes ``n`` = valid units of the whole accumulation window
    (all ranks) / (ranks * accumulation steps), so the rank- and step-averaged gradient is the mean over every valid
    unit of the window and target-free samples do not dilute it; without ``n``, the local valid count."""
    if n is None:
        n = valid.sum().clamp(min=1)
    return torch.where(valid, per_sample, 0.0).sum() / n


def vision_mse(
    pred: list[torch.Tensor],
    noise: list[torch.Tensor],
    units: list[torch.Tensor],
    cam: torch.Tensor,
    cam_w: list,
    vmask: torch.Tensor,
    *,
    num_cameras: int,
    num_frames: int,
) -> torch.Tensor:
    """Per-sample ``[B]`` future-frame flow / residual loss: per frame, the MSE over present cameras
    (``cam [B, n_cam]``; weighted by ``cam_w``), averaged over valid future frames (``vmask [B, T - 1]``)."""
    frame_mse = []
    for f in range(num_frames - 1):
        idx = range(f * num_cameras, (f + 1) * num_cameras)
        err = sum(
            cam[:, i % num_cameras] * cam_w[i % num_cameras] * (pred[i] - (noise[i] - units[i])).pow(2).sum(dim=(1, 2))
            for i in idx
        )
        frame_mse.append(err / sum(cam[:, i % num_cameras] * units[i][0].numel() for i in idx).clamp(min=1))
    return (torch.stack(frame_mse, dim=1) * vmask).sum(1) / vmask.sum(1).clamp(min=1)


def compute_training_losses(model, batch: dict, *, loss_norm: dict | None = None) -> dict[str, torch.Tensor]:
    """Compute PerAction flow-matching, intent-residual, and readout losses for one training batch."""
    images = batch["images"]
    B, device = images.shape[0], images.device
    if not model._stats_checked:  # once: NaN stats mean neither target_stats nor a checkpoint set them
        if not bool(torch.isfinite(model.target_var).all()):
            raise RuntimeError(f"target stats missing: no {model.cfg.vision.target_stats!r}, no checkpoint")
        model._stats_checked = True
    with record_function("apexio/cognition_sys1"):
        goal_tokens = model.encode_cognition_sys1(
            batch.get("cognition_sys1_images"), batch["instruction"], enc=batch.get("cognition_sys1_inputs")
        )
    with record_function("apexio/vision"):
        ctx_layers, target = model._encode_vision(images)

    ids_a = torch.randint(0, model.scheduler.num_train_timesteps, (B,), device=device)
    sig_a, t_a, w_a = model.scheduler.lookup(ids_a, device)
    noise = model._prediction_noise(B, device)
    (sig_d, t_w, w_d), (sig_s, _, w_s) = noise["vision"], noise["state"]
    n_cam = len(model.merged)
    sa, ss, sd = sig_a.view(B, 1, 1), sig_s.view(B, 1, 1), sig_d.view(B, 1, 1)
    action = batch["action"].float()
    noise_a = torch.randn_like(action)
    state_future = batch["state_future"].float()
    noise_s = torch.randn_like(state_future)
    units = model._target_units(target)
    noise_v = [torch.randn_like(u) for u in units]
    current = model.current_units(target)

    pred = model.predict_full(
        batch,
        goal_tokens,
        ctx_layers,
        (1 - sa) * action + sa * noise_a,
        t_a,
        (1 - ss) * state_future + ss * noise_s,
        [(1 - sd) * u + sd * n for u, n in zip(units, noise_v)],
        t_w,
        current_units=current,
    )

    # action / state: masked MSE against noise - x0, BSMNTW-weighted per sample
    a_mask = batch["action_mask"].float()
    if batch.get("supervise_action") is not None:
        a_mask = a_mask * batch["supervise_action"].to(a_mask.device).float().view(-1, 1, 1)
    valid, norm = valid_samples(batch), loss_norm or {}
    loss_a = masked_mse(pred["action"], noise_a - action, a_mask, w_a)
    loss_a = valid_mean(loss_a, valid["action"], norm.get("action"))
    s_mask = broadcast_token_mask(batch["state_future_mask"], state_future)
    loss_s = masked_mse(pred["state"], noise_s - state_future, s_mask, w_s)
    loss_s = valid_mean(loss_s, valid["state"], norm.get("state"))

    # Prediction visual flow loss (V_tgt) and QueryDecoder residual MSE loss (intent queries)
    cam = batch.get("camera_mask")
    cam = torch.ones(B, n_cam, device=device) if cam is None else cam.to(device).float()
    vmask = batch["video_mask"][:, 1:].float()
    loss_v = vision_mse(
        pred["vision"],
        noise_v,
        units,
        cam,
        [w_d] * n_cam,
        vmask,
        num_cameras=n_cam,
        num_frames=model.num_frames,
    )
    loss_v = valid_mean(loss_v, valid["vision"], norm.get("vision"))

    lc = model.cfg.loss
    total = lc.action * loss_a + (lc.state * loss_s + lc.vision * loss_v)
    out = {"loss_state": loss_s.detach(), "loss_vision": loss_v.detach()}
    # Log the weighted action term and the combined weighted prediction branch loss (L_state + L_vis)
    out["loss_action"] = lc.action * loss_a.detach()
    out["loss_pred"] = lc.state * out["loss_state"] + lc.vision * out["loss_vision"]
    # Intent queries: residual target v_{t+H} - v_t
    current_all = current * (model.num_frames - 1)  # _target_units order: (frame, camera)
    loss_int = vision_mse(
        pred["intent"],
        units,
        current_all,
        cam,
        [1.0] * n_cam,
        vmask,
        num_cameras=n_cam,
        num_frames=model.num_frames,
    )
    loss_int = valid_mean(loss_int, valid["intent"], norm.get("intent"))
    total = total + lc.intent * loss_int
    out["loss_intent"] = loss_int.detach()
    r_losses = model.readout.losses(pred["readout"], batch, norm)
    warmup = model.cfg.readout.warmup_steps
    ramp = min(1.0, model.train_step / warmup) if warmup > 0 else 1.0
    total = total + model.readout.weighted(r_losses, ramp)
    out.update({k: v.detach() for k, v in r_losses.items()})
    out["loss"] = total
    return out
