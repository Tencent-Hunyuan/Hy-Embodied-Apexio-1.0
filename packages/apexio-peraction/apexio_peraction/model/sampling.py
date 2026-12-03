"""Stage 1 (action chunk) and Stage 2 (consequence prediction) sampling routines for ``PerActionCore``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

__all__ = [
    "PredictionOutput",
    "PrefixAux",
    "SampleOutput",
    "action_velocity",
    "prediction_attention",
    "prediction_attn_mask",
    "prediction_forward",
    "prefix_forward",
    "rollout_prediction",
    "sample_actions",
    "sample_actions_with_aux",
    "sample_prediction",
]


@dataclass(frozen=True)
class PrefixAux:
    """Cloned Stage 1 prefix artefacts handed to Stage 2 consequence prediction and deploy aux payloads."""

    readout: dict[str, torch.Tensor]
    ctx: list[torch.Tensor]
    intent: torch.Tensor | None
    perception_kv: list[tuple[torch.Tensor, torch.Tensor]]
    perception_key_mask: torch.Tensor | None


@dataclass(frozen=True)
class SampleOutput:
    """Typed return value of :meth:`PerActionCore.sample_with_aux`."""

    actions: torch.Tensor
    aux: PrefixAux


class PredictionOutput(NamedTuple):
    """Stage 2 consequence prediction ``(state [B, Ha, S], vision units)`` (unpackable as a 2-tuple)."""

    state: torch.Tensor
    vision: list[torch.Tensor]


def prefix_forward(model, batch: dict, goal_tokens: torch.Tensor, return_aux: bool = False):
    """Run the prefix ``[V_ctx | S_ctx | G_t | R | Q]`` -> per-layer K/V caches and readout predictions."""
    images = batch["images"][:, :, :1]
    B, device = images.shape[0], images.device
    with model._span("vision"):
        ctx_layers, _ = model._encode_vision(
            images, targets=False
        )  # deploy path: the frozen target pass stays out of it
    with model._span("context_tokens"):
        x = model._context_tokens(ctx_layers, batch["state"], goal_tokens)
        layout, mask, rope = model._static("prefix", device)
        keys = model._camera_keys(batch, layout, device)
        mask = model._with_camera_keys(mask, keys, layout)
        conds = {"clean": model._time(torch.zeros(B, device=device))}
    caches = []
    with model._span("layers"):
        for layer in model.layers:
            x, kv = layer(x, mode="prefix", layout=layout, conds=conds, rope=rope, attn_mask=mask)
            caches.append((kv, keys))
    if model.readout.num_tokens:
        with model._span("readout"):
            blk = layout.block("readout")
            readout = model.readout.heads(x[:, blk.start : blk.end])
    else:
        readout = {}
    if not return_aux:
        return caches, readout
    blk = layout.block("intent_queries")
    return caches, readout, ctx_layers, x[:, blk.start : blk.end]


def action_velocity(model, x_t, t, caches, layout, rope, probe: list | None = None):
    """Single Action Expert velocity evaluation against cached prefix K/V."""
    H = model.cfg.layout.action_horizon
    conds = {"a": model._time(t)}
    h = model.action_in(x_t.to(model._dtype())) + model._block("a_tgt")
    # A bound function, not the list: FSDP2's forward-input cast rebuilds list kwargs, losing the appends.
    record = None if probe is None else (lambda a: probe.append(a[:, :H]))
    keys = caches[0][1]  # the prefix's absent-camera keys (None: all present); query rows stay visible
    if keys is not None:
        keys = torch.cat([keys, keys.new_ones(*keys.shape[:3], h.shape[1])], dim=-1)
    for layer, (kv, _) in zip(model.layers, caches):
        h = layer(h, mode="query", layout=layout, conds=conds, rope=rope, attn_mask=keys, prefix_kv=kv, probe=record)
    return model.action_out(model.final_action(h[:, :H], conds["a"])).float()


def prediction_forward(model, action_clean, x_s, xs, t_pred, perc_kv, attn_mask):
    """Stage 2 Prediction Expert velocity forward reusing Stage 1 Perception Expert per-layer K/V caches."""
    dtype = model._dtype()
    B, device = action_clean.shape[0], action_clean.device
    layout, _, rope = model._static("prediction", device)
    conds = {
        "clean": model._time(torch.zeros(B, device=device)),
        "w": model._time(t_pred),
    }
    h = torch.cat(
        [
            model.action_cond_in(action_clean.to(dtype)) + model._block("a_cond"),
            model.state_tgt_in(x_s.to(dtype)) + model._block("s_tgt"),
            model._unit_tokens(xs, model.tgt_in, model.tgt_in_merge) + model._block("v_tgt"),
        ],
        dim=1,
    )
    for layer, kv in zip(model.layers, perc_kv):
        h = layer(h, mode="query", layout=layout, conds=conds, rope=rope, attn_mask=attn_mask, prefix_kv=kv)
    s_blk, v_blk = layout.block("s_tgt"), layout.block("v_tgt")
    H = model.cfg.layout.action_horizon
    h_p = model.final_prediction(h[:, s_blk.start : v_blk.end], conds["w"])
    return model.state_out(h_p[:, :H]).float(), model._unit_heads(
        h_p[:, H:], xs, model.vision_out, model.vision_out_merge
    )


def prediction_attn_mask(model, device: torch.device, perception_key_mask: torch.Tensor | None, batch: dict | None):
    layout, base_mask, _ = model._static("prediction", device)
    if perception_key_mask is None and (batch is None or batch.get("camera_mask") is None):
        return base_mask
    pred_keys = model._camera_keys(batch, layout, device) if batch is not None else None
    if perception_key_mask is None and pred_keys is None:
        return base_mask
    B = perception_key_mask.shape[0] if perception_key_mask is not None else pred_keys.shape[0]
    p_k = (
        perception_key_mask
        if perception_key_mask is not None
        else torch.ones(B, 1, 1, model.perc_len, dtype=torch.bool, device=device)
    )
    w_k = pred_keys if pred_keys is not None else torch.ones(B, 1, 1, layout.length, dtype=torch.bool, device=device)
    return base_mask & torch.cat([p_k, w_k], dim=-1)


@torch.no_grad()
def sample_actions(
    model,
    batch: dict,
    *,
    num_steps: int | None = None,
    noise: torch.Tensor | None = None,
    cognition_sys1: torch.Tensor | None = None,
    probe: list | None = None,
) -> torch.Tensor:
    """Normalised action chunk ``[B, Ha, A]`` via ``num_steps`` Euler steps (Stage 1: Perception + Action)."""
    lay = model.cfg.layout
    num_steps = int(num_steps or model.cfg.flow.num_denoise_steps)
    B, device = batch["images"].shape[0], batch["images"].device
    if cognition_sys1 is None:
        with model._span("cognition_sys1"):
            cognition_sys1 = model.encode_cognition_sys1(
                batch.get("cognition_sys1_images"), batch["instruction"], enc=batch.get("cognition_sys1_inputs")
            )
    with model._span("prefix"):
        caches, _readout = model.build_prefix(batch, cognition_sys1)
    x = (
        noise.to(device).float()
        if noise is not None
        else torch.randn(B, lay.action_horizon, lay.action_dim, device=device)
    )
    sigmas = model.scheduler.inference_sigmas(num_steps)
    with model._span("denoise"):
        for i in range(num_steps):
            with model._span("step"):
                x = x + (sigmas[i + 1] - sigmas[i]) * model.denoise_step(x, sigmas[i], caches, probe)
    return x


@torch.no_grad()
def sample_actions_with_aux(
    model,
    batch: dict,
    *,
    num_steps: int | None = None,
    noise: torch.Tensor | None = None,
    cognition_sys1: torch.Tensor | None = None,
    probe: list | None = None,
) -> SampleOutput:
    """Normalised action chunk plus cloned Stage 1 prefix artefacts for deploy aux and Stage 2 prediction."""
    lay = model.cfg.layout
    num_steps = int(num_steps or model.cfg.flow.num_denoise_steps)
    B, device = batch["images"].shape[0], batch["images"].device
    if cognition_sys1 is None:
        with model._span("cognition_sys1"):
            cognition_sys1 = model.encode_cognition_sys1(
                batch.get("cognition_sys1_images"), batch["instruction"], enc=batch.get("cognition_sys1_inputs")
            )
    with model._span("prefix"):
        caches, readout, ctx, intent = model.build_prefix(batch, cognition_sys1, return_aux=True)
        aux = PrefixAux(
            readout={} if readout is None else {k: v.clone() for k, v in readout.items()},
            ctx=[c.clone() for c in ctx],
            intent=None if intent is None else intent.clone(),
            perception_kv=model.extract_perception_kv(caches),
            perception_key_mask=caches[0][1][:, :, :, : model.perc_len].clone() if caches[0][1] is not None else None,
        )
    x = (
        noise.to(device).float()
        if noise is not None
        else torch.randn(B, lay.action_horizon, lay.action_dim, device=device)
    )
    sigmas = model.scheduler.inference_sigmas(num_steps)
    with model._span("denoise"):
        for i in range(num_steps):
            with model._span("step"):
                x = x + (sigmas[i + 1] - sigmas[i]) * model.denoise_step(x, sigmas[i], caches, probe)
    return SampleOutput(actions=x, aux=aux)


@torch.no_grad()
def rollout_prediction(
    model,
    action: torch.Tensor,
    perc_kv: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    num_steps: int | None = None,
    seed: int = 0,
    perception_key_mask: torch.Tensor | None = None,
    batch: dict | None = None,
):
    """Stage 2 consequence rollout reusing Stage 1 Perception K/V -> ``(future state [B, Ha, S], future units)``."""
    num_steps = int(num_steps or model.cfg.flow.num_denoise_steps)
    lay = model.cfg.layout
    B, device = action.shape[0], action.device
    dims = [(model.vision_out_merge if m else model.vision_out).out_features for m in model.merged]
    g = torch.Generator(device=device).manual_seed(int(seed))
    xs = [torch.randn(B, n, d, generator=g, device=device)
          for _ in range(model.num_frames - 1) for n, d in zip(model.cam_tokens, dims)]  # fmt: skip
    x_s = torch.randn(B, lay.action_horizon, lay.state_dim, generator=g, device=device)
    sigmas = model.prediction_schedulers["vision"].inference_sigmas(num_steps)
    state_sigmas = model.prediction_schedulers["state"].inference_sigmas(num_steps)
    for i in range(num_steps):
        v_s, v_xs = model.prediction_step(
            action, x_s, xs, sigmas[i], perc_kv, perception_key_mask=perception_key_mask, batch=batch
        )
        step = sigmas[i + 1] - sigmas[i]
        xs = [x + step * v for x, v in zip(xs, v_xs)]
        x_s = x_s + (state_sigmas[i + 1] - state_sigmas[i]) * v_s
    return PredictionOutput(state=x_s, vision=xs)


@torch.no_grad()
def sample_prediction(
    model,
    batch: dict,
    *,
    num_steps: int | None = None,
    seed: int = 0,
    cognition_sys1: torch.Tensor | None = None,
):
    """Offline consequence rollout -> ``(predicted, target)`` future-frame units (``_target_units`` order)."""
    images = batch["images"]
    if cognition_sys1 is None:
        cognition_sys1 = model.encode_cognition_sys1(
            batch.get("cognition_sys1_images"), batch["instruction"], enc=batch.get("cognition_sys1_inputs")
        )
    _, target = model._encode_vision(images)
    units = model._target_units(target)
    caches, _ = model.build_prefix(batch, cognition_sys1)
    perc_kv = model.extract_perception_kv(caches)
    perception_key_mask = caches[0][1][:, :, :, : model.perc_len] if caches[0][1] is not None else None
    _, xs = model.rollout_prediction(
        batch["action"].float(),
        perc_kv,
        num_steps=num_steps,
        seed=seed,
        perception_key_mask=perception_key_mask,
        batch=batch,
    )
    return xs, units


@torch.no_grad()
def prediction_attention(model, batch: dict, *, sigma: float = 0.5, seed: int = 0) -> dict[str, torch.Tensor]:
    """Per-layer head-mean attention mass of prediction rows on their conditions."""
    images = batch["images"]
    B, device = images.shape[0], images.device
    goal_tokens = model.encode_cognition_sys1(
        batch.get("cognition_sys1_images"), batch["instruction"], enc=batch.get("cognition_sys1_inputs")
    )
    ctx_layers, target = model._encode_vision(images)
    units = model._target_units(target)
    g = torch.Generator(device=device).manual_seed(int(seed))

    def noise(x):
        return (1 - sigma) * x + sigma * torch.randn(x.shape, generator=g, device=device)

    state = batch["state_future"].float()
    steps = model.scheduler.num_train_timesteps
    layout = model.layout("full")
    queries = {"pred_state": layout.block("s_tgt"), "pred_vis": layout.block("v_tgt")}
    keys = {"action": "a_cond", "vision": "v_ctx", "state": "s_ctx"}
    rows = []

    def record(attn):  # [B, L, L] -> per query block, the mass on each key block
        rows.append({
            f"{q}/{k}": attn[:, qb.start : qb.end, layout.block(b).start : layout.block(b).end].sum(-1).mean(-1)
            for q, qb in queries.items() for k, b in keys.items()
        })  # fmt: skip

    model.predict_full(
        batch, goal_tokens, ctx_layers, torch.randn(batch["action"].shape, generator=g, device=device),
        torch.full((B,), float(steps), device=device), noise(state), [noise(u) for u in units],
        torch.full((B,), sigma * steps, device=device), probe=record,
    )  # fmt: skip
    return {name: torch.stack([r[name] for r in rows], dim=1) for name in rows[0]}
