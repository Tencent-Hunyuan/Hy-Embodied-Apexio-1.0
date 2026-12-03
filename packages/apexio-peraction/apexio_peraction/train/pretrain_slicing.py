"""Slice a pretrained PerAction checkpoint (pose100) to a robot body (``configs/embodiment/<robot>.yaml``).

The pretrained 100-D whole-body state-action layout (Table 8 of the technical report), per side from base 0 (left) /
40 (right): arm joints +0:7, EEF xyz +7:10, EEF rot6d +10:16, parallel-jaw gripper aperture +16 (1 open .. 0 closed),
dexterous hand finger joints +17:29; torso joints 29:34, torso vertical lift 39:40, head joints 74:77, mobile base
77:80, head 6-DoF pose 80:89, head 6-axis IMU 89:95 (``SLOTS``). Each field the embodiment lists in ``pretrain_slots``
takes the pretrained columns (inputs) / rows (outputs) of its slot; a joint or dexterous-hand field shorter than its
slot takes the slot's first dims (e.g. a 6-joint arm takes +0:6); every other field starts as zero columns (the sliced
model fed ``x`` is the pretrained one fed ``scatter(x)``) and zero rows (fresh output-head init).

The pretrained model saw ``PRETRAIN_CAMERAS`` (head whole, wrists 2x2-merged). A camera whose ``pretrain`` names one
of them (with the same merge) keeps that camera's embedding and QueryDecoder weights; any other camera starts freshly
initialised.

    apexio-peraction checkpoint init <pretrained dir>/model.safetensors <out.safetensors> --embodiment <name | yaml>

``--model`` defaults to the pretrained directory's ``model/<name>.yaml``, the model its weights load into.

Train with ``training.init_weights_path=<out>`` and ``training.init_weights_new_prefixes=[readout.]``.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

PRETRAIN_DIM = 100
PRETRAIN_SIDES = {"left": 0, "right": 40}
PRETRAIN_CAMERAS = (("head", False), ("left_wrist", True), ("right_wrist", True))  # (name, merged)
PATCH = 16
SLOTS = {
    **{f"{side}_arm_joints": list(range(b, b + 7)) for side, b in PRETRAIN_SIDES.items()},
    **{f"{side}_eef_pose": list(range(b + 7, b + 16)) for side, b in PRETRAIN_SIDES.items()},  # xyz + rot6d
    **{f"{side}_gripper": [b + 16] for side, b in PRETRAIN_SIDES.items()},
    **{f"{side}_dex_hand": list(range(b + 17, b + 29)) for side, b in PRETRAIN_SIDES.items()},
    "torso_joints": list(range(29, 34)),
    "torso_lift": [39],
    "head_joints": list(range(74, 77)),
    "mobile_base": list(range(77, 80)),
    "head_pose": list(range(80, 89)),
    "head_imu": list(range(89, 95)),
}
IN_LAYERS = {"action_in": "action", "action_cond_in": "action", "state_in": "state", "state_tgt_in": "state"}
OUT_LAYERS = {"action_out": "action", "state_out": "state"}


def build_slot_map(embodiment, vector: str) -> dict[int, int]:
    """Body dim -> pretrained dim for one vector."""
    out = {}
    for name, slot in embodiment.pretrain_slots.items():
        if name not in {f.name for f in embodiment.fields(vector)}:
            continue
        f = embodiment.field(vector, name)
        n = f.stop - f.start
        allows_prefix = slot.endswith("_joints") or slot.endswith("_dex_hand")
        if slot not in SLOTS or not (n == len(SLOTS[slot]) or (allows_prefix and n < len(SLOTS[slot]))):
            raise ValueError(
                f"pretrain_slots.{name}: {slot!r} is not a {n}-D pose100 slot (joint / dex_hand slots also take "
                f"fewer dims) ({ {k: len(v) for k, v in SLOTS.items()} })"
            )
        out.update(zip(range(f.start, f.stop), SLOTS[slot][:n]))
    return out


def slice_state_dict(
    state_dict: dict[str, torch.Tensor], embodiment, prefix: str = "peraction."
) -> dict[str, torch.Tensor]:
    """The action / state projections in the body's dims."""
    out = dict(state_dict)
    for name, vector in {**IN_LAYERS, **OUT_LAYERS}.items():
        dim = embodiment.action_dim if vector == "action" else embodiment.state_dim
        mapping = build_slot_map(embodiment, vector)
        dst, src = torch.tensor(list(mapping), dtype=torch.long), torch.tensor(list(mapping.values()), dtype=torch.long)
        w = state_dict[f"{prefix}{name}.weight"]
        if name in IN_LAYERS:
            if w.shape[1] != PRETRAIN_DIM:
                raise ValueError(f"{prefix}{name}.weight: expected {PRETRAIN_DIM} input columns, got {tuple(w.shape)}")
            new = torch.zeros(w.shape[0], dim, dtype=w.dtype)
            new[:, dst] = w[:, src]
            out[f"{prefix}{name}.weight"] = new  # the bias is per hidden unit: kept as is
        else:
            if w.shape[0] != PRETRAIN_DIM:
                raise ValueError(f"{prefix}{name}.weight: expected {PRETRAIN_DIM} output rows, got {tuple(w.shape)}")
            for suffix in ("weight", "bias"):
                t = state_dict[f"{prefix}{name}.{suffix}"]
                new = torch.zeros((dim, *t.shape[1:]), dtype=t.dtype)
                new[dst] = t[src]
                out[f"{prefix}{name}.{suffix}"] = new.contiguous()
    return out


def _pretrain_index(embodiment) -> dict[str, int]:
    """Pretraining camera name -> its index; refuses a body camera mapped onto one of another merge."""
    pre = {name: i for i, (name, _) in enumerate(PRETRAIN_CAMERAS)}
    for cam in embodiment.cameras:
        if cam.pretrain is not None and (
            cam.pretrain not in pre or PRETRAIN_CAMERAS[pre[cam.pretrain]][1] != cam.merge
        ):
            raise ValueError(
                f"camera {cam.name}: pretrain must be one of {PRETRAIN_CAMERAS} (name, merged) with the "
                f"same merge, got {cam.pretrain!r} (merge={cam.merge})"
            )
    return pre


def _decoder_heads(state_dict: dict[str, torch.Tensor], dec: str, src: list) -> dict[str, torch.Tensor]:
    """The QueryDecoder's per-camera ``cur_in`` / ``out`` heads in the body's cameras (``src``: the pretraining
    camera of each, None: new); a new ``cur_in`` draws from the global RNG."""
    out = {}
    width, d_in = state_dict[f"{dec}cur_in.0.weight"].shape
    for i, j in enumerate(src):
        for part in ("cur_in", "out"):
            ref = {s: state_dict[f"{dec}{part}.0.{s}"] for s in ("weight", "bias")}
            if j is not None:
                new = {s: state_dict[f"{dec}{part}.{j}.{s}"] for s in ref}
            elif part == "cur_in":  # nn.Linear's own init, as the decoder
                fresh = nn.Linear(d_in, width)
                new = {"weight": fresh.weight.detach(), "bias": fresh.bias.detach()}
            else:  # the decoder zero-inits its output heads
                new = {s: torch.zeros_like(t) for s, t in ref.items()}
            for s, v in new.items():
                out[f"{dec}{part}.{i}.{s}"] = v.to(ref[s].dtype).contiguous()
    return out


def slice_cameras(
    state_dict: dict[str, torch.Tensor],
    embodiment,
    *,
    tokens: int,
    merge: int,
    num_future: int,
    prefix: str = "peraction.",
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """The per-camera weights (``camera_embed``, QueryDecoder's ``cur_in`` / ``out`` / ``pos``) in the body's
    cameras. ``tokens``: DINO patches of one whole camera; ``num_future``: predicted frames (``frame_offsets`` - 1)."""
    pre = _pretrain_index(embodiment)

    def count(merged):
        return tokens // (merge * merge) if merged else tokens

    pre_tokens = [count(merged) for _, merged in PRETRAIN_CAMERAS]
    dec = f"{prefix}query_decoder."
    pos = state_dict[f"{dec}pos"]
    if pos.shape[0] != num_future * sum(pre_tokens):
        raise ValueError(
            f"{dec}pos has {pos.shape[0]} rows; {num_future} future frames x {pre_tokens} tokens need "
            f"{num_future * sum(pre_tokens)}: the model config's image size / frame_offsets differ from pretraining"
        )
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    src = [pre.get(c.pretrain) for c in embodiment.cameras]
    out = {k: v for k, v in state_dict.items() if not k.startswith((f"{dec}cur_in.", f"{dec}out."))}
    embed = state_dict[f"{prefix}camera_embed"]
    out[f"{prefix}camera_embed"] = torch.stack(
        [embed[j] if j is not None else torch.randn(embed.shape[1], generator=gen) * 0.02 for j in src]
    ).to(embed.dtype)
    out.update(_decoder_heads(state_dict, dec, src))
    starts = [sum(pre_tokens[:k]) for k in range(len(pre_tokens))]
    blocks, per_frame = [], sum(pre_tokens)
    for f in range(num_future):
        for cam, j in zip(embodiment.cameras, src):
            n = count(cam.merge)
            if j is not None:
                blocks.append(pos[f * per_frame + starts[j] : f * per_frame + starts[j] + n])
            else:
                blocks.append(torch.randn(n, pos.shape[1], generator=gen).to(pos.dtype) * 0.02)
    out[f"{dec}pos"] = torch.cat(blocks).contiguous()
    return out


MODEL_DIR = Path(__file__).resolve().parents[1] / "configs" / "model"


def load_model_config(model):
    """A model config (a packaged ``configs/model/<name>.yaml`` or a path) with its ``defaults`` merged in as Hydra
    composes the ``model`` group: each name from the file's own directory, else the packaged one; ``_self_`` last
    unless listed."""
    from omegaconf import OmegaConf

    path = Path(model)
    if not path.suffix:
        path = MODEL_DIR / f"{model}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"model config {model!r}: no {path}")
    cfg = OmegaConf.load(path)
    defaults = list(cfg.pop("defaults", None) or [])
    if "_self_" not in defaults:
        defaults.append("_self_")
    parts = []
    for d in defaults:
        if not isinstance(d, str):
            raise ValueError(f"{path}: defaults entry {d!r}: only same-group names and _self_ are supported")
        parts.append(
            cfg
            if d == "_self_"
            else load_model_config(
                path.parent / f"{d}.yaml" if (path.parent / f"{d}.yaml").is_file() else MODEL_DIR / f"{d}.yaml"
            )
        )
    return OmegaConf.merge(*parts)


def model_geometry(model) -> dict:
    """``tokens`` / ``merge`` / ``num_future`` of a model config (``load_model_config``)."""
    core = load_model_config(model)
    vis, offsets = core.vision, list(core.layout.frame_offsets)
    return {
        "tokens": (int(vis.image_height) // PATCH) * (int(vis.image_width) // PATCH),
        "merge": int(vis.merge),
        "num_future": len(offsets) - 1,
    }
