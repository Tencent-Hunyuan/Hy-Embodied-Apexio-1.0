"""PerActionCore: Cognition-Sys1 -> unified MoT with Perception / Action / Prediction experts.

This module is the top-level model entry point (``apexio_peraction.model.PerActionCore``). Training losses live in
``model/losses.py``, Stage 1 / Stage 2 sampling routines in ``model/sampling.py``, checkpoint I/O in
``model/checkpoint.py``, and neural building blocks in ``model/components/``.

Batch contract (all tensors on the model device except ``cognition_sys1_images``, which the VLM processor consumes on
CPU)::

    images                  uint8 [B, n_cam, T_v, 3, H, W]   T_v = len(frame_offsets); index 0 = current
    video_mask              bool  [B, T_v]
    cognition_sys1_images   uint8 [B, n_cam, 3, H, W]        episode start frame
    instruction             list[str]
    state                   float [B, S]                     normalised
    state_future            float [B, Ha, S]
    state_future_mask       bool  [B, Ha] or [B, Ha, S]      per-dim mask drops absent joints
    action                  float [B, Ha, A], action_mask bool [B, Ha, A]
    optional camera_mask    bool  [B, n_cam] (absent cameras drop out of the vision loss)
    optional supervise_action bool [B] (False: actions condition prediction only, no action loss)
    optional readout labels: step_progress/progress_valid, subgoal_text,
        episode_path (list[str]; same-episode samples are not subgoal negatives)
"""

from __future__ import annotations

import logging
import os
from contextlib import nullcontext
from dataclasses import replace

import torch
from torch import nn
from torch.profiler import record_function
from torch.utils.checkpoint import checkpoint

from apexio_peraction.artifacts import (
    find_pretrained_weights,
    is_pretrained_dir,
    latest_weights,
    resolve_artifact_dir,
)
from apexio_peraction.errors import CheckpointError
from apexio_peraction.model import checkpoint as ckpt_io
from apexio_peraction.model import losses as loss_fns
from apexio_peraction.model import sampling
from apexio_peraction.model.checkpoint import peraction_params
from apexio_peraction.model.cognition_sys1 import (
    RemoteCognitionSys1,
    build_cognition_sys1,
    use_bundled_model,
    use_run_processor,
)
from apexio_peraction.model.components.flow import FlowScheduler, timestep_embedding
from apexio_peraction.model.components.mot import (
    BLOCK_INDEX,
    MoTFinalLayer,
    MoTLayer,
    SequenceLayout,
    configure_compile,
    init_linear_,
    rope_tables,
    swiglu_hidden,
)
from apexio_peraction.model.components.query_decoder import QueryDecoder
from apexio_peraction.model.components.readout import ReadoutHead
from apexio_peraction.model.components.vision_encoder import TARGET_EPS, VisionEncoder, max_pool, patchify
from apexio_peraction.model.config import EXPERTS, PerActionConfig
from apexio_peraction.model.sampling import PredictionOutput, SampleOutput

logger = logging.getLogger(__name__)

TIME_FREQ_DIM = 256


def _unfreeze_start(vis) -> int | None:
    """The optimizer step from which the chosen vision blocks train; None: vision encoder stays frozen."""
    if not vis.unfreeze_layers:
        return None
    return 0 if vis.unfreeze_start_step is None else int(vis.unfreeze_start_step)


def _patch_grid(vis, patch: int) -> tuple[int, int]:
    """Vision patches per image (rows, columns); each side must be a multiple of the encoder's patch x merge."""
    for side in (vis.image_height, vis.image_width):  # the encoder's patch, not an assumed 16
        if side % (patch * vis.merge):
            raise ValueError(f"image side {side} must be a multiple of {patch * vis.merge} (patch x merge)")
    return (vis.image_height // patch, vis.image_width // patch)


class PerActionCore(nn.Module):
    """The PerAction network. ``model.sampling`` and ``model.losses`` implement its inference and training passes and
    call its underscore helpers (``_span``, ``_static``, ``_encode_vision``, ...): those are private to this package,
    not to this class."""

    def __init__(
        self,
        cfg: PerActionConfig,
        *,
        cognition_sys1: nn.Module | None = None,
        vision_encoder: nn.Module | None = None,
        load_readout_teacher: bool = True,
    ) -> None:
        """``cognition_sys1`` / ``vision_encoder`` override the pretrained encoders (tests use small stand-ins)."""
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        bb, vis, lay = cfg.backbone, cfg.vision, cfg.layout
        D = bb.dim

        self.cognition_sys1 = build_cognition_sys1(cfg) if cognition_sys1 is None else cognition_sys1
        # Unfrozen vision blocks are trained weights: fp32 master weights like the rest (frozen encoder stays bf16).
        self.vision_encoder = (
            vision_encoder
            if vision_encoder is not None
            else VisionEncoder(vis, dtype=torch.float32 if vis.unfreeze_layers else torch.bfloat16)
        )
        # Partial vision unfreeze: None keeps the encoder frozen; otherwise the optimizer step from which the chosen
        # blocks train. Their params require grad from build (so FSDP2 registers their sync hooks); the encoder's
        # no_grad forward keeps the gradients off until that step (set_train_step).
        self.vision_unfreeze_start = _unfreeze_start(vis)
        # With an unfreeze scheduled, prediction targets come from a second, permanently frozen copy of the pretrained
        # encoder so the target space cannot drift while the online features adapt.
        self.vision_target_encoder = (
            VisionEncoder(replace(vis, unfreeze_layers=()), dtype=torch.bfloat16)
            if self.vision_unfreeze_start is not None
            else None
        )
        C = self.vision_encoder.hidden
        m = vis.merge
        self.grid = _patch_grid(vis, self.vision_encoder.patch)
        self.merged = tuple(cam in vis.merged_cameras for cam in vis.cameras)
        per_cam = self.grid[0] * self.grid[1]
        self.cam_tokens = tuple(per_cam // (m * m) if mg else per_cam for mg in self.merged)
        self.frame_tokens = sum(self.cam_tokens)
        self.perc_len = self.frame_tokens + 1  # V_ctx + S_ctx (goal-blind Perception Expert span)
        self.num_frames = len(lay.frame_offsets)
        # Calibrated feature stats are buffers: they ride the checkpoint, so warm starts and deploy keep the target space.
        self._stats_checked = False
        mean, var = ckpt_io.load_target_stats(vis.target_stats, C)
        self.register_buffer("target_mean", mean)
        self.register_buffer("target_var", var)

        # Frame-0 calibrated visual features: merged cameras 2x2-patchified on context, 2x2 max-pooled on target
        self.ctx_in = nn.Linear(C, D)
        self.ctx_in_merge = nn.Linear(m * m * C, D)
        self.tgt_in = nn.Linear(C, D)
        self.tgt_in_merge = nn.Linear(C, D)
        self.state_in = nn.Linear(lay.state_dim, D)
        if lay.state_dropout > 0:
            self.state_null = nn.Parameter(torch.zeros(D))
        self.action_in = nn.Linear(lay.action_dim, D)
        self.action_cond_in = nn.Linear(lay.action_dim, D)
        self.state_tgt_in = nn.Linear(lay.state_dim, D)
        # One row per block up to "cognition_sys1" (the intent query rows are learnable and need none)
        self.block_embed = nn.Parameter(torch.randn(BLOCK_INDEX["cognition_sys1"] + 1, D) * 0.02)
        self.camera_embed = nn.Parameter(torch.randn(len(vis.cameras), D) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(TIME_FREQ_DIM, D), nn.SiLU(), nn.Linear(D, D))
        self.num_cognition_sys1_tokens = (
            cfg.cognition_sys1.num_registers
            if cfg.cognition_sys1.mode == "register"
            else cfg.cognition_sys1.pool_queries
        )
        self.cognition_sys1_in = nn.Linear(self.cognition_sys1.out_dim, D)
        # Cognition-Sys1 rows share RoPE coordinate 0; this per-token embedding tells them apart.
        self.cognition_sys1_pos = nn.Parameter(torch.randn(self.num_cognition_sys1_tokens, D) * 0.02)

        ffn_hidden = {name: swiglu_hidden(D, bb.ffn_mult[name]) for name in EXPERTS}
        self.layers = nn.ModuleList(
            MoTLayer(D, bb.heads, ffn_hidden, bb.adaln_rank, compile=bb.compile) for _ in range(bb.depth)
        )
        self.final_action = MoTFinalLayer(D, bb.adaln_rank)
        self.final_prediction = MoTFinalLayer(D, bb.adaln_rank)
        self.action_out = nn.Linear(D, lay.action_dim)
        self.state_out = nn.Linear(D, lay.state_dim)
        self.vision_out = nn.Linear(D, C)
        self.vision_out_merge = nn.Linear(D, C)
        self.readout = ReadoutHead(cfg.readout, D, load_teacher=load_readout_teacher)
        self.train_step = 0  # optimizer steps done, set by the trainer; drives the readout weight ramp

        new_modules = [
            self.ctx_in,
            self.ctx_in_merge,
            self.tgt_in,
            self.tgt_in_merge,
            self.state_in,
            self.action_in,
            self.action_cond_in,
            self.state_tgt_in,
            self.time_mlp,
            self.layers,
            self.final_action,
            self.final_prediction,
            self.cognition_sys1_in,
        ]
        for module in new_modules:
            init_linear_(module)
        for head in (self.action_out, self.state_out, self.vision_out, self.vision_out_merge):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        # Intent queries Q: N learnable Action Expert rows in the prefix + train-only QueryDecoder outside the MoT.
        self.intent_queries = nn.Parameter(torch.randn(lay.num_intent_queries, D) * 0.02)
        self.query_decoder = QueryDecoder(D, [C] * len(self.merged), list(self.cam_tokens), self.num_frames - 1)
        if vis.ctx_mask_ratio > 0:
            self.ctx_mask_token = nn.Parameter(torch.randn(D) * 0.02)

        fl = cfg.flow
        self.scheduler = FlowScheduler(fl.shift, fl.num_train_timesteps)
        self.prediction_schedulers = {
            name: FlowScheduler(fl.shift if s is None else s, fl.num_train_timesteps)
            for name, s in (("vision", fl.vision_target_shift), ("state", fl.state_target_shift))
        }
        self._static_cache: dict = {}
        self._camera_masks: dict = {}
        self._denoise_compiled = None
        self._prediction_compiled = None
        self._prefix_compiled = None
        # Deploy stage timing: ``span_hook(name)`` -> context manager (``apexio_peraction.inference.timing.span``).
        self.span_hook = None

    @classmethod
    def from_config(cls, model_cfg, *, cognition_sys1_client=None, load_readout_teacher: bool = True) -> PerActionCore:
        """From a training config's ``model:`` block. ``cognition_sys1_client`` (split deploy): an object with
        ``encode(images, prompts)`` and ``connect(num_tokens, out_dim)``; Cognition-Sys1 then lives on its own server.
        The subgoal teacher only scores a training loss: deploy passes ``load_readout_teacher=False``."""
        cfg = PerActionConfig.from_dict(peraction_params(model_cfg))
        sys1 = None
        if cognition_sys1_client is not None:
            sys1 = RemoteCognitionSys1(cfg.cognition_sys1, cognition_sys1_client.encode)
        model = cls(cfg, cognition_sys1=sys1, load_readout_teacher=load_readout_teacher)
        if cognition_sys1_client is not None:  # fail fast on a token-shape mismatch
            cognition_sys1_client.connect(model.num_cognition_sys1_tokens, model.cognition_sys1.out_dim)
        return model

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | os.PathLike[str],
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        checkpoint_file: str | None = None,
        cognition_sys1_client=None,
        load_readout_teacher: bool = False,
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> PerActionCore:
        """Load a :class:`PerActionCore` from a local directory or Hugging Face repo ID.

        Supports both post-trained run directories (e.g. ``tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin``)
        and pose100 pretrained base repositories (e.g. ``tencent/Hy-Embodied-Apexio-1.0-s-hy05``). A pretrained base
        builds its ``model/<name>.yaml``, the post-training recipe: the readout heads start fresh, as post-training
        starts them (``training.init_weights_new_prefixes=[readout.]``).
        """
        from omegaconf import OmegaConf, open_dict

        root = resolve_artifact_dir(
            path_or_repo_id, revision=revision, cache_dir=cache_dir, local_files_only=local_files_only
        )
        if is_pretrained_dir(root):
            model_yamls = sorted((root / "model").glob("*.yaml"))
            if len(model_yamls) != 1:
                raise CheckpointError(
                    f"{root}: expected exactly 1 model/*.yaml in pretrained directory, found {len(model_yamls)}"
                )
            model_cfg = OmegaConf.load(model_yamls[0])
            with open_dict(model_cfg):
                if OmegaConf.select(model_cfg, "layout.action_dim") is None:
                    model_cfg.layout.action_dim = 100
                if OmegaConf.select(model_cfg, "layout.state_dim") is None:
                    model_cfg.layout.state_dim = 100
                if OmegaConf.select(model_cfg, "layout.gripper_dims") is None:
                    model_cfg.layout.gripper_dims = [16, 56]
                if OmegaConf.select(model_cfg, "vision.cameras") is None:
                    model_cfg.vision.cameras = ["head", "left_wrist", "right_wrist"]
                if OmegaConf.select(model_cfg, "vision.merged_cameras") is None:
                    model_cfg.vision.merged_cameras = ["left_wrist", "right_wrist"]
            use_bundled_model(model_cfg, str(root))
            weights = str(root / checkpoint_file) if checkpoint_file else str(find_pretrained_weights(root))
            fresh: tuple[str, ...] = ("readout.",)
        else:
            config_file = root / "config.yaml"
            if not config_file.is_file():
                raise CheckpointError(f"{root}: missing config.yaml (and not a pose100 pretrained directory)")
            run_cfg = OmegaConf.load(config_file)
            model_cfg = run_cfg.model
            weights = str(root / checkpoint_file) if checkpoint_file else latest_weights(str(root))
            fresh = ()

        use_run_processor(model_cfg, str(root))
        model = cls.from_config(
            model_cfg, cognition_sys1_client=cognition_sys1_client, load_readout_teacher=load_readout_teacher
        )
        model.load_checkpoint(weights, new_prefixes=fresh)
        if dtype is not None:
            for param in model.parameters():
                if param.is_floating_point() and param.dtype != dtype:
                    param.data = param.data.to(dtype)
        if device is not None:
            model.to(torch.device(device))
        model.eval()
        return model

    @property
    def device(self) -> torch.device:
        return self.action_in.weight.device

    def _span(self, name: str):
        if self.span_hook is None or torch.compiler.is_compiling():  # a fresh nullcontext keeps dynamo graph-break free
            return nullcontext()
        return self.span_hook(name)  # a callable is set before the call

    # ------------------------------------------------------------------ structure & token helpers

    def layout(self, view: str) -> SequenceLayout:
        H = self.cfg.layout.action_horizon
        ctx = [
            ("v_ctx", self.frame_tokens, "clean"),
            ("s_ctx", 1, "clean"),
            ("cognition_sys1", self.num_cognition_sys1_tokens, "clean"),
            ("readout", self.readout.num_tokens, "clean"),
            ("intent_queries", self.cfg.layout.num_intent_queries, "clean"),
        ]
        action = [("a_tgt", H, "a")]
        if view == "prefix":
            return SequenceLayout(ctx)
        if view == "query":
            return SequenceLayout(action)
        future = (self.num_frames - 1) * self.frame_tokens
        prediction = [("a_cond", H, "clean"), ("s_tgt", H, "w"), ("v_tgt", future, "w")]
        if view == "prediction":
            return SequenceLayout(prediction)
        return SequenceLayout(ctx + action + prediction)

    def _frame_coords(self, t: float) -> torch.Tensor:
        m = self.cfg.vision.merge
        coords = []
        for merged in self.merged:
            gh, gw = (self.grid[0] // m, self.grid[1] // m) if merged else self.grid
            ys, xs = torch.meshgrid(torch.arange(gh).float(), torch.arange(gw).float(), indexing="ij")
            coords.append(torch.stack([torch.full_like(ys, float(t)), ys, xs], dim=-1).reshape(-1, 3))
        return torch.cat(coords)

    def _full_coords(self) -> torch.Tensor:
        H = self.cfg.layout.action_horizon
        steps = torch.stack([torch.arange(1, H + 1).float(), torch.zeros(H), torch.zeros(H)], dim=-1)
        R, K = self.readout.num_tokens, self.num_cognition_sys1_tokens
        future = [self._frame_coords(float(o)) for o in self.cfg.layout.frame_offsets[1:]]
        # Intent queries sit at RoPE origin (their learnable rows tell them apart, as Cognition-Sys1 registers).
        N = self.cfg.layout.num_intent_queries
        return torch.cat([self._frame_coords(0), torch.zeros(1 + K + R + N, 3), steps, steps, steps] + future)

    def _static(self, view: str, device: torch.device):
        key = (view, str(device))
        if key not in self._static_cache:
            full = self.layout("full")
            coords = self._full_coords()
            if coords.shape[0] != full.length:
                raise AssertionError(f"coords {coords.shape[0]} != layout {full.length}")
            layout = self.layout(view)
            if view == "full":
                sel = coords
            elif view == "prefix":
                sel = coords[: layout.length]
            elif view == "prediction":
                sel = coords[full.block("a_cond").start : full.block("v_tgt").end]
            else:
                sel = coords[full.block("a_tgt").start : full.block(layout.blocks[-1].name).end]
            if view == "query":
                mask = None
            elif view == "prediction":
                # Prediction rows attend to all goal-blind Perception KV tokens + their own block-causal mask.
                mask = torch.cat(
                    [torch.ones(layout.length, self.perc_len, dtype=torch.bool), layout.attention_mask()], dim=1
                ).to(device)
            elif view == "full" and self.cfg.backbone.attention == "flex":
                mask = layout.block_mask(device)
            else:
                mask = layout.attention_mask().to(device)
            cos, sin = rope_tables(sel.to(device), self.cfg.backbone.dim // self.cfg.backbone.heads)
            self._static_cache[key] = (layout, mask, (cos, sin))
        return self._static_cache[key]

    def _dtype(self) -> torch.dtype:
        return self.action_in.weight.dtype

    def _time(self, timesteps: torch.Tensor) -> torch.Tensor:
        emb = timestep_embedding(timesteps, TIME_FREQ_DIM).to(self._dtype())
        return self.time_mlp(emb)

    def _block(self, name: str) -> torch.Tensor:
        return self.block_embed[BLOCK_INDEX[name]]

    def _camera_keys(self, batch: dict, layout: SequenceLayout, device) -> torch.Tensor | None:
        """``[B, 1, 1, L]`` bool, False on the V_ctx / V_tgt tokens of absent cameras (``camera_mask``); None when every
        camera of the batch is present (or ``vision.mask_absent_cameras`` is off)."""
        cam = batch.get("camera_mask")
        if cam is None or not self.cfg.vision.mask_absent_cameras or bool(cam.all()):
            return None
        cam = cam.to(device).bool()
        frame = torch.cat([cam[:, c : c + 1].expand(-1, n) for c, n in enumerate(self.cam_tokens)], dim=1)
        keep = torch.ones(cam.shape[0], layout.length, dtype=torch.bool, device=device)
        for blk in layout.blocks:
            if blk.name in ("v_ctx", "v_tgt"):
                keep[:, blk.start : blk.end] = frame.repeat(1, (blk.end - blk.start) // self.frame_tokens)
        return keep[:, None, None, :]

    def _with_camera_keys(self, mask, keys: torch.Tensor | None, layout: SequenceLayout):
        """The static mask narrowed by ``_camera_keys``. A flex ``BlockMask`` stays flex: one cached mask per batch size
        whose key buffer is rewritten in place."""
        if keys is None:
            return mask
        if not isinstance(mask, torch.Tensor):
            cache_key = (keys.shape[0], str(keys.device))
            if cache_key not in self._camera_masks:
                buf = torch.ones(keys.shape[0], layout.length, dtype=torch.bool, device=keys.device)
                self._camera_masks[cache_key] = (buf, layout.camera_block_mask(buf))
            buf, mask = self._camera_masks[cache_key]
            buf.copy_(keys[:, 0, 0])
            return mask
        return mask & keys

    def _run(self, layer: MoTLayer, x: torch.Tensor, **kwargs):
        if self.training and self.cfg.backbone.gradient_checkpointing:
            return checkpoint(lambda t: layer(t, **kwargs), x, use_reentrant=False)
        return layer(x, **kwargs)

    # ------------------------------------------------------------------ encoders

    def encode_cognition_sys1(
        self, cognition_sys1_images: torch.Tensor, prompts: list[str], enc: dict | None = None
    ) -> torch.Tensor:
        """Cached goal tokens ``[B, K, out_dim]``; constant within a subgoal (cache at deploy)."""
        return self.cognition_sys1(cognition_sys1_images, prompts, enc=enc)

    def _encode_vision(self, images: torch.Tensor, *, targets: bool = True):
        """``[B, n_cam, T, 3, H, W]`` -> ctx layers ``[frame-0 latent]`` and targets ``[B, n_cam, T, P, C]``."""
        B, n_cam, T = images.shape[:3]
        if self.vision_target_encoder is None:  # no unfreeze scheduled: one pass serves both roles
            target = self.vision_encoder(images.flatten(0, 2))
            P, C = target.shape[1:]
            target = (target - self.target_mean) * torch.rsqrt(self.target_var + TARGET_EPS)
            target = target.view(B, n_cam, T, P, C)
            return [target[:, :, 0]], target
        frame0 = self.vision_encoder(images[:, :, :1].flatten(0, 2))  # online: the context side only
        P, C = frame0.shape[1:]
        frame0 = (frame0 - self.target_mean) * torch.rsqrt(self.target_var + TARGET_EPS)
        ctx = [frame0.view(B, n_cam, P, C)]
        if not targets:
            return ctx, None
        target = self.vision_target_encoder(images.flatten(0, 2))  # frozen copy: the fixed target space
        target = (target - self.target_mean) * torch.rsqrt(self.target_var + TARGET_EPS)
        return ctx, target.view(B, n_cam, T, P, C)

    def _mask_ctx(self, tokens: torch.Tensor, grid: tuple[int, int], on: torch.Tensor) -> torch.Tensor:
        B, (gh, gw), k = tokens.shape[0], grid, max(1, self.cfg.vision.ctx_mask_block)
        keep = torch.rand(B, -(-gh // k), -(-gw // k), device=tokens.device) >= self.cfg.vision.ctx_mask_ratio
        keep = keep.repeat_interleave(k, 1).repeat_interleave(k, 2)[:, :gh, :gw].reshape(B, gh * gw, 1)
        return torch.where(keep | ~on, tokens, self.ctx_mask_token.to(tokens.dtype))

    def _context_tokens(
        self,
        ctx_layers: list[torch.Tensor],
        state: torch.Tensor,
        goal_tokens: torch.Tensor,
        mask_ok: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Prefix rows ``[V_ctx | S_ctx | G_t | R | Q]``."""
        dtype = self._dtype()
        m = self.cfg.vision.merge
        feats = ctx_layers[0].to(dtype)
        mask_on = None
        if self.training and self.cfg.vision.ctx_mask_ratio > 0:
            mask_on = torch.rand(state.shape[0], 1, 1, device=state.device) < self.cfg.vision.ctx_mask_prob
            if mask_ok is not None:
                mask_on = mask_on & mask_ok.to(device=state.device, dtype=torch.bool).view(-1, 1, 1)
        toks = []
        for c, merged in enumerate(self.merged):
            t = self.ctx_in_merge(patchify(feats[:, c], *self.grid, m)) if merged else self.ctx_in(feats[:, c])
            if mask_on is not None:
                t = self._mask_ctx(t, (self.grid[0] // m, self.grid[1] // m) if merged else self.grid, mask_on)
            toks.append(t + self.camera_embed[c])
        lay = self.cfg.layout
        state = state.to(dtype)
        if self.training and lay.state_noise > 0:
            # Readers store absent-joint slots as exact 0 (identity stats); keep them 0.
            state = state + lay.state_noise * torch.randn_like(state) * (state != 0)
        s_tok = self.state_in(state).unsqueeze(1)
        if self.training and lay.state_dropout > 0:
            drop = torch.rand(state.shape[0], 1, 1, device=state.device) < lay.state_dropout
            s_tok = torch.where(drop, self.state_null.to(dtype), s_tok)
        B = state.shape[0]
        parts = [
            torch.cat(toks, dim=1) + self._block("v_ctx"),
            s_tok + self._block("s_ctx"),
            self.cognition_sys1_in(goal_tokens.to(dtype))
            + self.cognition_sys1_pos.to(dtype)
            + self._block("cognition_sys1"),
        ]
        if self.readout.num_tokens:
            parts.append(self.readout.tokens.to(dtype).unsqueeze(0).expand(B, -1, -1) + self._block("readout"))
        parts.append(self._intent_rows(B))
        return torch.cat(parts, dim=1)

    def _intent_rows(self, B: int) -> torch.Tensor:
        return self.intent_queries.to(self._dtype()).unsqueeze(0).expand(B, -1, -1)

    def _units(self, target: torch.Tensor, frame: int) -> list[torch.Tensor]:
        """One frame's targets as per-camera units; merged cameras max-pooled over each 2x2 cell."""
        m = self.cfg.vision.merge
        return [max_pool(target[:, c, frame], *self.grid, m) if merged else target[:, c, frame]
                for c, merged in enumerate(self.merged)]  # fmt: skip

    def _target_units(self, target: torch.Tensor) -> list[torch.Tensor]:
        """Future-frame targets as per-(frame, camera) units."""
        return [u for f in range(1, self.num_frames) for u in self._units(target, f)]

    def current_units(self, target: torch.Tensor) -> list[torch.Tensor]:
        """Frame-0 targets as per-camera units, in the same space as ``_target_units``."""
        return self._units(target, 0)

    def _unit_tokens(self, units: list[torch.Tensor], proj: nn.Linear, proj_merge: nn.Linear) -> torch.Tensor:
        """``_target_units``-ordered units -> one token run (merged cameras through ``proj_merge``), camera-embedded."""
        n_cam, dtype = len(self.merged), self._dtype()
        return torch.cat([(proj_merge if self.merged[i % n_cam] else proj)(u.to(dtype)) + self.camera_embed[i % n_cam]
                          for i, u in enumerate(units)], dim=1)  # fmt: skip

    def _unit_heads(self, h: torch.Tensor, units: list[torch.Tensor], head: nn.Linear, head_merge: nn.Linear) -> list:
        """Token run ``h`` -> per-unit float velocities shaped like ``units`` (inverse of ``_unit_tokens``)."""
        n_cam, out, cursor = len(self.merged), [], 0
        for i, u in enumerate(units):
            out.append((head_merge if self.merged[i % n_cam] else head)(h[:, cursor : cursor + u.shape[1]]).float())
            cursor += u.shape[1]
        return out

    def _prediction_noise(self, B: int, device) -> dict:
        """One uniform draw per sample -> (sigma, timestep, loss weight) per prediction target space."""
        ids = torch.randint(0, self.scheduler.num_train_timesteps, (B,), device=device)
        return {name: sched.lookup(ids, device) for name, sched in self.prediction_schedulers.items()}

    # ------------------------------------------------------------------ forward & training

    def predict_full(
        self,
        batch: dict,
        goal_tokens: torch.Tensor,
        ctx_layers: list[torch.Tensor],
        noisy_action: torch.Tensor,
        t_action: torch.Tensor,
        noisy_state: torch.Tensor,
        noisy_units: list[torch.Tensor],
        t_pred: torch.Tensor,
        probe=None,
        current_units: list[torch.Tensor] | None = None,
    ) -> dict:
        """Full training sequence -> velocity predictions for A_tgt, S_tgt, V_tgt units (+ intent decoder, readout)."""
        dtype = self._dtype()
        B, device = noisy_action.shape[0], noisy_action.device
        conds = {
            "clean": self._time(torch.zeros(B, device=device)),
            "a": self._time(t_action),
            "w": self._time(t_pred),
        }
        parts = [
            self._context_tokens(ctx_layers, batch["state"], goal_tokens, batch.get("augment_images")),
            self.action_in(noisy_action.to(dtype)) + self._block("a_tgt"),
            self.action_cond_in(batch["action"].to(dtype)) + self._block("a_cond"),
            self.state_tgt_in(noisy_state.to(dtype)) + self._block("s_tgt"),
            self._unit_tokens(noisy_units, self.tgt_in, self.tgt_in_merge) + self._block("v_tgt"),
        ]
        x = torch.cat(parts, dim=1)
        layout, mask, rope = self._static("full", device)
        mask = self._with_camera_keys(mask, self._camera_keys(batch, layout, device), layout)
        with record_function("apexio/mot"):
            for layer in self.layers:
                x = self._run(layer, x, mode="full", layout=layout, conds=conds, rope=rope, attn_mask=mask, probe=probe)

        a_blk, s_blk, v_blk = layout.block("a_tgt"), layout.block("s_tgt"), layout.block("v_tgt")
        H = self.cfg.layout.action_horizon
        out = {"action": self.action_out(self.final_action(x[:, a_blk.start : a_blk.end], conds["a"])).float()}
        h_p = self.final_prediction(x[:, s_blk.start : v_blk.end], conds["w"])
        out["state"] = self.state_out(h_p[:, :H]).float()
        out["vision"] = self._unit_heads(h_p[:, H:], noisy_units, self.vision_out, self.vision_out_merge)
        if current_units is not None:
            blk = layout.block("intent_queries")
            out["intent"] = self.query_decoder(x[:, blk.start : blk.end], current_units)
        if self.readout.num_tokens:
            r_blk = layout.block("readout")
            out["readout"] = self.readout.heads(x[:, r_blk.start : r_blk.end])
        else:
            out["readout"] = {}
        return out

    def forward(self, batch: dict, *, loss_norm: dict | None = None) -> dict:
        """Training forward pass (FSDP2 / DeepSpeed hooks run here); inference uses named methods."""
        return self.training_losses(batch, loss_norm=loss_norm)

    def training_losses(self, batch: dict, *, loss_norm: dict | None = None) -> dict:
        """``loss_norm``: optional ``{action, state, vision, intent}`` mean denominators (``model.losses.valid_mean``)."""
        return loss_fns.compute_training_losses(self, batch, loss_norm=loss_norm)

    # ------------------------------------------------------------------ Stage 1 & Stage 2 inference

    @torch.no_grad()
    def build_prefix(self, batch: dict, goal_tokens: torch.Tensor, return_aux: bool = False):
        """Run the prefix ``[V_ctx | S_ctx | G_t | R | Q]`` once -> per-layer K/V cache and readout predictions."""
        compiled = getattr(self, "_prefix_compiled", None)
        if compiled is not None:
            sub = {k: batch[k] for k in ("images", "state", "camera_mask") if k in batch}
            try:
                device = batch["images"].device
                self._static("prefix", device)  # fill the static cache outside the trace
                if device.type == "cuda":
                    torch.compiler.cudagraph_mark_step_begin()
                return compiled(sub, goal_tokens, return_aux)
            except Exception as e:  # deploy must keep serving if the backend cannot build the graph
                logger.warning("compiled prefix failed, falling back to eager: %s", e)
                self._prefix_compiled = None
        return self._prefix_forward(batch, goal_tokens, return_aux)

    def _prefix_forward(self, batch: dict, goal_tokens: torch.Tensor, return_aux: bool = False):
        return sampling.prefix_forward(self, batch, goal_tokens, return_aux)

    def extract_perception_kv(self, caches) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Slice and clone the goal-blind Perception Expert K/V ``[0 : perc_len]`` from Stage 1 prefix caches."""
        n = self.perc_len
        return [(kv[0][:, :, :n].clone(), kv[1][:, :, :n].clone()) for kv, _ in caches]

    def compile_prefix(self, options: dict | None) -> None:
        self._prefix_compiled = None
        if options is not None:
            configure_compile()
            self._prefix_compiled = torch.compile(self._prefix_forward, **options)

    def compile_denoise(self, options: dict | None) -> None:
        self._denoise_compiled = None
        if options is not None:
            configure_compile()
            self._denoise_compiled = torch.compile(self._velocity, **options)

    @torch.no_grad()
    def denoise_step(self, x_t: torch.Tensor, sigma: float, caches, probe: list | None = None):
        """Action velocity at ``sigma`` against the cached prefix."""
        B, device = x_t.shape[0], x_t.device
        layout, _, rope = self._static("query", device)
        t = torch.full((B,), sigma * self.scheduler.num_train_timesteps, device=device)
        compiled = getattr(self, "_denoise_compiled", None)
        if compiled is not None and probe is None:
            try:
                return compiled(x_t, t, caches, layout, rope, None)
            except Exception as e:
                logger.warning("compiled denoise step failed, falling back to eager: %s", e)
                self._denoise_compiled = None
        return self._velocity(x_t, t, caches, layout, rope, probe)

    def _velocity(self, x_t, t, caches, layout, rope, probe: list | None = None):
        return sampling.action_velocity(self, x_t, t, caches, layout, rope, probe)

    @torch.no_grad()
    def sample(
        self,
        batch: dict,
        *,
        num_steps: int | None = None,
        noise: torch.Tensor | None = None,
        cognition_sys1: torch.Tensor | None = None,
        probe: list | None = None,
    ) -> torch.Tensor:
        """Normalised action chunk ``[B, Ha, A]`` via ``num_steps`` Euler steps (Stage 1: Perception + Action)."""
        return sampling.sample_actions(
            self,
            batch,
            num_steps=num_steps,
            noise=noise,
            cognition_sys1=cognition_sys1,
            probe=probe,
        )

    @torch.no_grad()
    def sample_with_aux(
        self,
        batch: dict,
        *,
        num_steps: int | None = None,
        noise: torch.Tensor | None = None,
        cognition_sys1: torch.Tensor | None = None,
        probe: list | None = None,
    ) -> SampleOutput:
        """Stage 1 action chunk plus cloned prefix artefacts (:class:`SampleOutput`) for deploy aux and Stage 2."""
        return sampling.sample_actions_with_aux(
            self,
            batch,
            num_steps=num_steps,
            noise=noise,
            cognition_sys1=cognition_sys1,
            probe=probe,
        )

    def compile_prediction(self, options: dict | None) -> None:
        self._prediction_compiled = None
        if options is not None:
            configure_compile()
            self._prediction_compiled = torch.compile(self._prediction_forward, **options)

    def _prediction_forward(self, action_clean, x_s, xs, t_pred, perc_kv, attn_mask):
        return sampling.prediction_forward(self, action_clean, x_s, xs, t_pred, perc_kv, attn_mask)

    @torch.no_grad()
    def prediction_step(
        self,
        action_clean: torch.Tensor,
        x_s: torch.Tensor,
        xs: list[torch.Tensor],
        sigma: float,
        perc_kv: list[tuple[torch.Tensor, torch.Tensor]],
        *,
        perception_key_mask: torch.Tensor | None = None,
        batch: dict | None = None,
    ):
        """One Stage 2 Prediction Expert velocity ``(state velocity, vision unit velocities)`` at ``sigma``."""
        B, device = action_clean.shape[0], action_clean.device
        t_pred = torch.full((B,), sigma * self.scheduler.num_train_timesteps, device=device)
        attn_mask = sampling.prediction_attn_mask(self, device, perception_key_mask, batch)
        compiled = getattr(self, "_prediction_compiled", None)
        if compiled is not None and attn_mask.ndim == 2:
            try:
                self._static("prediction", device)
                if device.type == "cuda":
                    torch.compiler.cudagraph_mark_step_begin()
                return compiled(action_clean, x_s, xs, t_pred, perc_kv, attn_mask)
            except Exception as e:
                logger.warning("compiled prediction step failed, falling back to eager: %r", e, exc_info=True)
                self._prediction_compiled = None
        return self._prediction_forward(action_clean, x_s, xs, t_pred, perc_kv, attn_mask)

    @torch.no_grad()
    def rollout_prediction(
        self,
        action: torch.Tensor,
        perc_kv: list[tuple[torch.Tensor, torch.Tensor]],
        *,
        num_steps: int | None = None,
        seed: int = 0,
        perception_key_mask: torch.Tensor | None = None,
        batch: dict | None = None,
    ) -> PredictionOutput:
        """Stage 2 consequence rollout reusing Stage 1 Perception K/V -> :class:`PredictionOutput`."""
        return sampling.rollout_prediction(
            self, action, perc_kv, num_steps=num_steps, seed=seed, perception_key_mask=perception_key_mask, batch=batch
        )

    @torch.no_grad()
    def sample_prediction(
        self,
        batch: dict,
        *,
        num_steps: int | None = None,
        seed: int = 0,
        cognition_sys1: torch.Tensor | None = None,
    ):
        """Offline consequence rollout -> ``(predicted, target)`` future-frame units."""
        return sampling.sample_prediction(self, batch, num_steps=num_steps, seed=seed, cognition_sys1=cognition_sys1)

    @torch.no_grad()
    def prediction_attention(self, batch: dict, *, sigma: float = 0.5, seed: int = 0) -> dict[str, torch.Tensor]:
        """Per-layer head-mean attention mass of prediction rows on their conditions."""
        return sampling.prediction_attention(self, batch, sigma=sigma, seed=seed)

    # ------------------------------------------------------------------ training infra & checkpoint hooks

    def param_groups(self) -> list[dict]:
        """Pretrained Cognition-Sys1 backbone weights ride ``cognition_sys1.lr_scale`` and unfrozen vision blocks
        ``vision.unfreeze_lr_scale``; everything newly initialised uses the base LR."""
        pretrained, rest, vision_params = [], [], []
        vision_ids = (
            set(map(id, self.vision_encoder.unfrozen_parameters())) if self.vision_unfreeze_start is not None else set()
        )
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in vision_ids:
                vision_params.append(p)
            elif name.startswith("cognition_sys1.backbone.") and not name.endswith(".delta"):
                pretrained.append(p)
            else:
                rest.append(p)
        groups = [{"params": rest, "lr_scale": 1.0, "name": "peraction"}]
        if pretrained:
            groups.insert(
                0,
                {
                    "params": pretrained,
                    "lr_scale": float(self.cfg.cognition_sys1.lr_scale),
                    "name": "cognition_sys1",
                },
            )
        if vision_params:  # from launch; the params stay grad-free (no_grad forward) until the unfreeze step
            groups.append({"params": vision_params, "lr_scale": float(self.cfg.vision.unfreeze_lr_scale),
                           "name": "vision_unfrozen"})  # fmt: skip
        return groups

    def set_train_step(self, step: int) -> None:
        """Optimizer steps done (trainer, every micro-batch): drives the readout ramp and the vision unfreeze."""
        self.train_step = step
        if (
            self.vision_unfreeze_start is not None
            and step >= self.vision_unfreeze_start
            and not self.vision_encoder.grad_enabled
        ):
            self.vision_encoder.enable_grad()
            logger.info("[apexio] vision encoder unfrozen at step %d: blocks %s at lr_scale %.3f", step,
                        self.cfg.vision.unfreeze_layers, self.cfg.vision.unfreeze_lr_scale)  # fmt: skip

    def fsdp_units(self) -> list[nn.Module]:
        return list(self.layers) + self.cognition_sys1.fsdp_units()

    def fsdp_ignored_params(self) -> set:
        return {p for m in self.frozen_modules() for p in m.parameters()}

    def frozen_modules(self) -> list[nn.Module]:
        """Frozen pretrained modules: kept unsharded, excluded from checkpoints (rebuilt from their paths)."""
        mods: list[nn.Module] = []
        if self.vision_unfreeze_start is None:  # with an unfreeze scheduled, the online encoder shards / checkpoints
            mods.append(self.vision_encoder)
        if self.vision_target_encoder is not None:  # the frozen target copy is always pretrained-equivalent
            mods.append(self.vision_target_encoder)
        if self.cognition_sys1.frozen:
            mods.append(self.cognition_sys1.backbone)
        if self.readout.teacher is not None:
            mods.append(self.readout.teacher)
        return mods

    def zero_init_prefixes(self) -> tuple[str, ...]:
        """Zero-initialised add-on branches: absent from older checkpoints, loading those leaves the branch inactive."""
        return ("intent_queries", "query_decoder.") + (("state_null",) if hasattr(self, "state_null") else ())

    def checkpoint_excluded_prefixes(self) -> tuple[str, ...]:
        prefixes = [] if self.vision_unfreeze_start is not None else ["vision_encoder."]
        if self.vision_target_encoder is not None:  # the frozen target copy is always rebuilt from vision.model_path
            prefixes.append("vision_target_encoder.")
        if self.cognition_sys1.frozen:
            prefixes.append("cognition_sys1.backbone.")
        if self.readout.teacher is not None:
            prefixes.append("readout.teacher.")
        return tuple(prefixes)

    def save_checkpoint(self, path: str, *, state_dict: dict | None = None) -> None:
        ckpt_io.save_checkpoint(self, path, state_dict=state_dict)

    def load_checkpoint(self, path: str, strict: bool = True, new_prefixes: tuple[str, ...] = ()) -> None:
        ckpt_io.load_checkpoint(self, path, strict=strict, new_prefixes=new_prefixes)

    def parameter_report(self) -> dict[str, float]:
        """Parameter counts (millions) by component."""
        groups = {
            "cognition_sys1.backbone": 0,
            "cognition_sys1.fusion+compressor": 0,
            "vision_encoder": 0,
            "vision_target_encoder": 0,
            "mot.layers": 0,
            "mot.io": 0,
            "readout": 0,
        }
        trainable = 0
        for name, p in self.named_parameters():
            n = p.numel()
            trainable += n if p.requires_grad else 0
            if name.startswith("cognition_sys1.backbone."):
                groups["cognition_sys1.backbone"] += n
            elif name.startswith("cognition_sys1."):
                groups["cognition_sys1.fusion+compressor"] += n
            elif name.startswith("vision_encoder."):
                groups["vision_encoder"] += n
            elif name.startswith("vision_target_encoder."):
                groups["vision_target_encoder"] += n
            elif name.startswith("layers."):
                groups["mot.layers"] += n
            elif name.startswith("readout."):
                groups["readout"] += n
            else:
                groups["mot.io"] += n
        report = {k: v / 1e6 for k, v in groups.items()}
        report["trainable"] = trainable / 1e6
        return report


__all__ = ["PerActionCore"]
