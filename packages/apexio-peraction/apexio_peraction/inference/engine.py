"""Deploy-side and programmatic inference engine around ``PerActionCore``."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from apexio_peraction.inference.config import CompileConfig, InferenceConfig, OptimizationConfig

if TYPE_CHECKING:
    from apexio_peraction.model.core import PerActionCore
    from apexio_peraction.model.sampling import PrefixAux

logger = logging.getLogger(__name__)

__all__ = ["InferenceResult", "PerActionInferenceEngine"]


@dataclass(frozen=True)
class InferenceResult:
    """Typed return value of :meth:`PerActionInferenceEngine.predict`."""

    actions: np.ndarray
    aux: dict[str, Any] | None = None


class PerActionInferenceEngine:
    """Engine for :class:`PerActionCore` (per-camera observations, cached Cognition-Sys1 goal tokens)."""

    def __init__(
        self,
        cfg: Any,
        model: PerActionCore,
        transform,
        *,
        inference_cfg: InferenceConfig | None = None,
        optimization_cfg: OptimizationConfig | None = None,
    ):
        from apexio_peraction.inference import timing
        from apexio_peraction.inference.compile import apply_compile
        from apexio_peraction.inference.loader import cast_params

        if model is None:
            raise ValueError("model is required")
        self.cfg, self.model, self.transform = cfg, model, transform
        self.inference_cfg = inference_cfg or _extract_inference_cfg(cfg)
        self.optimization_cfg = optimization_cfg or _extract_optimization_cfg(cfg)
        self.normalizer = transform.normalizer
        self._masked = list(transform.masked_state_dims)
        self._grippers = list(model.cfg.layout.resolved_gripper_dims())

        self._cognition_sys1: torch.Tensor | None = None
        self._cognition_sys1_instruction: str | None = None
        self._prediction_job: dict[str, Any] | None = None
        self._preprocessor: Any = None
        self._cameras = list(model.cfg.vision.cameras)
        if self.optimization_cfg.bf16_weights:
            cast_params(model, torch.bfloat16)
        apply_compile(model, self.optimization_cfg.compile)
        if timing.ENABLED:
            model.span_hook = timing.span  # type: ignore[assignment]

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | os.PathLike[str],
        *,
        device: str = "cuda",
        bf16_weights: bool = True,
        compile: bool = False,
        num_denoise_steps: int = 4,
        inference_horizon: int | None = None,
        prediction_steps: int = 1,
        checkpoint_file: str | None = None,
        cognition_sys1_url: str | None = None,
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> PerActionInferenceEngine:
        """Load a post-trained PerAction run from a local directory or Hugging Face repo ID.

        Example::

            engine = PerActionInferenceEngine.from_pretrained(
                "tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin",
                device="cuda:0",
            )
            result = engine.predict(images=..., state=..., instruction="adjust the bottle")
        """
        from apexio_peraction.data.embodiment import EmbodimentTransform
        from apexio_peraction.inference.cognition_sys1_client import CognitionSys1Client
        from apexio_peraction.inference.loader import load_from_checkpoint_dir, resolve_run_dir

        root = resolve_run_dir(
            path_or_repo_id, revision=revision, cache_dir=cache_dir, local_files_only=local_files_only
        )
        transform = EmbodimentTransform.from_checkpoint(str(root))
        sys1_client = CognitionSys1Client(cognition_sys1_url) if cognition_sys1_url else None
        run_cfg, model = load_from_checkpoint_dir(
            str(root),
            device=device,
            checkpoint_file=checkpoint_file,
            cognition_sys1_client=sys1_client,
            param_dtype=torch.bfloat16 if bf16_weights else None,
            local_files_only=True,
        )
        inf_cfg = InferenceConfig(
            num_denoise_steps=num_denoise_steps,
            inference_horizon=inference_horizon,
            prediction_steps=prediction_steps,
        )
        opt_cfg = OptimizationConfig(bf16_weights=bf16_weights, compile=CompileConfig(enabled=compile))
        return cls(run_cfg, model, transform, inference_cfg=inf_cfg, optimization_cfg=opt_cfg)

    def reset(self) -> None:
        self._cognition_sys1 = None
        self._prediction_job = None

    @torch.no_grad()
    def predict(
        self,
        images: Mapping[str, Any],
        state: np.ndarray | list[float],
        instruction: str = "",
        *,
        num_denoise_steps: int | None = None,
        aux: bool = False,
        with_prediction: bool = False,
        include_intent: bool = False,
    ) -> InferenceResult:
        """High-level one-call inference accepting raw camera images (``head`` or ``head_camera`` keys) and state."""
        from apexio_peraction.inference.preprocessor import ObservationPreprocessor, camera_key

        if self._preprocessor is None:
            self._preprocessor = ObservationPreprocessor.from_model(self.model.cfg)
        normalized_images: dict[str, Any] = {}
        for cam in self._cameras:
            if cam in images:
                normalized_images[camera_key(cam)] = images[cam]
            elif camera_key(cam) in images:
                normalized_images[camera_key(cam)] = images[camera_key(cam)]
        obs = self._preprocessor.preprocess({"images": normalized_images, "state": state, "instruction": instruction})
        conditions: dict[str, Any] = {"observation": obs, "proprio": obs["state"], "instruction": instruction}
        if num_denoise_steps is not None:
            conditions["num_denoise_steps"] = int(num_denoise_steps)
        out = self.generate(conditions, aux=aux, with_prediction=with_prediction, include_intent=include_intent)
        return InferenceResult(actions=out["actions"], aux=out.get("aux"))

    @torch.no_grad()
    def _build_aux(
        self,
        prefix_aux: PrefixAux,
        action: torch.Tensor,
        state: torch.Tensor,
        proprio_aligned: np.ndarray,
        masked: list[int],
        *,
        include_intent: bool = False,
    ) -> dict[str, Any]:
        core = self.model
        if core.vision_target_encoder is not None:
            raise ValueError("deploy aux needs the ctx layer to be the prediction target (no vision unfreeze)")
        current = core.current_units(prefix_aux.ctx[0].unsqueeze(2))
        ids = torch.cat([torch.full((u.shape[1],), c, dtype=torch.long) for c, u in enumerate(current)])
        out: dict[str, Any] = {
            "state": state[0].float().cpu().numpy(),
            "field_ids": ids.numpy(),
            "vision_realized": torch.cat(current, dim=1)[0].float().cpu().numpy(),
            "progress": float(prefix_aux.readout["progress"][0]) if "progress" in prefix_aux.readout else None,
        }
        if include_intent and prefix_aux.intent is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=prefix_aux.intent.device.type == "cuda"):
                res = core.query_decoder(prefix_aux.intent, current)[: len(current)]
            out["vision_intent"] = torch.cat([c.float() + r for c, r in zip(current, res)], dim=1)[0].cpu().numpy()
        self._prediction_job = {
            "perception_kv": prefix_aux.perception_kv,
            "perception_key_mask": prefix_aux.perception_key_mask,
            "proprio": proprio_aligned,
            "default_action": action,
            "masked": masked,
        }
        return out

    @torch.no_grad()
    def run_deferred_prediction(self, committed_actions: np.ndarray | None = None) -> dict[str, np.ndarray] | None:
        job, self._prediction_job = self._prediction_job, None
        if job is None:
            return None
        core = self.model
        if committed_actions is not None:
            rel = self.transform.model_actions(np.asarray(committed_actions, dtype=np.float32), job["proprio"])
            norm = self.normalizer.normalize_action(rel)
            action = torch.from_numpy(norm).unsqueeze(0).to(device=core.device, dtype=torch.float32)
        else:
            action = job["default_action"]
        steps = self.inference_cfg.prediction_steps
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=core.device.type == "cuda"):
            pred = core.rollout_prediction(
                action, job["perception_kv"], num_steps=steps, perception_key_mask=job["perception_key_mask"]
            )
        state = pred.state[0].float()
        if job["masked"]:
            state[:, job["masked"]] = 0.0
        n_cam = len(core.merged)
        return {"state": state.cpu().numpy(), "vision": torch.cat(pred.vision[:n_cam], dim=1)[0].float().cpu().numpy()}

    @torch.no_grad()
    def generate(
        self, conditions: dict, *, aux: bool = False, with_prediction: bool = False, include_intent: bool = False
    ) -> dict[str, Any]:
        from apexio_peraction.inference.timing import span

        obs = conditions.get("observation") or {}
        cams = obs.get("camera_images")
        if cams is None:
            raise ValueError("PerAction engine needs obs['camera_images'] (per-camera ObservationPreprocessor mode)")
        model = self.model
        proprio = conditions.get("proprio")
        if proprio is None:
            raise ValueError("PerAction engine requires the proprio state")
        with span("inputs"):
            frames = np.stack([np.asarray(cams[name]) for name in self._cameras])
            images = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
            proprio = self.transform.model_state(proprio)
            state = torch.from_numpy(self.normalizer.normalize(np.asarray(proprio, dtype=np.float32)))
            state = state.reshape(1, -1).float()
            state[:, self._masked] = 0.0
        device = model.device
        instruction = conditions.get("instruction") or ""
        with span("h2d"):
            batch = {
                "images": images[None, :, None].to(device),
                "cognition_sys1_images": images[None],
                "instruction": [instruction],
                "state": state.to(device),
            }
        if self._cognition_sys1 is None or instruction != self._cognition_sys1_instruction:
            with span("cognition_sys1"):
                self._cognition_sys1 = model.encode_cognition_sys1(images[None], [instruction])
            self._cognition_sys1_instruction = instruction
        raw_steps = conditions.get("num_denoise_steps", self.inference_cfg.num_denoise_steps)
        steps = int(raw_steps) if raw_steps else None
        prefix_aux: PrefixAux | None = None
        action_norm: torch.Tensor | None = None
        with span("generate"):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if aux:
                    sample_out = model.sample_with_aux(batch, num_steps=steps, cognition_sys1=self._cognition_sys1)
                    pred = sample_out.actions
                    prefix_aux = sample_out.aux
                    action_norm = pred.clone()
                else:
                    pred = model.sample(batch, num_steps=steps, cognition_sys1=self._cognition_sys1)
            with span("d2h"):
                actions = pred[0].float().cpu().numpy()
            with span("postprocess"):
                actions = self.normalizer.unnormalize(actions)
                actions[:, self._grippers] = np.clip(actions[:, self._grippers], 0.0, 1.0)
        out: dict[str, Any] = {}
        if prefix_aux is not None and action_norm is not None:
            with span("aux"):
                out["aux"] = self._build_aux(
                    prefix_aux, action_norm, state, proprio, self._masked, include_intent=include_intent
                )
            if not with_prediction:
                self._prediction_job = None
        with span("to_raw_frame"):
            out["actions"] = self.transform.robot_actions(actions, proprio)
        return out


def _extract_inference_cfg(cfg: Any) -> InferenceConfig:
    if isinstance(cfg, InferenceConfig):
        return cfg
    raw = getattr(cfg, "inference", None)
    if isinstance(raw, InferenceConfig):
        return raw
    return InferenceConfig.from_dict(raw)


def _extract_optimization_cfg(cfg: Any) -> OptimizationConfig:
    raw = getattr(cfg, "optimization", None)
    if isinstance(raw, OptimizationConfig):
        return raw
    if raw is None:
        return OptimizationConfig(bf16_weights=True, compile=CompileConfig(enabled=False))
    return OptimizationConfig.from_dict(raw)
