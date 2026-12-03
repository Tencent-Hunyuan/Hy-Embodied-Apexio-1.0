"""PerAction configuration: one frozen dataclass tree, built from a plain dict / OmegaConf node.

The defaults correspond to the s-tier PerAction core; a pretrained directory's model/<name>.yaml and the packaged
recipes (configs/model/s_hy05.yaml, configs/model/s_qwen35.yaml) spell every key out.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

from apexio_peraction.config import reject_unknown, to_plain
from apexio_peraction.errors import ConfigError

EXPERTS = ("perception", "action", "prediction")
# Pretraining wraps every instruction with this; Cognition-Sys1 and the subgoal teacher read the bare instruction.
PROMPT_PREFIX = "A video recorded from a robot's point of view executing the following instruction: "

__all__ = [
    "BackboneConfig",
    "CognitionSys1Config",
    "EXPERTS",
    "FlowConfig",
    "LayoutConfig",
    "LossConfig",
    "PROMPT_PREFIX",
    "PerActionConfig",
    "ReadoutConfig",
    "VisionConfig",
]


@dataclass(frozen=True)
class CognitionSys1Config:
    # qwen: Qwen3.5-VL (or RynnBrain1.1-2B) over the episode start frames + chat-templated instruction (register | pool).
    # hy: HY-Embodied-0.5 MoT (32 full-attention layers, per-modality QKV / FFN, HY-ViT 2.0) read the same way;
    # model classes come from the vendored apexio_peraction._vendor.hunyuan_vl_mot.
    # readout_layers index its 32 layers.
    # umt5: UMT5 encoder over the bare instruction only (no images, no template), pool mode only; model_path is
    # a trimmed UMT5 (encoder + tokenizer + vocab_map.npy); readout_layers index its encoder blocks.
    kind: str = "qwen"
    mode: str = "register"  # register | pool
    model_path: str = "Qwen/Qwen3.5-2B"
    # the processor (tokenizer, chat template, image processor) Cognition-Sys1 was trained with; empty: model_path's
    processor_path: str = ""
    # Qwen3.5-2B / RynnBrain1.1-2B full-attention layers (every 4th of 24); outputs read via forward hooks.
    readout_layers: tuple[int, ...] = (3, 7, 11, 15, 19, 23)
    num_registers: int = 32
    fused_dim: int = 2048  # register mode: cached goal token width
    # register / pool_trainable: encoder trains (fp32, vocabulary embedding frozen) at this learning-rate multiplier
    lr_scale: float = 0.1
    gradient_checkpointing: bool = False
    # pool mode (encoder + query compressor; encoder is frozen unless pool_trainable is true)
    pool_dim: int = 1024
    pool_queries: int = 32
    pool_heads: int = 8
    pool_ffn_mult: int = 4
    # 1 = legacy single cross-attn + FFN (no query self-attn; matches pretrain compressors).
    # >=2 = that many blocks of (query self-attn -> cross-attn -> FFN).
    pool_depth: int = 1
    # pool mode: train the encoder too (fp32, lr x lr_scale, vocabulary embedding frozen, saved in checkpoints)
    # instead of freezing it. Applies to all Cognition-Sys1 kinds (qwen, hy, umt5).
    pool_trainable: bool = False
    # VLM chat layout. plain: the images, then the instruction. task_views: "Task: <instruction>", then each present
    # camera on its own labelled line ("Head camera:" <image> ...), then TASK_VIEWS_QUESTION (model.cognition_sys1).
    # Checkpoint configs without the key keep plain.
    prompt_template: str = "plain"
    system_prompt: str = (
        "The images are the head, left-wrist and right-wrist camera views at the start of the episode "
        "(an absent view is black). The text is the instruction or a description of what the agent is doing."
    )
    # Training collate: a sample's absent cameras (camera_mask False) are left out of the chat, the shown ones named
    # ("left wrist view: <image>"); every camera present keeps the plain prompt. False: absent views as black images.
    skip_absent_views: bool = False


@dataclass(frozen=True)
class VisionConfig:
    model_path: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    cameras: tuple[str, ...] = ("head", "left_wrist", "right_wrist")
    merged_cameras: tuple[str, ...] = ("left_wrist", "right_wrist")  # 2x2 spatial patch merging / max-pool target
    merge: int = 2
    image_height: int = 192
    image_width: int = 256
    # DINOv3 blocks (0-based) for multi-layer feature calibration (k7 latent): non-affine LayerNorm patch tokens
    # averaged across listed blocks plus the last listed block's spatial mean, standardised per channel by target_stats
    # (the checkpoint carries the stats, so only training from scratch reads the file). Used for both frame-0 context
    # features (ctx_in / ctx_in_merge) and prediction targets (merged cameras' targets: channel-wise max over 2x2).
    target_layers: tuple[int, ...] = (11, 13, 15, 17, 19, 21, 23)
    target_stats: str = ""
    # Training only: this fraction of each camera's context tokens (V_ctx) is replaced by a learnable mask token, the
    # coin flipped per ctx_mask_block x ctx_mask_block cell of the camera's token grid. Targets, Cognition-Sys1 and
    # deploy see unmasked frames.
    # ctx_mask_prob: among samples still eligible, the share masked at all (one coin per sample, shared by its
    # cameras). A batch flag augment_images False (the dataloader's clean share) is never masked, so that share
    # stays the unmasked view deploy sees.
    ctx_mask_ratio: float = 0.2
    ctx_mask_block: int = 2
    ctx_mask_prob: float = 0.5
    # Absent cameras (batch camera_mask False) are hidden as attention keys in V_ctx / V_tgt:
    # outputs do not depend on the black frames. False: they are read as black-image tokens.
    mask_absent_cameras: bool = False
    # Partial vision encoder unfreezing (default off): transformer block indices (of _find_layers) whose params train;
    # empty keeps the encoder frozen. unfreeze_start_step: the optimizer step that turns their gradients on (null =
    # from the first step); unfreeze_lr_scale: their AdamW learning-rate multiplier.
    unfreeze_layers: tuple[int, ...] = ()
    unfreeze_start_step: int | None = None
    unfreeze_lr_scale: float = 0.1


@dataclass(frozen=True)
class BackboneConfig:
    dim: int = 1024
    depth: int = 28
    heads: int = 16
    ffn_mult: dict[str, float] = field(default_factory=lambda: {"perception": 4, "action": 6, "prediction": 2})
    adaln_rank: int = 128
    gradient_checkpointing: bool = False
    compile: bool = True  # torch.compile the MoT layer body for the training (full-sequence) path
    # Training full-sequence self-attention: sdpa (dense bool mask) | flex (BlockMask, skips masked tiles).
    attention: str = "flex"


@dataclass(frozen=True)
class LayoutConfig:
    action_dim: int = 14
    state_dim: int = 14
    # Training only, against copying the current state: per sample the state token is replaced by a learned
    # null token with probability state_dropout (the parameter exists only when > 0); kept states get
    # N(0, state_noise^2) added in normalised units (absent-joint zero slots untouched).
    state_dropout: float = 0.2
    state_noise: float = 0.01
    # The Action Expert's intent queries Q: num_intent_queries clean learnable rows in the prefix next to readout
    # (A_tgt reads them; deploy computes them once per chunk), supervised during training by QueryDecoder
    # (model.components.query_decoder) on the per-patch visual residual v_{t+H} - v_t (loss.intent).
    num_intent_queries: int = 64
    action_horizon: int = 15
    # Control-step offsets of the sampled frames; index 0 is the current frame.
    frame_offsets: tuple[int, ...] = (0, 15)
    # Action dims that are gripper openness in raw units ([0, 1]); deploy clips them.
    gripper_dims: tuple[int, ...] | None = None

    def resolved_gripper_dims(self) -> tuple[int, ...]:
        if self.gripper_dims is None:
            raise ConfigError("layout.gripper_dims must be set")
        return tuple(int(d) for d in self.gripper_dims)


@dataclass(frozen=True)
class FlowConfig:
    shift: float = 5.0  # action (training and inference)
    # Prediction-branch targets share one uniform draw per sample, mapped through their own shift (null: ``shift``);
    # the prediction timestep condition is the visual target's one.
    vision_target_shift: float | None = 12.0
    state_target_shift: float | None = None
    num_train_timesteps: int = 1000
    num_denoise_steps: int = 10


@dataclass(frozen=True)
class LossConfig:
    action: float = 1.0
    state: float = 0.5
    vision: float = 0.5  # prediction visual flow loss (V_tgt)
    intent: float = 0.5  # QueryDecoder residual MSE loss on intent queries (layout.num_intent_queries)


@dataclass(frozen=True)
class ReadoutConfig:
    """Progress and subgoal heads on the Action Expert's readout rows; a head (and its row) exists only when its weight
    is > 0. Setting both weights to 0 omits the readout block altogether (matches pretrained checkpoints trained without
    readout). Progress is a trigger signal at deploy; the subgoal head is trained against a frozen text embedder."""

    progress_weight: float = 0.1
    subgoal_weight: float = 0.0
    subgoal_teacher: str = "Qwen/Qwen3-Embedding-0.6B"  # training only
    subgoal_dim: int = 1024  # the teacher's embedding width (the subgoal head's output)
    subgoal_temperature: float = 0.07
    progress_bins: int = 21  # two-hot classification over evenly spaced progress values in [0, 1]
    warmup_steps: int = 2000  # readout loss weights ramp linearly from 0 over this many optimizer steps


@dataclass(frozen=True)
class PerActionConfig:
    cognition_sys1: CognitionSys1Config = field(default_factory=CognitionSys1Config)
    vision: VisionConfig = field(default_factory=VisionConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    readout: ReadoutConfig = field(default_factory=ReadoutConfig)

    @classmethod
    def from_dict(cls, data: Any) -> PerActionConfig:
        return _build(cls, to_plain(data))

    def validate(self) -> None:
        self._validate_cognition_sys1()
        self._validate_backbone_readout()
        self._validate_vision()
        self._validate_layout()

    def _validate_cognition_sys1(self) -> None:
        if self.cognition_sys1.mode not in ("register", "pool"):
            raise ConfigError(f"cognition_sys1.mode must be register|pool, got {self.cognition_sys1.mode!r}")
        if self.cognition_sys1.kind not in ("qwen", "hy", "umt5"):
            raise ConfigError(f"cognition_sys1.kind must be qwen|hy|umt5, got {self.cognition_sys1.kind!r}")
        if self.cognition_sys1.prompt_template not in ("plain", "task_views"):
            raise ConfigError(
                f"cognition_sys1.prompt_template must be plain|task_views, got {self.cognition_sys1.prompt_template!r}"
            )
        if self.cognition_sys1.kind == "umt5" and self.cognition_sys1.mode != "pool":
            raise ConfigError("cognition_sys1.kind=umt5 is pool mode only")
        if self.cognition_sys1.pool_depth < 1:
            raise ConfigError(f"cognition_sys1.pool_depth must be >= 1, got {self.cognition_sys1.pool_depth}")

    def _validate_backbone_readout(self) -> None:
        if set(self.backbone.ffn_mult) != set(EXPERTS):
            raise ConfigError(f"backbone.ffn_mult must name exactly {EXPERTS}, got {sorted(self.backbone.ffn_mult)}")
        if self.backbone.attention not in ("sdpa", "flex"):
            raise ConfigError(f"backbone.attention must be sdpa|flex, got {self.backbone.attention!r}")
        if self.readout.progress_bins < 2:
            raise ConfigError("readout.progress_bins must be >= 2")
        if self.readout.progress_weight < 0 or self.readout.subgoal_weight < 0:
            raise ConfigError("readout: progress_weight and subgoal_weight must be >= 0")
        if self.backbone.dim % self.backbone.heads:
            raise ConfigError("backbone.dim must be divisible by backbone.heads")

    def _validate_vision(self) -> None:
        for cam in self.vision.merged_cameras:
            if cam not in self.vision.cameras:
                raise ConfigError(f"merged camera {cam!r} not in vision.cameras")
        if not self.vision.target_layers:
            raise ConfigError("vision.target_layers must name the DINOv3 calibration blocks")
        if self.vision.unfreeze_lr_scale <= 0:
            raise ConfigError("vision.unfreeze_lr_scale must be > 0")
        if self.vision.unfreeze_start_step is not None and self.vision.unfreeze_start_step < 0:
            raise ConfigError("vision.unfreeze_start_step must be null (from the start) or a step >= 0")

    def _validate_layout(self) -> None:
        if not (0.0 <= self.layout.state_dropout <= 1.0 and self.layout.state_noise >= 0.0):
            raise ConfigError("layout.state_dropout must be in [0, 1] and layout.state_noise >= 0")
        if self.layout.num_intent_queries < 1:
            raise ConfigError("layout.num_intent_queries must be >= 1")
        if self.layout.frame_offsets[0] != 0:
            raise ConfigError("layout.frame_offsets[0] must be 0 (the current frame)")
        bad = [d for d in self.layout.resolved_gripper_dims() if not 0 <= d < self.layout.action_dim]
        if bad:
            raise ConfigError(f"layout.gripper_dims {bad} out of range for action_dim={self.layout.action_dim}")


def _build(cls: type, data: Any) -> Any:
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__} expects a mapping, got {type(data).__name__}")
    known = {f.name: f for f in fields(cls)}
    reject_unknown(cls.__name__, data, known)
    defaults = cls()
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        sub_cls = _nested_cls(cls, name)
        if sub_cls is not None:
            kwargs[name] = _build(sub_cls, value)
        elif isinstance(getattr(defaults, name), tuple) and isinstance(value, list):
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


_NESTED: dict[str, type] = {
    "cognition_sys1": CognitionSys1Config,
    "vision": VisionConfig,
    "backbone": BackboneConfig,
    "layout": LayoutConfig,
    "flow": FlowConfig,
    "loss": LossConfig,
    "readout": ReadoutConfig,
}


def _nested_cls(cls: type, name: str) -> type | None:
    return _NESTED.get(name) if cls is PerActionConfig else None
