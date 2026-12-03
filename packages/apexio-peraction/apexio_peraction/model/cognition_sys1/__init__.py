"""Cognition-Sys1: cached goal-token encoders (multimodal VLM, text-only UMT5, and the remote deploy stand-in)."""

from __future__ import annotations

from torch import nn

from apexio_peraction.model.cognition_sys1.base import (
    PROCESSOR_DIR,
    QueryPoolBlock,
    QueryPoolCompressor,
    RegisterDeltaEmbedding,
    merge_cognition_sys1_inputs,
    use_bundled_model,
    use_pretrained_processor,
    use_run_processor,
)
from apexio_peraction.model.cognition_sys1.remote import RemoteCognitionSys1
from apexio_peraction.model.cognition_sys1.umt5 import (
    UMT5_MAX_TOKENS,
    UMT5CognitionSys1,
    UMT5Collator,
    UMT5InputEncoder,
)
from apexio_peraction.model.cognition_sys1.vlm import (
    TASK_VIEWS_QUESTION,
    VLMCognitionSys1,
    VLMCollator,
    VLMInputEncoder,
    augment_vlm_image,
    load_vlm_backbone,
    patch_vision_attention,
    split_cognition_sys1_inputs,
    uniform_image_count,
    view_label,
    vlm_backbone_state,
)
from apexio_peraction.model.config import PerActionConfig


def build_cognition_sys1(cfg: PerActionConfig) -> nn.Module:
    """Instantiate the configured Cognition-Sys1 encoder."""
    if cfg.cognition_sys1.kind == "umt5":
        return UMT5CognitionSys1(cfg.cognition_sys1)
    return VLMCognitionSys1(cfg.cognition_sys1, cfg.vision.cameras)


__all__ = [
    "PROCESSOR_DIR",
    "TASK_VIEWS_QUESTION",
    "UMT5_MAX_TOKENS",
    "QueryPoolBlock",
    "QueryPoolCompressor",
    "RegisterDeltaEmbedding",
    "RemoteCognitionSys1",
    "UMT5CognitionSys1",
    "UMT5Collator",
    "UMT5InputEncoder",
    "VLMCognitionSys1",
    "VLMCollator",
    "VLMInputEncoder",
    "augment_vlm_image",
    "build_cognition_sys1",
    "load_vlm_backbone",
    "merge_cognition_sys1_inputs",
    "patch_vision_attention",
    "split_cognition_sys1_inputs",
    "uniform_image_count",
    "use_bundled_model",
    "use_pretrained_processor",
    "use_run_processor",
    "view_label",
    "vlm_backbone_state",
]
