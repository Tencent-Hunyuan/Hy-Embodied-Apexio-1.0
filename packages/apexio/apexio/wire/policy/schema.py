"""Policy protocol payload helpers, handshake validation, and trigger signal resolution."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from apexio.wire.policy.protocol import CAPABILITIES, PROTOCOL_VERSION

logger = logging.getLogger(__name__)


def aux_payload(aux: dict, tag: Any) -> dict:
    """The ``aux`` of a reply: float arrays as fp16 (they feed the trigger's deviation signals, not the robot)."""

    def half(a: Any) -> np.ndarray:
        return np.asarray(a, dtype=np.float16)

    out = {
        "tag": tag,
        "progress": aux["progress"],
        "state": half(aux["state"]),
        "field_ids": aux["field_ids"],
        "vision_realized": half(aux["vision_realized"]),
    }
    if "vision_intent" in aux:
        out["vision_intent"] = half(aux["vision_intent"])
    return out


def handshake_payload(
    *,
    capabilities: Any,
    action_dim: int,
    state_dim: int,
    gripper_dims: Any = (),
    control_fps: Any = None,
    state_gripper_dims: Any = None,
    state_fields: Any = None,
    action_fields: Any = None,
    cameras: Any = None,
    image_size: Any = None,
    frame_offsets: Any = None,
    **extra: Any,
) -> dict:
    """The ``pong`` body a server sends: protocol version, what it predicts, the layout it was trained on.

    Optional (a client checks what is there): ``state_fields`` / ``action_fields`` ``[(name, dim)]`` in vector order,
    ``state_gripper_dims`` (the state dims of the grippers), ``cameras`` (the ``images`` keys it reads),
    ``image_size`` ``[height, width]`` (the frame size its model reads), ``frame_offsets`` (control steps of the frames
    it reads and predicts: ``[0, k, ...]``, ``vision_intent`` is ``k`` steps ahead) and ``control_fps``.
    """
    unknown = sorted(set(capabilities) - set(CAPABILITIES))
    if unknown:
        raise ValueError(f"unknown capabilities {unknown}")
    layout: dict[str, Any] = {
        "action_dim": int(action_dim),
        "state_dim": int(state_dim),
        "gripper_dims": [int(d) for d in gripper_dims],
    }
    if state_gripper_dims is not None:
        layout["state_gripper_dims"] = [int(d) for d in state_gripper_dims]
    for key, fields in (("state_fields", state_fields), ("action_fields", action_fields)):
        if fields is not None:
            layout[key] = [[str(name), int(dim)] for name, dim in fields]
    out: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "capabilities": sorted(capabilities),
        "layout": layout,
        "control_fps": control_fps,
        **extra,
    }
    if cameras is not None:
        out["cameras"] = sorted(str(c) for c in cameras)
    if image_size is not None:
        out["image_size"] = [int(s) for s in image_size]
    if frame_offsets is not None:
        out["frame_offsets"] = [int(o) for o in frame_offsets]
    return out


# check_handshake compares a pong item with the robot profile's after this normalisation
_HANDSHAKE_NORM: dict[str, Callable[[Any], Any]] = {
    "gripper_dims": lambda v: sorted(int(d) for d in v),
    "state_gripper_dims": lambda v: sorted(int(d) for d in v),
    "state_fields": lambda v: [[str(n), int(d)] for n, d in v],
    "action_fields": lambda v: [[str(n), int(d)] for n, d in v],
    "cameras": lambda v: sorted(str(c) for c in v),
    "control_fps": float,
    "future_steps": int,
}


def check_handshake(pong: dict, *, action_dim: int, state_dim: int, **expected: Any) -> dict:
    """Validate a server's ``pong`` against the robot profile; returns it. Raises on any mismatch.

    ``expected`` (each optional, as the robot profile has it): ``gripper_dims``, ``state_gripper_dims``,
    ``state_fields`` / ``action_fields`` ``[(name, dim)]``, ``cameras``, ``control_fps``, ``future_steps`` (the
    server's ``frame_offsets[1]``). An item the server does not report is not checked (a third-party server): it is
    logged.
    """
    version = pong.get("protocol_version")
    if version != PROTOCOL_VERSION:
        raise ConnectionError(f"policy server speaks protocol {version!r}, this client {PROTOCOL_VERSION}")
    layout = pong.get("layout") or {}
    if layout.get("action_dim") != action_dim or layout.get("state_dim") != state_dim:
        raise ConnectionError(
            f"policy server layout {layout} does not match the robot layout "
            f"(action_dim {action_dim}, state_dim {state_dim})"
        )
    norm = _HANDSHAKE_NORM
    offsets = pong.get("frame_offsets") or []
    top = {
        "cameras": pong.get("cameras"),
        "control_fps": pong.get("control_fps"),
        "future_steps": offsets[1] if len(offsets) > 1 else None,
    }
    for key, want in expected.items():
        have = top[key] if key in top else layout.get(key)
        if have is None:
            logger.warning("policy server reports no %s: not checked", key)
        elif norm[key](have) != norm[key](want):
            raise ConnectionError(
                f"policy server {key} {norm[key](have)} does not match the robot profile's {norm[key](want)}"
            )
    size = pong.get("image_size")
    if size is not None and not (
        # exactly int: a bool does not count
        isinstance(size, list) and len(size) == 2 and all(type(s) is int and s > 0 for s in size)
    ):
        raise ConnectionError(f"policy server image_size must be [height, width], got {size!r}")
    return pong


def trigger_signals(capabilities: Any, *, prediction: bool, vision_predictor: str) -> list[str]:
    """The trigger signals a server's capabilities support under the client's request settings."""
    caps = set(capabilities)
    out = ["progress"] if "progress" in caps else []
    if prediction and "predicted_state" in caps:
        out.append("state")
    if "vision_realized" in caps and (
        vision_predictor == "intent_decoder"
        and "vision_intent" in caps
        or vision_predictor == "prediction"
        and prediction
        and "vision_prediction" in caps
    ):
        out.append("vision")
    return out


def public_handshake(pong: dict | None) -> dict[str, Any]:
    """The part of a handshake worth publishing (no tokens)."""
    pong = dict(pong or {})
    pong.pop("readiness_token", None)
    pong.pop("type", None)
    return pong


def fit_image(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    """HxWx3 uint8 -> ``height`` x ``width``: center crop to that aspect, then INTER_AREA. The one resize of the
    training reader, the policy server and control; an image already that size comes back unchanged."""
    import cv2

    h, w = rgb.shape[:2]
    cw, ch = min(w, round(h * width / height)), min(h, round(w * height / width))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    rgb = np.ascontiguousarray(rgb[y0 : y0 + ch, x0 : x0 + cw])
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
