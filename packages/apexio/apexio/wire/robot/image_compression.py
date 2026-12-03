"""Recursive JPEG image codec for Robot Protocol v2.

Two passes:

1. ``decompress_images_from_wire(obj)`` (default): walk the deserialised
   payload tree once, decode each JPEG buffer inline, and patch the
   image fields back in.  Single-threaded; sufficient when the payload
   only carries a handful of frames.

2. ``decompress_images_from_wire(obj, executor=...)``: walk the tree
   once to *collect* all JPEG buffers, dispatch the actual ``Image.open
   + np.array`` work onto a ``concurrent.futures.Executor`` (typically
   a ``ThreadPoolExecutor``), then patch the results back in.  PIL
   releases the GIL for both decode and array materialisation, so a
   small thread pool gives near-linear speedup on multi-frame
   histories (the common case for history-window control where ``H × N_cam``
   easily reaches 30+ images per RPC).

JPEG quality defaults to 85 — empirically lossless for ViT inputs
trained on internet imagery and ~1.4× faster to encode/decode than
quality=95 (PIL libjpeg).  Override via the ``quality=`` kwarg if a
specific deployment needs higher fidelity.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from concurrent.futures import Executor, Future
from typing import Any

import numpy as np
from PIL import Image

_IMAGE_CHANNELS = (3, 4)
_DEFAULT_JPEG_QUALITY = 85


def compress_images_for_wire(obj: Any, *, quality: int = _DEFAULT_JPEG_QUALITY) -> Any:
    if isinstance(obj, Mapping):
        return _compress_mapping(obj, quality=quality)
    if isinstance(obj, list):
        return [compress_images_for_wire(item, quality=quality) for item in obj]
    if isinstance(obj, tuple):
        return tuple(compress_images_for_wire(item, quality=quality) for item in obj)
    return obj


def decompress_images_from_wire(obj: Any, *, executor: Executor | None = None) -> Any:
    """Recursively decode wire-format JPEG fields back to ndarray.

    When ``executor`` is provided, all JPEG bytes in the payload are
    decoded in parallel on the executor's threads — this is the
    recommended path for the WebSocket server hot path where each RPC
    can carry tens of frames.  When ``executor`` is ``None`` we fall
    back to the original sequential implementation, which is what
    in-process / unit-test callers want.
    """
    if executor is None:
        if isinstance(obj, Mapping):
            return _decompress_mapping(obj)
        if isinstance(obj, list):
            return [decompress_images_from_wire(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(decompress_images_from_wire(item) for item in obj)
        return obj

    # Parallel path: two passes.  Pass 1 collects ``(future, target_dict,
    # restored_key, shape, dtype, jpeg_key, shape_key, dtype_key)``
    # tuples for every JPEG-encoded slot in the payload tree.  Pass 2
    # awaits each future and patches the result back into the tree.
    decoded = _clone_tree(obj)
    pending: list[_PendingJob] = []
    _collect_jpeg_jobs(decoded, pending, executor)
    for job in pending:
        decoded_value = job.future.result()
        job.target[job.image_key] = decoded_value
        for stale_key in job.stale_keys:
            job.target.pop(stale_key, None)
    return decoded


def _compress_mapping(mapping: Mapping[Any, Any], *, quality: int) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    for key, value in mapping.items():
        if _is_image_key(key):
            encoded = _encode_image_field(value, quality=quality)
            if encoded is not None:
                jpeg_key = str(key).replace("images", "jpeg")
                shape_key = str(key).replace("images", "shape")
                dtype_key = str(key).replace("images", "dtype")
                out[jpeg_key] = encoded["jpeg"]
                out[shape_key] = encoded["shape"]
                out[dtype_key] = encoded["dtype"]
                continue
        out[key] = compress_images_for_wire(value, quality=quality)
    return out


def _decompress_mapping(mapping: Mapping[Any, Any]) -> dict[Any, Any]:
    out: dict[Any, Any] = {key: decompress_images_from_wire(value) for key, value in mapping.items()}
    for key in list(out.keys()):
        if not isinstance(key, str) or "jpeg" not in key:
            continue
        shape_key = key.replace("jpeg", "shape")
        dtype_key = key.replace("jpeg", "dtype")
        if shape_key not in out or dtype_key not in out:
            continue
        restored_key = key.replace("jpeg", "images")
        out[restored_key] = _decode_image_field(
            out[key],
            shape=out[shape_key],
            dtype=out[dtype_key],
        )
        out.pop(key)
        out.pop(shape_key)
        out.pop(dtype_key)
    return out


def _is_image_key(key: Any) -> bool:
    return isinstance(key, str) and "images" in key and "depth" not in key


def _encode_image_field(value: Any, *, quality: int) -> dict[str, Any] | None:
    if _is_image_array(value):
        return _encode_single_image(value, quality=quality)
    if isinstance(value, Mapping):
        encoded_items: dict[Any, dict[str, Any]] = {}
        for item_key, item_value in value.items():
            if not _is_image_array(item_value):
                return None
            encoded_items[item_key] = _encode_single_image(item_value, quality=quality)
        if not encoded_items:
            return None
        return {
            "jpeg": {item_key: encoded["jpeg"] for item_key, encoded in encoded_items.items()},
            "shape": {item_key: encoded["shape"] for item_key, encoded in encoded_items.items()},
            "dtype": {item_key: encoded["dtype"] for item_key, encoded in encoded_items.items()},
        }
    return None


def _decode_image_field(value: Any, *, shape: Any, dtype: Any) -> Any:
    if isinstance(value, Mapping):
        if not isinstance(shape, Mapping) or not isinstance(dtype, Mapping):
            raise ValueError("Compressed image map requires matching shape and dtype maps")
        return {
            item_key: _decode_single_image(
                item_value,
                shape=shape[item_key],
                dtype=dtype[item_key],
            )
            for item_key, item_value in value.items()
        }
    return _decode_single_image(value, shape=shape, dtype=dtype)


def _is_image_array(value: Any) -> bool:
    return (
        isinstance(value, np.ndarray)
        and value.dtype == np.uint8
        and value.ndim == 3
        and value.shape[-1] in _IMAGE_CHANNELS
    )


def _encode_single_image(image: np.ndarray, *, quality: int) -> dict[str, Any]:
    pil_image = Image.fromarray(image)
    if pil_image.mode == "RGBA":
        pil_image = pil_image.convert("RGB")
    jpeg_buffer = io.BytesIO()
    pil_image.save(jpeg_buffer, format="JPEG", quality=quality)
    return {
        "jpeg": jpeg_buffer.getvalue(),
        "shape": tuple(image.shape),
        "dtype": str(image.dtype),
    }


def _decode_single_image(jpeg_bytes: Any, *, shape: Any, dtype: Any) -> np.ndarray:
    if not isinstance(jpeg_bytes, (bytes, bytearray)):
        raise TypeError(f"JPEG image payload must be bytes, got {type(jpeg_bytes).__name__}")
    jpeg_buffer = io.BytesIO(jpeg_bytes)
    reconstructed = np.array(Image.open(jpeg_buffer))
    expected_shape = tuple(shape)
    if reconstructed.shape != expected_shape and len(expected_shape) == 3 and expected_shape[-1] == 4:
        alpha = np.full((*reconstructed.shape[:2], 1), 255, dtype=reconstructed.dtype)
        reconstructed = np.concatenate([reconstructed, alpha], axis=-1)
    return reconstructed.astype(np.dtype(dtype), copy=False)


# ---------------------------------------------------------------------- #
# Parallel-decode plumbing
# ---------------------------------------------------------------------- #


class _PendingJob:
    """A JPEG decode dispatched onto an Executor.

    ``target`` is the dict being patched in-place; once ``future``
    resolves we write the decoded ndarray (or per-camera dict thereof)
    to ``target[image_key]`` and drop the stale ``jpeg/shape/dtype``
    keys.
    """

    __slots__ = ("future", "target", "image_key", "stale_keys")

    def __init__(self, future, target, image_key, stale_keys):
        self.future = future
        self.target = target
        self.image_key = image_key
        self.stale_keys = stale_keys


def _clone_tree(obj: Any) -> Any:
    """Shallow-clone the dict/list/tuple spine so we can patch in place
    without mutating the caller's payload."""
    if isinstance(obj, Mapping):
        return {k: _clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_tree(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tree(item) for item in obj)
    return obj


def _collect_jpeg_jobs(node: Any, pending: list[_PendingJob], executor: Executor) -> None:
    if isinstance(node, dict):
        # Schedule decodes for any JPEG triple at this level.
        for key in list(node.keys()):
            if not isinstance(key, str) or "jpeg" not in key:
                continue
            shape_key = key.replace("jpeg", "shape")
            dtype_key = key.replace("jpeg", "dtype")
            if shape_key not in node or dtype_key not in node:
                continue
            image_key = key.replace("jpeg", "images")
            jpeg_value = node[key]
            shape = node[shape_key]
            dtype = node[dtype_key]
            future: Future  # of a per-camera dict, or of one image
            if isinstance(jpeg_value, Mapping):
                future = executor.submit(
                    _decode_per_camera_map_in_executor,
                    dict(jpeg_value),
                    dict(shape),
                    dict(dtype),
                )
            else:
                future = executor.submit(
                    _decode_single_image,
                    jpeg_value,
                    shape=shape,
                    dtype=dtype,
                )
            pending.append(
                _PendingJob(
                    future=future,
                    target=node,
                    image_key=image_key,
                    stale_keys=(key, shape_key, dtype_key),
                )
            )
        # Recurse into remaining children.
        for k, v in list(node.items()):
            if not isinstance(k, str) or "jpeg" not in k:
                _collect_jpeg_jobs(v, pending, executor)
    elif isinstance(node, list):
        for item in node:
            _collect_jpeg_jobs(item, pending, executor)
    elif isinstance(node, tuple):
        for item in node:
            _collect_jpeg_jobs(item, pending, executor)


def _decode_per_camera_map_in_executor(
    jpeg_map: dict,
    shape_map: dict,
    dtype_map: dict,
) -> dict:
    """Decode a ``{camera: jpeg_bytes}`` map back to ``{camera: ndarray}``.

    Runs on an Executor worker; we keep the per-camera decodes
    sequential here because PIL parallelism within a single map is
    rarely worth the overhead, and the outer collector already
    submits independent maps to different workers.
    """
    return {
        camera: _decode_single_image(
            jpeg_map[camera],
            shape=shape_map[camera],
            dtype=dtype_map[camera],
        )
        for camera in jpeg_map
    }
