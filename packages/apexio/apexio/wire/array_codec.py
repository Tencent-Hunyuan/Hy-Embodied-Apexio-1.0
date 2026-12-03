"""msgpack with numpy arrays: the shared array codec of the policy protocol, the stream (hub, recordings) and the
Cognition-Sys1 link. Robot Protocol v2 keeps its own (``apexio.wire.robot.codec``, frozen with the robot protocol).

An array travels as ``{"__nd__": true, "d": dtype.str, "s": shape, "b": raw bytes}``. ``Quant8(arr)`` marks a float
array for lossy int8 (one scale per last-axis row): ``{"__q8__": true, "d", "s", "q": int8 bytes, "k": float32
scales}``, decoded back to the original dtype. Numpy scalars travel as plain numbers.
"""

from __future__ import annotations

from typing import Any

import msgpack
import numpy as np

ND, Q8 = "__nd__", "__q8__"
NOT_AN_ARRAY = object()


class Quant8:
    """Marks an array for lossy int8 encoding (one scale per last-axis row); it is decoded back to the original
    dtype."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = arr


def encode(obj: Any) -> Any:
    """An array / numpy scalar / ``Quant8`` -> its msgpack form; anything else -> ``NOT_AN_ARRAY``."""
    if isinstance(obj, Quant8):
        a = obj.arr
        if a.ndim and np.issubdtype(a.dtype, np.floating) and np.isfinite(a).all():
            rows = a.astype(np.float32).reshape(-1, a.shape[-1])
            scale = np.abs(rows).max(-1, keepdims=True) / 127
            scale[scale == 0] = 1
            return {
                Q8: True,
                "d": a.dtype.str,
                "s": list(a.shape),
                "q": np.round(rows / scale).astype(np.int8).tobytes(),
                "k": scale.astype(np.float32).tobytes(),
            }
        obj = a  # non-finite / non-float: keep it lossless
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            raise TypeError("object-dtype arrays are not serializable")
        arr = np.ascontiguousarray(obj)
        return {ND: True, "d": arr.dtype.str, "s": list(arr.shape), "b": arr.tobytes()}
    if isinstance(obj, np.generic):
        return obj.item()
    return NOT_AN_ARRAY


def decode(d: dict) -> Any:
    """msgpack ``object_hook``: an encoded array -> ndarray (writable copy); any other map unchanged."""
    if Q8 in d:
        q = np.frombuffer(d["q"], dtype=np.int8).reshape(-1, d["s"][-1])
        return (q * np.frombuffer(d["k"], dtype=np.float32).reshape(-1, 1)).reshape(d["s"]).astype(np.dtype(d["d"]))
    if ND in d:
        return np.frombuffer(d["b"], dtype=np.dtype(d["d"])).reshape(d["s"]).copy()
    return d


def _default(obj: Any) -> Any:
    out = encode(obj)
    if out is NOT_AN_ARRAY:
        raise TypeError(f"cannot serialize {type(obj)!r}")
    return out


def packb(obj: Any) -> bytes:
    return msgpack.packb(obj, default=_default, use_bin_type=True)


def unpackb(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=decode, raw=False, strict_map_key=False)
