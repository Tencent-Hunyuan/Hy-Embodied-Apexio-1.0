"""msgpack encoding and decoding (shared by cross-process transport and writing to disk).

* numpy arrays / numpy scalars / ``Quant8``: ``apexio.wire.array_codec`` (the same encoding as the policy protocol);
* dataclasses (registered in ``types.REGISTRY``) round-trip automatically;
* tuple fields are restored to tuple by their annotation when decoding.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import msgpack

from apexio.stream.types import REGISTRY, Item
from apexio.wire import array_codec
from apexio.wire.array_codec import Quant8

__all__ = ["Quant8", "StreamUnpacker", "dict_to_item", "item_to_dict", "packb", "unpackb"]

_DC = "__dc__"


def _default(obj: Any) -> Any:
    try:
        out = array_codec.encode(obj)
    except TypeError as exc:
        raise TypeError(f"apexio.stream.serialization: {exc}") from None
    if out is not array_codec.NOT_AN_ARRAY:
        return out
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        d = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
        d[_DC] = type(obj).__name__
        return d
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, memoryview):
        return bytes(obj)
    raise TypeError(f"apexio.stream.serialization: cannot serialize {type(obj)!r}")


def _restore_tuple_fields(cls: type, kwargs: dict) -> dict:
    for f in dataclasses.fields(cls):
        v = kwargs.get(f.name)
        if isinstance(v, list) and "tuple" in str(f.type).lower():
            kwargs[f.name] = tuple(v)
    return kwargs


def _hook(d: dict) -> Any:
    out = array_codec.decode(d)
    if out is not d:
        return out
    name = d.get(_DC)
    if name is not None:
        cls = REGISTRY.get(name)
        if cls is not None:
            names = {f.name for f in dataclasses.fields(cls)}
            kwargs = {k: v for k, v in d.items() if k in names}  # fields a newer minor added are ignored
            return cls(**_restore_tuple_fields(cls, kwargs))
    return d


def packb(obj: Any) -> bytes:
    return msgpack.packb(obj, default=_default, use_bin_type=True)


def unpackb(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=_hook, raw=False, strict_map_key=False)


def item_to_dict(item: Item) -> dict:
    return {"seq": item.seq, "step": item.step, "timestamp_ns": item.timestamp_ns, "value": item.value}


def dict_to_item(d: dict) -> Item:
    return Item(int(d["seq"]), int(d["step"]), int(d["timestamp_ns"]), d["value"])


class StreamUnpacker:
    """Restores objects one by one from a byte stream (a file on disk is a concatenation of consecutive packb)."""

    def __init__(self) -> None:
        self._u = msgpack.Unpacker(object_hook=_hook, raw=False, strict_map_key=False)

    def feed(self, data: bytes) -> None:
        self._u.feed(data)

    def __iter__(self):
        return iter(self._u)
