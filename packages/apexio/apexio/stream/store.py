"""Reading and writing a session directory (shared by recording / replay / inspect).

Layout::

    <dir>/session.json           metadata
    <dir>/<channel>.mpk          the items of that channel, consecutive packb of {seq, step, timestamp_ns, value}
"""

from __future__ import annotations

import dataclasses
import heapq
import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from apexio.errors import StreamFormatError
from apexio.stream import serialization
from apexio.stream.types import SCHEMA_VERSION, Item, VisionFeature

META = "session.json"
EXT = ".mpk"


def _fname(channel: str) -> str:
    return channel.replace("/", "_") + EXT


class SessionWriter:
    def __init__(self, path: str | os.PathLike, *, meta: dict | None = None) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        old = self.path / META
        if old.exists():  # appending to a directory of another format would stamp its old files with this one
            fmt = json.loads(old.read_text(encoding="utf-8")).get("format")
            if fmt != SCHEMA_VERSION[0]:
                raise StreamFormatError(f"{self.path} holds a format {fmt} recording; record into another directory")
        self._files: dict[str, IO[bytes]] = {}
        self._lock = threading.Lock()
        self._meta = {"created": time.time(), "format": SCHEMA_VERSION[0], **(meta or {})}
        self._counts: dict[str, int] = {}
        self._write_meta()

    def append(self, channel: str, item: Item) -> None:
        d = serialization.item_to_dict(item)
        if isinstance(item.value, VisionFeature):  # ~590 KB per item in fp16; int8 halves it, vision_error moves < 2e-4
            # Quant8 is a marker the encoder reads, not a float array
            d["value"] = dataclasses.replace(item.value, features=serialization.Quant8(item.value.features))  # type: ignore[arg-type]
        blob = serialization.packb(d)
        with self._lock:
            f = self._files.get(channel)
            if f is None:
                f = open(self.path / _fname(channel), "ab")
                self._files[channel] = f
            f.write(blob)
            self._counts[channel] = self._counts.get(channel, 0) + 1

    def flush(self) -> None:
        with self._lock:
            for f in self._files.values():
                f.flush()

    def close(self) -> None:
        with self._lock:
            for f in self._files.values():
                f.close()
            self._files.clear()
        self._meta["channels"] = dict(self._counts)
        self._meta["closed"] = time.time()
        self._write_meta()

    def _write_meta(self) -> None:
        (self.path / META).write_text(json.dumps(self._meta, ensure_ascii=False, indent=2), encoding="utf-8")


class SessionReader:
    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"session dir not found: {self.path}")
        fmt = self.meta().get("format")
        if fmt != SCHEMA_VERSION[0]:
            raise StreamFormatError(
                f"{self.path}: recording format {fmt}, this reader reads format {SCHEMA_VERSION[0]}"
            )

    def meta(self) -> dict:
        p = self.path / META
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def channels(self) -> list[str]:
        named = set(self.meta().get("channels", {}))
        files = {p.name[: -len(EXT)] for p in self.path.glob("*" + EXT)}
        return sorted(named | {f for f in files if f not in {_fname(n)[: -len(EXT)] for n in named}})

    def iter(self, channel: str) -> Iterator[Item]:
        p = self.path / _fname(channel)
        if not p.exists():
            return
        un = serialization.StreamUnpacker()
        with open(p, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                un.feed(chunk)
                for d in un:
                    yield serialization.dict_to_item(d)

    def sessions(self) -> list[tuple[object, int]]:
        """The client sessions in the recording: ``[(id, start timestamp_ns)]``, sorted by time. Empty when there is
        no ``meta.session``."""
        out: list[tuple[object, int]] = []
        for it in self.iter("meta.session"):
            sid = it.value.get("id") if isinstance(it.value, dict) else None
            if not out or out[-1][0] != sid:
                out.append((sid, it.timestamp_ns))
        return sorted(out, key=lambda x: x[1])

    def iter_merged(self, channels: list[str] | None = None) -> Iterator[tuple[str, Item]]:
        """Merge all channels by timestamp_ns (ties are sorted stably by channel name)."""
        names = channels if channels is not None else self.channels()

        def gen(name: str):
            for it in self.iter(name):
                yield (it.timestamp_ns, name, it.seq), name, it

        for _, name, it in heapq.merge(*(gen(n) for n in names), key=lambda x: x[0]):
            yield name, it
