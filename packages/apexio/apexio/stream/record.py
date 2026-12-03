"""StreamRecorder: subscribes to channels and writes them to disk. It is just an ordinary reader of the stream."""

from __future__ import annotations

import dataclasses
import fnmatch
import threading
import time
from collections.abc import Iterable

from apexio.stream.bus import Stream
from apexio.stream.store import SessionWriter
from apexio.stream.types import ObsImage

FLUSH_S = 1.0


def shrink(img: ObsImage, long_side: int) -> ObsImage:
    """Re-encode so the long side is at most ``long_side``; never upscales. Undecodable images are kept as they are."""
    import cv2
    import numpy as np

    arr = cv2.imdecode(np.frombuffer(img.jpeg, np.uint8), cv2.IMREAD_COLOR)
    if arr is None or max(arr.shape[:2]) <= long_side:
        return img
    k = long_side / max(arr.shape[:2])
    arr = cv2.resize(arr, (round(arr.shape[1] * k), round(arr.shape[0] * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 85])  # same quality as ImageTap
    return dataclasses.replace(img, jpeg=buf.tobytes(), shape=(*arr.shape[:2], 3)) if ok else img


class StreamRecorder:
    def __init__(
        self,
        stream: Stream,
        path,
        *,
        exclude: Iterable[str] = (),
        features: bool = False,
        image_long_side: int = 0,
        poll_s: float = 0.02,
        meta: dict | None = None,
    ) -> None:
        self.stream = stream
        self.writer = SessionWriter(path, meta=meta)
        self.exclude = tuple(exclude) + (
            () if features else ("policy.vision*",)
        )  # VisionFeature is huge: opt in with features=True
        self.image_long_side = int(image_long_side)  # 0: record images as they are
        self.poll_s = poll_s
        self._cursors: dict = {}
        self.gaps: dict[str, int] = {}  # channel -> number of times items were lost by reading too slowly
        self.skipped: dict[str, int] = {}  # channel -> number of items skipped because they could not be serialized
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _wanted(self, name: str) -> bool:
        return not any(fnmatch.fnmatchcase(name, p) for p in self.exclude)

    def _attach_new(self) -> None:
        for name in self.stream.channels():
            if name not in self._cursors and self._wanted(name):
                self._cursors[name] = self.stream.channel(name).cursor("start", name="recorder")

    def drain(self) -> int:
        self._attach_new()
        n = 0
        for name, cur in self._cursors.items():
            items = cur.poll()
            if cur.gap:
                self.gaps[name] = self.gaps.get(name, 0) + 1
                cur.gap = False
            for item in items:
                try:
                    if self.image_long_side > 0 and isinstance(item.value, ObsImage):
                        item = dataclasses.replace(item, value=shrink(item.value, self.image_long_side))
                    self.writer.append(name, item)
                except (TypeError, ValueError):  # not a contract object: skip it, the recording thread must not die
                    self.skipped[name] = self.skipped.get(name, 0) + 1
                    continue
                n += 1
        return n

    def _run(self) -> None:
        next_flush = time.monotonic() + FLUSH_S
        while not self._stop.is_set():
            if self.drain() == 0:
                self._stop.wait(self.poll_s)
            if time.monotonic() >= next_flush:
                self.writer.flush()
                next_flush = time.monotonic() + FLUSH_S
        self.drain()

    def start(self) -> StreamRecorder:
        self._thread = threading.Thread(target=self._run, name="apexio-recorder", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.drain()
        self.writer.close()
