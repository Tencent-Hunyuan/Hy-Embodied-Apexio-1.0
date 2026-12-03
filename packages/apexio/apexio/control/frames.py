"""Every frame the client reports -> ``obs.frame`` (rules in ``ObsFrame``), images -> ``obs.image.<cam>`` (JPEG
encoded on a side thread).
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Mapping
from typing import Any

import numpy as np

from apexio.stream import ObsFrame, ObsImage, Stream


class ImageTap:
    """Head frame images -> JPEG -> ``obs.image.<cam>``, encoded on a side thread."""

    def __init__(self, stream: Stream) -> None:
        self.stream = stream
        self._q: queue.Queue = queue.Queue(maxsize=4)
        self._th = threading.Thread(target=self._run, name="apexio-image-tap", daemon=True)
        self._closed = threading.Event()
        self._th.start()
        self.dropped = 0

    def offer(self, step: int, images: Mapping[str, Any]) -> None:
        if self._closed.is_set() or not images:
            return
        session = self.stream.latest("meta.session")
        token = None if session is None else session.value.get("id")
        item = (step, {str(k): np.asarray(v) for k, v in images.items()}, token)
        while True:
            try:
                self._q.put_nowait(item)
                return
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass

    def _run(self) -> None:
        import cv2

        while not self._closed.is_set():
            item = self._q.get()
            if item is None:
                break
            step, imgs, token = item
            session = self.stream.latest("meta.session")
            if token != (None if session is None else session.value.get("id")):
                continue
            for cam, arr in imgs.items():
                if arr.ndim != 3 or arr.shape[-1] != 3:
                    continue
                channel = self.stream.channel(f"obs.image.{cam}")
                generation = channel.generation
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    channel.put(
                        step,
                        ObsImage(camera=cam, jpeg=buf.tobytes(), shape=tuple(arr.shape)),
                        expected_generation=generation,
                    )

    def close(self) -> None:
        self._closed.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._q.put_nowait(None)
        self._th.join(timeout=3.0)


class FrameLog:
    """The only write point of ``obs.frame``: records each step once, tracks latest-step revisions and conflicts."""

    def __init__(self, stream: Stream, image_tap: ImageTap | None) -> None:
        self.stream, self.image_tap = stream, image_tap
        self._seen: dict[int, tuple] = {}
        self.last: int | None = None
        self.conflicts = 0

    def went_back(self, head: int) -> bool:
        return self.last is not None and head < self.last

    def clear(self) -> None:
        self._seen.clear()
        self.last = None

    def record(self, frames: list, steps: tuple, stamps: tuple, *, request_id: str, timestamp_ns: int) -> dict:
        head = steps[-1]
        counts = {"new": 0, "revised": 0, "conflict": 0, "seen": 0}
        for f, step, ts in zip(frames, steps, stamps):
            state = np.asarray(f["state"], dtype=np.float32).reshape(-1)
            ex = f.get("executed_action")
            executed = None if ex is None else np.asarray(ex, dtype=np.float32).reshape(-1)
            sig = (ts, state.tobytes(), None if executed is None else executed.tobytes())
            cams = tuple(sorted(str(k) for k in (f.get("images") or {})))
            kind, rev = self._revision(step, sig, cams, f)
            counts[kind] += 1
            if kind in ("conflict", "seen"):
                continue
            self._seen[step] = (sig, rev, set(cams))
            self.last = step if self.last is None else max(self.last, step)
            self.stream.put(
                "obs.frame",
                step,
                ObsFrame(
                    client_timestamp_ns=int(ts),
                    state=state,
                    executed=executed,
                    cameras=cams,
                    request_id=request_id,
                    request_step=int(head),
                    revision=rev,
                ),
                timestamp_ns=timestamp_ns,
            )
            if self.image_tap is not None and cams:
                self.image_tap.offer(step, f.get("images") or {})
        keep = max(64, 4 * len(frames))
        if len(self._seen) > keep:
            for s in sorted(self._seen)[:-keep]:
                del self._seen[s]
        self.conflicts += counts["conflict"]
        return {"frames_new": counts["new"], "frames_revised": counts["revised"], "frame_conflicts": counts["conflict"]}

    def _revision(self, step: int, sig: tuple, cams: tuple, f: Mapping[str, Any]) -> tuple[str, int]:
        prev = self._seen.get(step)
        if prev is None:
            if self.last is not None and step < self.last:
                return "conflict", -1
            return "new", 0
        if prev[0] == sig:
            extra = tuple(c for c in cams if c not in prev[2])
            if extra and self.image_tap is not None:
                imgs = f.get("images") or {}
                self.image_tap.offer(step, {c: imgs[c] for c in extra})
                self._seen[step] = (prev[0], prev[1], prev[2] | set(extra))
            return "seen", -1
        if step == self.last:
            return "revised", prev[1] + 1
        return "conflict", -1
