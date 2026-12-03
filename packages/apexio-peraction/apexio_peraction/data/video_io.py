"""``decode_video_frames``: the frames a LeRobot v3 reader asks of an mp4, decoded with PyAV.

A repacked ``file-NNN.mp4`` holds many episodes, so decoding from frame 0 would dominate a worker's time: the decoder
seeks to the keyframe before the first wanted frame and decodes forward, about one GOP of work. Only this module
decodes video (PIL, PyAV, cv2, numpy, ``apexio.wire.policy``), so every reader imports it without side effects.
"""

from __future__ import annotations

import logging
import os
import time

import cv2
import numpy as np
from PIL import Image

from apexio.wire.policy import fit_image

logger = logging.getLogger(__name__)

# One resize thread per process: cv2's own pool would multiply with the DataLoader workers (128 per node).
cv2.setNumThreads(1)

# libav writes per-frame noise to stderr ("Unknown OBU type 0", hwaccel probes); silence it where it starts. Importing
# torchvision (<= 0.25) later sets libav back to ERROR, and its records still reach the "libav.*" loggers: cap those
# as well. A decode that fails still raises.
try:
    import av as _av

    _av.logging.set_level(_av.logging.FATAL)
except Exception:
    pass
logging.getLogger("libav").setLevel(logging.CRITICAL)

ATTEMPTS = 3  # a read from a shared file system can come back short for a moment: reopen before giving up
# Frames to seek before the first wanted one: FAST_SEEK_MARGIN first, SEEK_MARGIN when that lands past a wanted
# frame. B-frame reordering puts a keyframe's dts a few frames before its pts, so a small margin alone can land on the
# keyframe after the target (HEVC with a GOP of 250) and fall back to decoding the whole prefix; a dense-GOP stream
# (AV1 with a keyframe every 2 frames) would decode ~SEEK_MARGIN frames for nothing with the large one.
FAST_SEEK_MARGIN = 2
SEEK_MARGIN = 32
# Codec threads per decoder. libav's auto (None, one per core) lets dav1d start ~nproc threads and frame buffers per
# open file, which thrashes with many decoders on a big node: on 384 cores with 128 DataLoader workers it cost 3x in
# samples/s (load 400, 34% sys), while 1, 2 and 4 measured the same. APEXIO_PERACTION_DECODE_THREADS=0 is libav's auto.
DECODE_THREADS: int | None = int(os.environ.get("APEXIO_PERACTION_DECODE_THREADS", "2")) or None


class _FallbackLog:
    """A seek that misses falls back to decoding from frame 0, which is slow; many of them point at bad pts metadata
    or a broken keyframe interval. The first 20 are logged, then every 100th."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, path: str, first: int, last: int, why: str) -> None:
        self.count += 1
        if self.count <= 20 or self.count % 100 == 0:
            logger.warning("video_io seek-fallback #%d: %s frames=[%d..%d] reason=%s", self.count, path, first, last,
                           why)  # fmt: skip


_fallback = _FallbackLog()


def decode_video_frames(video_path: str, frame_indices: list[int], height: int, width: int) -> list[Image.Image]:
    """The frames ``frame_indices`` of ``video_path``, in that order, each center-cropped to the ``height:width``
    aspect and resized (``apexio.wire.policy.fit_image``, the function deployment resizes with).

    No other decoder is tried (decord, cv2): the mp4s are stream copies of checked encodes, and a PyAV failure is a bug
    to see. A failed decode reopens the file, ``ATTEMPTS`` times in all, with a growing pause, then raises.
    """
    for attempt in range(1, ATTEMPTS + 1):
        final = attempt == ATTEMPTS
        try:
            return _decode(video_path, frame_indices, height, width, final=final)
        except Exception as e:
            if final:
                raise
            logger.warning("video_io: attempt %d/%d on %s failed (%s: %s); reopening", attempt, ATTEMPTS, video_path,
                           type(e).__name__, e)  # fmt: skip
            time.sleep(2 ** (attempt - 1))
    raise AssertionError("unreachable")


def _decode(path: str, indices: list[int], height: int, width: int, *, final: bool) -> list[Image.Image]:
    if not indices:
        return []
    import av

    wanted, first, last = set(indices), min(indices), max(indices)
    container = av.open(path, options={"hwaccel": "none"})
    try:
        stream = container.streams.video[0]
        if DECODE_THREADS is not None:
            stream.codec_context.thread_count = DECODE_THREADS
        pts_step = stream.duration / stream.frames if stream.frames and stream.duration and stream.frames > 0 else None
        beyond_end = bool(stream.frames) and last >= stream.frames  # an episode longer than its video
        positioned, seek_error, frames = _seek_and_decode(container, stream, wanted, last, pts_step, beyond_end)
        if positioned and not beyond_end and not wanted <= frames.keys():
            # pts rounding can be off by one frame; decode from the start instead. A wanted frame past the file's end
            # is not found that way either, hence the beyond_end exception.
            if not frames and not final:  # nothing at all decoded: a short or corrupt read, worth reopening
                raise RuntimeError(f"seek decoded none of frames {sorted(wanted)} in {path}")
            _fallback(path, first, last, f"missed_targets (got {sorted(frames)} of {sorted(wanted)})")
            container.seek(0, stream=stream, backward=True, any_frame=False)
            positioned, frames = False, {}
        elif not positioned and seek_error is not None:
            _fallback(path, first, last, f"seek_raised: {type(seek_error).__name__}: {seek_error}")
        if not positioned:
            frames = _by_position(container, stream, wanted, last)
    finally:
        container.close()
    missing = wanted - frames.keys()
    if missing:
        raise RuntimeError(f"missing frames {missing} in {path}")
    return [Image.fromarray(fit_image(frames[i], height, width)) for i in indices]


def _seek_and_decode(container, stream, wanted: set, last: int, pts_step: float | None, beyond_end: bool) -> tuple:
    """Seek a short, then a longer margin before the first wanted frame and decode by pts:
    ``(positioned, the seek's error, frames)``. Not positioned: no pts step, frame 0 wanted, or both seeks raised."""
    import av

    first = min(wanted)
    frames: dict[int, np.ndarray] = {}
    positioned, seek_error = False, None
    if pts_step and first > 0:
        for margin in (FAST_SEEK_MARGIN, SEEK_MARGIN):
            try:
                container.seek(max(0, int((first - margin) * pts_step)), stream=stream, backward=True,
                               any_frame=False)  # fmt: skip
            except av.FFmpegError as e:
                seek_error = e
                continue
            positioned, seek_error = True, None
            frames = _by_pts(container, stream, wanted, last, pts_step)
            if beyond_end or wanted <= frames.keys():
                break
    return positioned, seek_error, frames


def _by_pts(container, stream, wanted: set, last: int, pts_step: float) -> dict[int, np.ndarray]:
    """Decode from where the container is, numbering frames by their pts, up to frame ``last``."""
    out: dict[int, np.ndarray] = {}
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        index = int(round(frame.pts / pts_step))
        if index in wanted:
            out[index] = frame.to_ndarray(format="rgb24")
        if index >= last:
            break
    return out


def _by_position(container, stream, wanted: set, last: int) -> dict[int, np.ndarray]:
    """Decode from the start of the stream, numbering frames by their position, up to frame ``last``."""
    out: dict[int, np.ndarray] = {}
    for index, frame in enumerate(container.decode(stream)):
        if index in wanted:
            out[index] = frame.to_ndarray(format="rgb24")
        if index >= last:
            break
    return out


__all__ = ["decode_video_frames"]
