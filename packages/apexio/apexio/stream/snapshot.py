"""Read-only stream snapshot helpers used by trigger and Cognition-Sys2 callers; no model or task logic."""

from __future__ import annotations

import base64
import math

import numpy as np

__all__ = [
    "collect_frames_at",
    "control_key",
    "extract_clip",
    "latest_images",
    "latest_value",
    "measure_base_arrival",
]


def latest_value(stream, channel: str):
    item = stream.latest(channel)
    return None if item is None else item.value


def control_key(stream):
    session, goal, lane = (latest_value(stream, c) for c in ("meta.session", "control.goal", "control.lane"))
    return (
        (session or {}).get("id"),
        getattr(goal, "epoch", None),
        getattr(lane, "source", None),
        getattr(lane, "issuer", None),
        getattr(lane, "cmd_id", None),
    )


def measure_base_arrival(stream, skill: str | None):
    """Measured base pose vs a navigation skill's ``arrival`` (``meta.skills.arrivals``); None when unknown."""
    spec = (latest_value(stream, "meta.skills.arrivals") or {}).get(skill)
    obs = latest_value(stream, "obs.state")
    if not spec or obs is None:
        return None
    a, b = spec["slice"]
    x, y, yaw = (float(v) for v in np.asarray(obs.state, dtype=float).reshape(-1)[a:b])
    tx, ty, tyaw = (float(v) for v in spec["target"])
    distance, yaw_error = math.hypot(x - tx, y - ty), abs(math.remainder(yaw - tyaw, math.tau))
    return {
        "skill": skill,
        "base_now": [round(x, 3), round(y, 3), round(yaw, 3)],
        "base_done": [tx, ty, tyaw],
        "distance_m": round(distance, 3),
        "yaw_error_rad": round(yaw_error, 3),
        "reached": distance <= spec["tolerance"] and yaw_error <= spec["rotation_tolerance"],
    }


def latest_images(stream) -> list[dict]:
    """One latest JPEG per camera, labelled with its age behind the latest measured state.

    Both timestamps are control receive times, so the age is free of reader clock skew.
    """
    parts: list[dict] = []
    state = stream.latest("obs.state")
    for channel in sorted(stream.match("obs.image.*")):
        item = stream.latest(channel)
        if item is None:
            continue
        frame = item.value
        age = "" if state is None else f", {max(0, state.timestamp_ns - item.timestamp_ns) / 1e9:.1f} s old"
        parts.extend([{"type": "text", "text": f"Camera {frame.camera}{age}"}, _jpeg(frame)])
    return parts


def extract_clip(stream, channel: str, since_ns: int, n: int = 4) -> list[dict]:
    """Up to n frames of one camera from since_ns on, oldest first; first and last are always kept."""
    items = [i for i in stream.channel(channel).slice_steps(0, 2**62) if i.timestamp_ns >= since_ns]
    if len(items) > n > 1:
        items = [items[round(k * (len(items) - 1) / (n - 1))] for k in range(n)]
    return _frames(items)


def collect_frames_at(stream, channel: str, timestamps_ns) -> list[dict]:
    """The frames of one camera recorded at exactly these timestamps_ns, oldest first (evicted ones are skipped)."""
    wanted = set(timestamps_ns)
    return _frames([i for i in stream.channel(channel).slice_steps(0, 2**62) if i.timestamp_ns in wanted])


def _frames(items) -> list[dict]:
    parts: list[dict] = []
    for item in items:
        age = (items[-1].timestamp_ns - item.timestamp_ns) / 1e9
        parts.extend(
            [
                {"type": "text", "text": f"Frame {item.value.camera}, {age:.1f} s before the last frame"},
                _jpeg(item.value),
            ]
        )
    return parts


def _jpeg(frame) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(frame.jpeg).decode("ascii")},
    }
