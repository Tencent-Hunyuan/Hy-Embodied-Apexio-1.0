"""What a run's training data says about deploying it, written beside the weights and served by ``apexio-peraction serve core`` at
``GET /info``: the robot side of a split deployment reads it there instead of asking for the training data.

``deploy_info.json`` holds, all in the dataset's own units and order (what a client sends as ``state``):

* ``instructions``: every task text with its episode count, most episodes first (prompts are sent byte for byte);
* ``fps``, ``step``, ``target_fps``: the dataset's rate, the learned step in frames, the rate it gives;
* ``state_range`` per state field: per-dim min / max / q01 / q99 over all frames;
* ``start_state`` per state field: per-dim min / max / mean over the episodes' first frames;
* ``action_step_q999`` per action field: per-dim 99.9th percentile of ``|action[t + step] - action[t]|`` within
  episodes, the motion of one learned step (a client's per-step limit starts near 1.5 x it);
* ``action_lead_s`` per action field the state has too: how far the action leads the measured state, seconds
  (``action_leads``): 0 when the action is the next state, the collecting controller's delay when it is the command
  that robot was sent. A client leads by its own robot's delay minus this;
* ``gripper_grasps`` per gripper and instruction: how the demonstrations grasp (``gripper_grasps``): the level each
  grasp holds at, how steady, how long closing and opening take, how fast each hand moves meanwhile. A client's
  grasp logic is designed from it (docs/agent/deploy.md, "The gripper logic");
* ``video_size`` per camera: ``[height, width]`` as recorded;
* ``frames``: for the instructions with the most episodes, the first frame of one of their demonstrations, a JPEG in
  ``deploy_info_frames/``, to set the scene and the start pose against.

Training writes it into every new run directory; for a run trained before that:

    apexio-peraction data export-deploy-info --embodiment <name | yaml> --data-root <dataset> --out <run dir> [--target-fps 15]
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from apexio_peraction.data.embodiment import Embodiment

logger = logging.getLogger(__name__)

DEPLOY_INFO_FILE = "deploy_info.json"
FRAMES_DIR = "deploy_info_frames"
VERSION = 1
MAX_FRAMES = 16
FRAME_LONG_SIDE = 320
_FRAME_NAME = re.compile(r"^\d{2,3}\.jpg$")


def _rows(values: np.ndarray) -> list:
    return [round(float(x), 6) for x in np.asarray(values, dtype=np.float64).reshape(-1)]


def _per_field(fields, arrays: dict) -> dict:
    """``{field: {key: per-dim list}}`` from ``{key: [D] array}`` sliced by the embodiment's fields."""
    return {f.name: {k: _rows(v[f.start : f.stop]) for k, v in arrays.items()} for f in fields}


def video_size(feature: dict) -> list | None:
    shape, names = list(feature.get("shape") or ()), list(feature.get("names") or ())
    if "height" in names and "width" in names and len(names) == len(shape):
        return [int(shape[names.index("height")]), int(shape[names.index("width")])]
    if len(shape) == 3:
        return [int(shape[1]), int(shape[2])] if shape[0] == 3 and shape[2] != 3 else [int(shape[0]), int(shape[1])]
    return None


def read_vectors(root: Path, emb: Embodiment) -> tuple[np.ndarray, np.ndarray]:
    """Raw ``action`` / ``observation.state`` rows of the whole dataset, in frame-index order (no ``align``)."""
    actions, states, index = [], [], []
    for f in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        t = pq.read_table(f, columns=["action", "observation.state", "index"])
        for out, name, dim in ((actions, "action", emb.action_dim), (states, "observation.state", emb.state_dim)):
            col = t.column(name).combine_chunks()
            out.append(np.asarray(col.flatten().to_numpy(zero_copy_only=False), np.float32).reshape(len(col), dim))
        index.append(t.column("index").to_numpy())
    order = np.argsort(np.concatenate(index), kind="stable")
    return np.concatenate(actions)[order], np.concatenate(states)[order]


def _head_camera(emb: Embodiment):
    return next((c for c in emb.cameras if c.pretrain == "head"), emb.cameras[0])


def _residuals(a: np.ndarray, s: np.ndarray, bounds, k: int) -> tuple[float, int]:
    """Sum and count of ``||a[t] - s[t + k]||`` over the frames of every episode that have a ``t + k``."""
    total, n = 0.0, 0
    for lo, hi in bounds:
        if hi - lo > k:
            total += float(np.linalg.norm(a[lo : hi - k] - s[lo + k : hi], axis=1).sum())
            n += hi - lo - k
    return total, n


def _refine(errs: np.ndarray, k: int) -> float:
    """The minimum of a parabola through the errors around ``k``: a lead finer than one frame."""
    if 0 < k < len(errs) - 1:
        den = errs[k - 1] - 2 * errs[k] + errs[k + 1]
        if den > 0:
            return k + 0.5 * float(errs[k - 1] - errs[k + 1]) / float(den)
    return float(k)


def action_leads(
    emb: Embodiment, actions: np.ndarray, states: np.ndarray, bounds, fps: float, max_s: float = 1.0
) -> dict:
    """Per action field the state has too (same width): the shift that best aligns the action with the measured state.

    ``action[t]`` is compared with ``state[t + k]`` for every ``k`` up to ``max_s``, on positions only for a pose
    (xyz, metres) and on every dim otherwise. The action is the next state when ``k`` is 1; a command leads by the
    collecting controller's delay, ``(k - 1) / fps``. Returns ``{field: {lead_s, frames, residual, residual_next,
    motion, episodes}}``: ``frames`` the best ``k`` (finer than a frame), ``residual`` the mean distance there,
    ``residual_next`` at ``k = 1``, ``motion`` the mean per-frame motion of the state, ``episodes`` the best whole
    ``k`` of each episode in which the field moves (their spread is the lead's stability). A field that never moves
    has no lead: ``lead_s`` and ``frames`` None."""
    out = {}
    top = max(2, int(round(max_s * fps)))
    state_fields = {f.name: f for f in emb.state}
    for fa in emb.action:
        fs = state_fields.get(fa.name)
        if fs is None or fs.stop - fs.start != fa.stop - fa.start:
            continue
        width = 3 if fa.kind == "eef_pose" else fa.stop - fa.start
        a = actions[:, fa.start : fa.start + width].astype(np.float64)
        s = states[:, fs.start : fs.start + width].astype(np.float64)
        errs = _errors(a, s, bounds, top)
        per_episode = []
        for lo, hi in bounds:
            if _residuals(s, s, [(lo, hi)], 1)[0] > 0:
                per_episode.append(int(np.argmin(_errors(a, s, [(lo, hi)], top))))
        moved, n = _residuals(s, s, bounds, 1)
        k = int(np.argmin(errs))
        frames = _refine(errs, k) if moved > 0 else None
        out[fa.name] = {
            "lead_s": None if frames is None else round((frames - 1.0) / fps, 4) + 0.0,
            "frames": None if frames is None else round(frames, 3),
            "residual": float(errs[k]),
            "residual_next": float(errs[1]),
            "motion": moved / n if n else 0.0,
            "episodes": per_episode,
        }
    return out


def _grasps_of(c: np.ndarray, fps: float, hands: dict) -> list:
    """The grasps of one episode's closedness ``c``: ``[{hold, hold_std, close_s, open_s, close_mm_s, open_mm_s}]``,
    the durations from 10 to 90 % of the hold level (None where the episode starts or ends closed), every pose
    field's median speed over each."""
    if len(c) < 3 or np.ptp(c) < 0.1:
        return []
    closed = c > 0.5 * c.max()
    edges = np.flatnonzero(np.diff(np.r_[0, closed.astype(np.int8), 0]))
    out = []
    for s0, s1 in zip(edges[::2], edges[1::2]):
        if s1 - s0 < 0.3 * fps:
            continue
        inner = c[s0 + (s1 - s0) // 5 : s1 - (s1 - s0) // 5]
        hold = float(np.median(inner))
        low = np.flatnonzero(c[:s0] < 0.1 * hold)
        c10 = int(low[-1]) if len(low) else None
        c90 = s0 + int(np.argmax(c[s0:s1] >= 0.9 * hold))
        o90 = s0 + int(np.flatnonzero(c[s0:s1] >= 0.9 * hold)[-1])
        after = np.flatnonzero(c[s1:] < 0.1 * hold)
        o10 = s1 + int(after[0]) if len(after) else None

        def speeds(lo, hi):
            return {n: round(float(np.median(v[lo : hi + 1])), 1) for n, v in hands.items()}

        out.append(
            {
                "hold": hold,
                "hold_std": float(inner.std()),
                "close_s": None if c10 is None else (c90 - c10) / fps,
                "open_s": None if o10 is None else (o10 - o90) / fps,
                "close_mm_s": None if c10 is None else speeds(c10, c90),
                "open_mm_s": None if o10 is None else speeds(o90, o10),
            }
        )
    return out


def gripper_grasps(emb: Embodiment, states: np.ndarray, bounds, texts: list, fps: float) -> dict:
    """Per gripper (its state field) and instruction (``texts``: one per episode of ``bounds``), how the
    demonstrations grasp, in closedness: 0 open, 1 closed (the stored value for a gripper in ``invert``, recorded
    0 open .. 1 closed; 1 minus it otherwise). ``{gripper: {instruction: {episodes, grasps, hold: {min, median, max},
    hold_std, close_s, open_s, hand_mm_s: {close, open: {pose field: mm/s}}}}}``: each grasp's hold level and its
    steadiness, closing and opening from 10 to 90 % of it, each pose field's speed meanwhile (medians over the
    grasps). Labels that are the next state make ``hold`` where the fingers stopped on the object, not a force."""
    state_fields = {f.name: f for f in emb.state}
    poses = [f for f in emb.state if f.kind == "eef_pose" and f.name not in emb.masked_state]
    out: dict = {}
    for name in emb.grippers:
        f = state_fields.get(name)
        if f is None:
            continue
        per: dict = {}
        for (lo, hi), text in zip(bounds, texts):
            raw = states[lo:hi, f.start].astype(np.float64)
            c = raw if name in emb.invert else 1.0 - raw
            hands = {
                p.name: np.r_[0.0, np.linalg.norm(np.diff(states[lo:hi, p.start : p.start + 3], axis=0), axis=1)]
                * fps
                * 1e3
                for p in poses
            }
            entry = per.setdefault(text, {"episodes": 0, "grasps": []})
            entry["episodes"] += 1
            entry["grasps"] += _grasps_of(c, fps, hands)
        out[name] = {text: _summary(e) for text, e in per.items()}
    return out


def _summary(entry: dict) -> dict:
    grasps = entry["grasps"]
    if not grasps:
        return {"episodes": entry["episodes"], "grasps": 0}

    def med(key):
        values = [g[key] for g in grasps if g[key] is not None]
        return round(float(np.median(values)), 3) if values else None

    def hand(key):
        rows = [g[key] for g in grasps if g[key] is not None]
        return {n: round(float(np.median([r[n] for r in rows])), 1) for n in rows[0]} if rows else None

    holds = [g["hold"] for g in grasps]
    return {
        "episodes": entry["episodes"],
        "grasps": len(grasps),
        "hold": {"min": round(min(holds), 3), "median": round(float(np.median(holds)), 3), "max": round(max(holds), 3)},
        "hold_std": med("hold_std"),
        "close_s": med("close_s"),
        "open_s": med("open_s"),
        "hand_mm_s": {"close": hand("close_mm_s"), "open": hand("open_mm_s")},
    }


def _errors(a: np.ndarray, s: np.ndarray, bounds, top: int) -> np.ndarray:
    """The mean ``||a[t] - s[t + k]||`` for ``k`` in ``0 .. top`` (inf where no episode is long enough)."""
    out = []
    for k in range(top + 1):
        total, n = _residuals(a, s, bounds, k)
        out.append(total / n if n else np.inf)
    return np.asarray(out)


def build_deploy_info(
    data_root: str,
    embodiment: Embodiment,
    *,
    target_fps: float = 15.0,
    step: int | None = None,
    max_frames: int = MAX_FRAMES,
) -> tuple[dict, dict[str, bytes]]:
    """``(deploy_info, {file name: JPEG bytes})`` of a LeRobot v3 dataset; ``step`` (frames) overrides
    ``round(fps / target_fps)``."""
    import pandas as pd

    emb, root = embodiment, Path(data_root)
    info = json.loads((root / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    step = int(step) if step else max(1, int(round(fps / float(target_fps))))
    eps = pd.concat(
        [pq.read_table(f).to_pandas() for f in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))]
    )
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    texts = [str(t) for t in pq.read_table(root / "meta" / "tasks.parquet").to_pandas().index]
    counts = dict.fromkeys(texts, 0)
    for tasks in eps["tasks"]:
        for t in tasks:
            counts[str(t)] = counts.get(str(t), 0) + 1
    instructions = sorted(
        ({"text": t, "episodes": n} for t, n in counts.items()), key=lambda d: (-d["episodes"], d["text"])
    )

    actions, states = read_vectors(root, emb)
    starts = eps["dataset_from_index"].to_numpy(np.int64)
    ends = eps["dataset_to_index"].to_numpy(np.int64)
    q01, q99 = np.quantile(states, [0.01, 0.99], axis=0)
    first = states[starts]
    moves = [np.abs(actions[a + step : b] - actions[a : b - step]) for a, b in zip(starts, ends) if b - a > step]
    step_q999 = np.quantile(np.concatenate(moves), 0.999, axis=0) if moves else np.zeros(emb.action_dim)
    leads = action_leads(emb, actions, states, list(zip(starts, ends)), fps)
    grasps = gripper_grasps(emb, states, list(zip(starts, ends)), [str(list(t)[0]) for t in eps["tasks"]], fps)

    out = {
        "version": VERSION,
        "dataset": root.name,
        "embodiment": emb.name,
        "episodes": len(eps),
        "frames_total": len(states),
        "fps": fps,
        "step": step,
        "target_fps": fps / step,
        "instructions": instructions,
        "state_range": _per_field(emb.state, {"min": states.min(0), "max": states.max(0), "q01": q01, "q99": q99}),
        "start_state": _per_field(emb.state, {"min": first.min(0), "max": first.max(0), "mean": first.mean(0)}),
        "action_step_q999": {f.name: _rows(step_q999[f.start : f.stop]) for f in emb.action},
        "action_lead_s": {name: lead["lead_s"] for name, lead in leads.items()},
        "gripper_grasps": grasps,
        "video_size": {c.name: video_size(info["features"].get(c.video) or {}) for c in emb.cameras},
        "frames": [],
    }
    frames: dict[str, bytes] = {}
    try:
        frames = _first_frames(root, info, eps, emb, instructions[: max(0, int(max_frames))], out)
    except Exception as e:  # noqa: BLE001 - the frames are a convenience; the numbers stand without them
        logger.warning("[deploy-info] no demonstration frames: %s: %s", type(e).__name__, e)
        out["frames_error"] = f"{type(e).__name__}: {e}"
    return out, frames


def _first_frames(root: Path, info: dict, eps, emb: Embodiment, instructions: list, out: dict) -> dict[str, bytes]:
    from apexio_peraction.data.video_io import decode_video_frames

    cam = _head_camera(emb)
    size = out["video_size"].get(cam.name) or [192, 256]
    scale = min(1.0, FRAME_LONG_SIDE / max(size))
    h, w = max(2, int(round(size[0] * scale))), max(2, int(round(size[1] * scale)))
    frames = {}
    for k, ins in enumerate(instructions):
        rows = eps.index[[ins["text"] in list(t) for t in eps["tasks"]]]
        if len(rows) == 0:
            continue
        ep = eps.loc[rows[0]]
        path = root / info["video_path"].format(
            video_key=cam.video,
            chunk_index=int(ep[f"videos/{cam.video}/chunk_index"]),
            file_index=int(ep[f"videos/{cam.video}/file_index"]),
        )
        offset = int(round(float(ep[f"videos/{cam.video}/from_timestamp"]) * float(info["fps"])))
        image = decode_video_frames(str(path), [offset], h, w)[0]
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)
        name = f"{k:02d}.jpg"
        frames[name] = buf.getvalue()
        out["frames"].append(
            {"file": name, "instruction": ins["text"], "episode": int(ep["episode_index"]), "camera": cam.name}
        )
    return frames


def save_deploy_info(run_dir: str, info: dict, frames: dict[str, bytes]) -> None:
    """``deploy_info.json`` and ``deploy_info_frames/`` into ``run_dir`` (frames of an earlier write replaced)."""
    frames_dir = os.path.join(run_dir, FRAMES_DIR)
    os.makedirs(frames_dir, exist_ok=True)
    for old in os.listdir(frames_dir):
        if _FRAME_NAME.match(old):
            os.remove(os.path.join(frames_dir, old))
    for name, data in frames.items():
        with open(os.path.join(frames_dir, name), "wb") as f:
            f.write(data)
    with open(os.path.join(run_dir, DEPLOY_INFO_FILE), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)


def load_deploy_info(run_dir: str) -> dict | None:
    """The run's ``deploy_info.json``, or None for a run written before it existed."""
    path = os.path.join(run_dir, DEPLOY_INFO_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def frame_path(run_dir: str, name: str) -> str | None:
    """The path of one ``deploy_info_frames`` JPEG, or None for a name that is not one (no path traversal)."""
    if not _FRAME_NAME.match(name):
        return None
    path = os.path.join(run_dir, FRAMES_DIR, name)
    return path if os.path.isfile(path) else None
