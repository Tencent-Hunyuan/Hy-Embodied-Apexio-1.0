"""Post-training data, in the forms the stops ask for (docs/agent/post_train.md): every signal of a source before the
fields are chosen (STOP fields), route D's checks of a LeRobot v3 dataset against an embodiment, and the pose100 slot
table with its evidence (STOP mapping).

    python tools/check_data.py inventory PATH [--rows 20000] [--json OUT]
    python tools/check_data.py check DATASET --embodiment E [--stats S.safetensors] [--frames-out DIR] [--json OUT]
    python tools/check_data.py slots --embodiment E [--init INIT.safetensors --pretrained PRE/model.safetensors]

``inventory``: a LeRobot directory (v3 or v2.x: every feature, per-dim ranges of the vectors, videos, instructions),
an HDF5 file or a directory of them (every dataset: shape, dtype, range, the size of encoded images; needs h5py), or a
ROS 2 bag directory (``metadata.yaml``: topics, types, counts, rates; a ROS 1 ``.bag``: run ``rosbag info``). Each
LeRobot video is probed on its first file as training reads it: ``codec``, the stored ``size``, the largest
``keyframe_interval`` (a sample decodes from the keyframe before its first frame) and ``decode_fps``, the frames one
training decoder turns out per second at that size on this machine (docs/agent/post_train.md, step 2).

``check``: the dims sum to the vectors, ``fps / target_fps`` is whole, every gripper lies in [0, 1], every rot6d has two
unit, orthogonal columns, what the action is on the fields both have (the next state, a command leading the state by
a steady delay, or neither: the residual after the best time shift), the share of idle frames, the instructions are
ASCII, every camera's video exists and its first frame decodes (saved with ``--frames-out``), and with ``--stats``
the dims whose ``max - min`` is many times ``q99 - q01`` (a few rows far out). ``ok`` / ``warn`` / ``fail`` per
check, the measured value beside it.

``slots``: one row per field: its dims, the pose100 dims it inherits, or none (zero columns / rows: no prior, it is
still trained), and how many of the 100 dims each vector inherits. With ``--init`` and ``--pretrained``: the
inherited columns (inputs) / rows (outputs) of ``apexio-peraction checkpoint init``'s output equal the pretrained ones
value for value, and every other one is zero.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages" / "apexio-peraction"), str(ROOT / "packages" / "apexio")]


# ---------------------------------------------------------------------------------------------------------- inventory


def _rng(a: np.ndarray) -> dict:
    a = np.asarray(a, np.float64)
    a = a.reshape(len(a), -1) if a.ndim > 1 else a.reshape(-1, 1)
    return {"min": np.round(a.min(0), 4).tolist(), "max": np.round(a.max(0), 4).tolist()}


def probe_video(path: Path, packets: int = 600, frames: int = 60) -> dict:
    """``codec``, ``size`` (WxH), the largest ``keyframe_interval`` over the first ``packets`` packets (``">= N"`` when
    they hold one keyframe) and ``decode_fps`` over the first ``frames`` frames, with training's decoder threads."""
    import time

    import av

    from apexio_peraction.data.video_io import DECODE_THREADS

    with av.open(str(path), options={"hwaccel": "none"}) as c:
        s = c.streams.video[0]
        keys, n = [], 0
        for pkt in c.demux(s):
            if pkt.size == 0:  # the flush packet
                continue
            if pkt.is_keyframe:
                keys.append(n)
            n += 1
            if n >= packets:
                break
        out = {"codec": s.codec_context.name, "size": f"{s.codec_context.width}x{s.codec_context.height}",
               "keyframe_interval": int(np.diff(keys).max()) if len(keys) > 1 else f">= {n}"}  # fmt: skip
    with av.open(str(path), options={"hwaccel": "none"}) as c:
        s = c.streams.video[0]
        if DECODE_THREADS is not None:
            s.codec_context.thread_count = DECODE_THREADS
        start, k = time.perf_counter(), 0
        for _ in c.decode(s):
            k += 1
            if k >= frames:
                break
        out["decode_fps"] = round(k / max(time.perf_counter() - start, 1e-9))
    return out


def _first_videos(root: Path, keys) -> dict:
    """``{key: the first mp4 under videos/ with the key in its path}`` (v3: ``videos/<key>/chunk-*/``, v2.x:
    ``videos/chunk-*/<key>/``)."""
    found: dict = {}
    for p in sorted((root / "videos").rglob("*.mp4")) if (root / "videos").is_dir() else []:
        for k in keys:
            if k in p.parts:
                found.setdefault(k, p)
    return found


def encoded_image_size(blob) -> str | None:
    """``"jpeg 640x480"`` when ``blob`` is an encoded image, else None."""
    import io

    from PIL import Image

    try:
        with Image.open(io.BytesIO(bytes(blob))) as im:
            return f"{(im.format or '?').lower()} {im.width}x{im.height}"
    except Exception:  # noqa: BLE001 - text, or bytes PIL does not read
        return None


def inventory_lerobot(root: Path, rows: int) -> dict:
    import pandas as pd
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text())
    parts, n = [], 0
    for f in sorted((root / "data").glob("chunk-*/*.parquet")):
        parts.append(pq.read_table(f).to_pandas())
        n += len(parts[-1])
        if n >= rows:
            break
    data = pd.concat(parts).head(rows) if parts else None
    videos = _first_videos(root, info["features"])
    signals = [_signal_row(name, feat, videos, data) for name, feat in info["features"].items()]
    tasks = _instructions(root)
    return {
        "format": f"LeRobot {info.get('codebase_version', '?')}",
        "fps": info.get("fps"),
        "episodes": info.get("total_episodes"),
        "frames": info.get("total_frames"),
        "signals": signals,
        "instructions": tasks,
        "rows_read": None if data is None else len(data),
    }


def _signal_row(name: str, feat: dict, videos: dict, data) -> dict:
    """One feature: its dtype and shape, a video's probe, or the ranges of the rows read (``data``)."""
    row = {"signal": name, "dtype": feat.get("dtype"), "shape": feat.get("shape"), "names": feat.get("names")}
    if name in videos or "video" in str(feat.get("dtype")):
        row["kind"] = "video"
        if name in videos:
            try:
                row.update(probe_video(videos[name]))
            except Exception as e:  # noqa: BLE001 - reported, not raised
                row["probe"] = f"{type(e).__name__}: {e}"
    elif data is not None and name in data:
        col = data[name]
        try:
            values = np.stack(col.to_numpy()) if col.dtype == object else col.to_numpy()
        except ValueError:  # ragged lists
            values = np.zeros(0)
        if len(values) and np.issubdtype(np.asarray(values).dtype, np.number):
            row.update(_rng(values))
    return row


def _instructions(root: Path) -> list:
    import pyarrow.parquet as pq

    if (root / "meta" / "tasks.parquet").exists():
        return [str(t) for t in pq.read_table(root / "meta" / "tasks.parquet").to_pandas().index]
    if (root / "meta" / "tasks.jsonl").exists():
        return [
            json.loads(line)["task"]
            for line in (root / "meta" / "tasks.jsonl").read_text().splitlines()
            if line.strip()
        ]
    return []


def inventory_hdf5(path: Path, rows: int) -> dict:
    try:
        import h5py
    except ImportError:
        raise SystemExit("HDF5 needs h5py: pip install h5py") from None
    files = sorted(path.rglob("*.hdf5")) + sorted(path.rglob("*.h5")) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"{path}: no .hdf5 / .h5 file")
    signals = []

    def visit(name, obj):
        if not isinstance(obj, h5py.Dataset):
            return
        row = {"signal": name, "dtype": str(obj.dtype), "shape": list(obj.shape)}
        if obj.dtype.kind in "fiub" and obj.size:
            row.update(_rng(obj[: min(rows, obj.shape[0])] if obj.shape else obj[()]))
        elif obj.dtype.kind in "SOV":
            image = encoded_image_size(obj[0]) if obj.shape and obj.shape[0] else None
            row["kind"] = f"encoded images, {image}" if image else "bytes (encoded images or text?)"
        signals.append(row)

    with h5py.File(files[0], "r") as f:
        f.visititems(visit)
    return {"format": "HDF5", "files": len(files), "first": str(files[0]), "signals": signals,
            "note": "the signals of the first file; check a few others have the same shapes"}  # fmt: skip


def inventory_bag(path: Path) -> dict:
    import yaml

    meta = yaml.safe_load((path / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    seconds = meta["duration"]["nanoseconds"] / 1e9
    signals = [
        {
            "signal": t["topic_metadata"]["name"],
            "type": t["topic_metadata"]["type"],
            "messages": t["message_count"],
            "rate_hz": round(t["message_count"] / seconds, 2) if seconds else None,
        }
        for t in meta["topics_with_message_counts"]
    ]
    return {
        "format": "ROS 2 bag",
        "duration_s": round(seconds, 1),
        "messages": meta.get("message_count"),
        "signals": signals,
        "note": "per-dim ranges and image sizes need the messages: replay or convert a sample",
    }


def inventory(path: Path, rows: int = 20000) -> dict:
    if (path / "meta" / "info.json").exists():
        return inventory_lerobot(path, rows)
    if (path / "metadata.yaml").exists():
        return inventory_bag(path)
    if path.suffix == ".bag":
        raise SystemExit(f"{path}: a ROS 1 bag; run `rosbag info {path}` for its topics, types and rates")
    return inventory_hdf5(path, rows)


# -------------------------------------------------------------------------------------------------------------- check


def check(
    root: Path, embodiment, target_fps: float = 15.0, stats: str | None = None, frames_out: str | None = None
) -> list:
    """``[(check, ok | warn | fail, measured)]`` for a LeRobot v3 dataset against an embodiment (route D)."""
    import pandas as pd
    import pyarrow.parquet as pq

    from apexio_peraction.data.deploy_info import read_vectors

    emb, out = embodiment, []
    info = json.loads((root / "meta" / "info.json").read_text())
    shapes = {k: tuple(info["features"].get(k, {}).get("shape") or ()) for k in ("observation.state", "action")}
    ok_dims = shapes["observation.state"] == (emb.state_dim,) and shapes["action"] == (emb.action_dim,)
    out.append(
        (
            "dims",
            "ok" if ok_dims else "fail",
            f"data state {shapes['observation.state']} action {shapes['action']}; embodiment {emb.state_dim} / "
            f"{emb.action_dim}",
        )
    )
    if not ok_dims:
        return out
    fps = float(info["fps"])
    ratio = fps / target_fps
    out.append(
        (
            "fps / target_fps",
            "ok" if abs(ratio - round(ratio)) < 1e-6 else "warn",
            f"{fps:g} / {target_fps:g} = {ratio:.3f}: the learned rate is {fps / max(1, round(ratio)):.2f} Hz",
        )
    )
    actions, states = read_vectors(root, emb)
    out += _check_grippers(emb, actions, states)
    out += _check_rot6d(emb, actions, states)
    eps = pd.concat(
        [pq.read_table(f).to_pandas() for f in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))]
    )
    eps = eps.sort_values("episode_index")
    bounds = list(zip(eps["dataset_from_index"].astype(int), eps["dataset_to_index"].astype(int)))
    out += _check_action_source(emb, actions, states, bounds, fps)
    out += _check_idle(emb, actions, bounds)
    tasks = [str(t) for t in pq.read_table(root / "meta" / "tasks.parquet").to_pandas().index]
    odd = [t for t in tasks if not t.isascii()]
    out.append(("instructions ASCII", "ok" if not odd else "warn", f"{len(tasks)} instructions, non-ASCII: {odd[:3]}"))
    out += _check_cameras(root, emb, info, eps.iloc[0], fps, frames_out)
    if stats:
        out += _check_stats(stats)
    return out


def _check_grippers(emb, actions: np.ndarray, states: np.ndarray) -> list:
    out = []
    for name in emb.grippers:
        for vec, arr in (("action", actions), ("state", states)):
            if name in {f.name for f in emb.fields(vec)}:
                f = emb.field(vec, name)
                lo, hi = float(arr[:, f.start].min()), float(arr[:, f.start].max())
                out.append(
                    (
                        f"gripper {vec}.{name} in [0, 1]",
                        "ok" if lo >= -1e-6 and hi <= 1 + 1e-6 else "fail",
                        f"[{lo:.4f}, {hi:.4f}]",
                    )
                )
    return out


def _check_rot6d(emb, actions: np.ndarray, states: np.ndarray) -> list:
    out = []
    for vec, arr in (("state", states), ("action", actions)):
        for f in emb.fields(vec):
            if f.kind != "eef_pose":
                continue
            r = arr[:, f.start + 3 : f.stop].astype(np.float64)
            c1, c2 = r[:, :3], r[:, 3:]
            dev = max(np.abs(np.linalg.norm(c1, axis=1) - 1).max(), np.abs(np.linalg.norm(c2, axis=1) - 1).max(),
                      np.abs((c1 * c2).sum(1)).max())  # fmt: skip
            out.append(
                (
                    f"rot6d {vec}.{f.name}: unit, orthogonal columns",
                    "ok" if dev < 1e-2 else "fail",
                    f"worst deviation {dev:.2e}",
                )
            )
    return out


def _check_action_source(emb, actions: np.ndarray, states: np.ndarray, bounds: list, fps: float) -> list:
    """Per field in both vectors: the next state, a command leading the state by a steady delay, or neither."""
    from apexio_peraction.data.deploy_info import action_leads

    out = []
    for name, r in action_leads(emb, actions, states, bounds, fps).items():
        res, nxt, mv, k, eps = r["residual"], r["residual_next"], r["motion"], r["frames"], r["episodes"]
        values = f"residual {res:.3g} at the best shift, {nxt:.3g} as the next state, per-frame motion {mv:.3g}"
        if k is None:
            out.append((f"action source of {name}", "ok", "the field never moves: no lead to measure"))
        elif abs(k - 1) < 0.5 and res <= 0.5 * mv:
            out.append((f"action source of {name}", "ok", f"the next state (action[t] == state[t + 1]): {values}"))
        elif k < 0.5:
            out.append((f"action source of {name}", "warn",
                        f"the current state (action[t] == state[t]): the converter is a frame early; {values}"))  # fmt: skip
        elif k >= 1.5 and res <= 0.5 * nxt:
            steady = max(eps) - min(eps) <= max(2, 0.5 * (k - 1))
            out.append((f"action source of {name}", "ok" if steady else "warn",
                        f"a command leading the state by {r['lead_s'] * 1e3:.0f} ms ({k - 1:.1f} frames), per episode "
                        f"{min(eps) - 1} to {max(eps) - 1} frames{'' if steady else ': not steady'}; {values}"))  # fmt: skip
        else:
            out.append((f"action source of {name}", "warn",
                        f"not the state shifted in time (best shift {k - 1:.1f} frames): another frame or units, a "
                        f"delta, an offset or a clipped command; {values}"))  # fmt: skip
    return out


def _check_idle(emb, actions: np.ndarray, bounds: list) -> list:
    """The share of frames in which no non-gripper action moves, per episode."""
    dims = [d for f in emb.action if f.name not in emb.grippers for d in range(f.start, f.stop)]
    span = np.ptp(actions[:, dims], axis=0) + 1e-9 if dims else np.ones(1)
    idle_share, heads = [], []
    for a, b in bounds:
        if b - a < 3 or not dims:
            continue
        still = (np.abs(np.diff(actions[a:b, dims], axis=0)) / span).max(1) < 1e-3
        idle_share.append(float(still.mean()))
        heads.append(int(np.argmin(still)) if not still.all() else len(still))
    if not idle_share:
        return []
    worst = float(max(idle_share))
    return [
        (
            "idle frames",
            "ok" if np.mean(idle_share) < 0.2 and worst < 0.5 else "warn",
            f"mean share {np.mean(idle_share):.0%}, worst episode {worst:.0%}, still head median "
            f"{int(np.median(heads))} frames",
        )
    ]


def _check_cameras(root: Path, emb, info: dict, first, fps: float, frames_out: str | None) -> list:
    """Every camera's video exists and its first frame of the first episode decodes (saved to ``frames_out``)."""
    from apexio_peraction.data.deploy_info import video_size

    out = []
    for cam in emb.cameras:
        if cam.video not in info["features"]:
            out.append((f"camera {cam.name}: video {cam.video}", "fail", "no such feature"))
            continue
        try:
            from apexio_peraction.data.video_io import decode_video_frames

            h, w = video_size(info["features"][cam.video]) or (192, 256)
            path = root / info["video_path"].format(
                video_key=cam.video,
                chunk_index=int(first[f"videos/{cam.video}/chunk_index"]),
                file_index=int(first[f"videos/{cam.video}/file_index"]),
            )
            offset = int(round(float(first[f"videos/{cam.video}/from_timestamp"]) * fps))
            img = decode_video_frames(str(path), [offset], h, w)[0]
            note = f"{w}x{h}"
            if frames_out:
                Path(frames_out).mkdir(parents=True, exist_ok=True)
                img.save(Path(frames_out) / f"{cam.name}.jpg")
                note += f", saved {Path(frames_out) / (cam.name + '.jpg')}: look at it (the right camera, RGB)"
            out.append((f"camera {cam.name}: first frame decodes", "ok", note))
        except Exception as e:  # noqa: BLE001 - reported, not raised
            out.append((f"camera {cam.name}: first frame decodes", "fail", f"{type(e).__name__}: {e}"))
    return out


def _check_stats(stats: str) -> list:
    from apexio_peraction.data.transforms.normalize import load_stats

    out = []
    for group, s in load_stats(stats).items():
        wide = (s["max"] - s["min"]) / np.maximum(s["q99"] - s["q01"], 1e-9)
        far = np.flatnonzero(wide > 5)
        out.append((f"stats {group}: rows far out", "ok" if len(far) == 0 else "warn",
                    f"dims {far.tolist()} have max - min > 5 x (q99 - q01)" if len(far) else "none"))  # fmt: skip
    return out


# -------------------------------------------------------------------------------------------------------------- slots


def slot_table(embodiment) -> tuple[list, dict]:
    from apexio_peraction.train.pretrain_slicing import SLOTS, build_slot_map

    rows, inherited = [], {}
    for vec in ("state", "action"):
        mapping = build_slot_map(embodiment, vec)
        inherited[vec] = len(mapping)
        for f in embodiment.fields(vec):
            dims = [mapping[d] for d in range(f.start, f.stop) if d in mapping]
            slot = embodiment.pretrain_slots.get(f.name)
            rows.append(
                {
                    "vector": vec,
                    "dims": f"[{f.start}:{f.stop}]",
                    "field": f.name,
                    "kind": f.kind,
                    "pose100": f"{slot} {dims}" if dims else "none",
                    "init": "inherited" if dims else "zero (no prior)",
                }
            )
    rows.append({"slots": {k: f"{v[0]}:{v[-1] + 1}" for k, v in SLOTS.items()}})
    return rows, inherited


def verify_init(embodiment, init_path: str, pretrained_path: str, prefix: str = "peraction.") -> list:
    """Per sliced layer: inherited columns / rows equal to the pretrained ones, the rest zero."""
    from safetensors.torch import load_file  # bf16 weights: numpy has no bfloat16

    from apexio_peraction.train.pretrain_slicing import IN_LAYERS, OUT_LAYERS, build_slot_map

    init, pre = load_file(init_path), load_file(pretrained_path)
    out = []
    for name, vec in {**IN_LAYERS, **OUT_LAYERS}.items():
        key = f"{prefix}{name}.weight"
        if key not in init or key not in pre:
            out.append((name, "fail", f"{key} missing"))
            continue
        mapping = build_slot_map(embodiment, vec)
        a, b = init[key].float().numpy(), pre[key].float().numpy()
        body, src = list(mapping), list(mapping.values())
        if name in IN_LAYERS:
            same = np.array_equal(a[:, body], b[:, src])
            rest = np.delete(a, body, axis=1)
        else:
            same = np.array_equal(a[body], b[src])
            rest = np.delete(a, body, axis=0)
        zero = not np.any(rest)
        out.append(
            (
                name,
                "ok" if same and zero else "fail",
                f"{len(body)} dims equal to pretrained: {same}; the other {rest.shape[1 if name in IN_LAYERS else 0]} "
                f"zero: {zero}",
            )
        )
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n", maxsplit=1)[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inventory")
    i.add_argument("path")
    i.add_argument("--rows", type=int, default=20000, help="rows read for the ranges")
    i.add_argument("--json")
    c = sub.add_parser("check")
    c.add_argument("dataset")
    c.add_argument("--embodiment", required=True)
    c.add_argument("--target-fps", type=float, default=15.0)
    c.add_argument("--stats")
    c.add_argument("--frames-out")
    c.add_argument("--json")
    s = sub.add_parser("slots")
    s.add_argument("--embodiment", required=True)
    s.add_argument("--init")
    s.add_argument("--pretrained")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "inventory":
        return _inventory_cmd(args)

    from apexio_peraction.data.embodiment import load_embodiment

    emb = load_embodiment(args.embodiment)
    if args.cmd == "check":
        return _check_cmd(args, emb)
    return _slots_cmd(args, emb)


def _inventory_cmd(args) -> int:
    inv = inventory(Path(args.path), args.rows)
    print(
        f"{inv['format']}: "
        + ", ".join(f"{k} {v}" for k, v in inv.items() if k not in ("format", "signals", "instructions"))
    )
    for row in inv["signals"]:
        extra = {k: v for k, v in row.items() if k not in ("signal",) and v is not None}
        print(f"  {row['signal']}: {extra}")
    for t in inv.get("instructions", [])[:20]:
        print(f"  instruction {t!r}")
    if args.json:
        Path(args.json).write_text(json.dumps(inv, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


def _check_cmd(args, emb) -> int:
    results = check(Path(args.dataset), emb, args.target_fps, args.stats, args.frames_out)
    for name, verdict, value in results:
        print(f"{verdict:4s}  {name}: {value}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    return 1 if any(v == "fail" for _, v, _ in results) else 0


def _slots_cmd(args, emb) -> int:
    rows, inherited = slot_table(emb)
    print(f"{'vector':7s} {'dims':>9s}  {'field':22s} {'kind':9s} {'pose100':30s} init")
    for r in rows[:-1]:
        print(f"{r['vector']:7s} {r['dims']:>9s}  {r['field']:22s} {r['kind']:9s} {r['pose100']:30s} {r['init']}")
    print(f"inherited: state {inherited['state']} of 100 dims, action {inherited['action']} of 100")
    print("zero columns / rows are the initialisation, not the training: every dim goes into the model and is updated")
    if args.init and args.pretrained:
        results = verify_init(emb, args.init, args.pretrained)
        for name, verdict, value in results:
            print(f"{verdict:4s}  {name}: {value}")
        return 1 if any(v == "fail" for _, v, _ in results) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
