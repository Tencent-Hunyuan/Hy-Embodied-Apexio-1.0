"""RoboTwin 2.0 joint-14 HDF5 episodes -> the LeRobot v3 layout ``peraction`` reads
(``configs/embodiment/robotwin_joint14.yaml``).

    python examples/benchmarks/robotwin/convert_to_lerobot.py SRC DST [--tasks T ...] [--episodes N] [--fps 15]

SRC: ``<task>/episode_<i>/episode_<i>.hdf5`` (``observations/qpos`` (T, 14), ``joint_actions`` (T, 14) with
``joint_actions[t] == qpos[t + 1]``, JPEG bytes under ``observations/images/{cam_high, cam_left_wrist,
cam_right_wrist}``) and ``instructions.json`` next to it. Per arm the 14 values are 6 joints + gripper (1 open .. 0
closed, the pretraining convention), written as they are. One instruction per episode: the ``seen`` pool, picked by
episode index.

Every frame is kept (no trimming of idle segments) and each episode gets one mp4 per camera: fine for a smoke set;
re-check both before converting all 2500 episodes for a real post-training.

Needs h5py, which the locked environment (``scripts/setup_env.sh``) does not install: ``pip install h5py``.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
DIM = 14  # per arm: 6 joints, gripper


def _write_video(path: Path, jpegs, fps: float) -> tuple[int, int]:
    import av
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB")) for b in jpegs]
    h, w = frames[0].shape[:2]
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=int(fps))
        stream.height, stream.width, stream.pix_fmt = h, w, "yuv420p"
        stream.options = {"crf": "18", "g": "8"}
        for f in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return h, w


def _read_episode(f, ep_dir: Path, dst: Path, i: int, fps: float, shapes: dict) -> tuple:
    """One RoboTwin episode's HDF5 file ``f``: ``(qpos, joint_actions)``; its camera images become episode ``i``'s
    videos (their ``(h, w)`` into ``shapes``)."""
    qpos, act = f["observations/qpos"][:], f["joint_actions"][:]
    if qpos.shape[1] != 14 or act.shape != qpos.shape:
        raise SystemExit(f"{ep_dir}: qpos {qpos.shape} / joint_actions {act.shape}, expected (T, 14)")
    for cam in CAMERAS:
        shapes[cam] = _write_video(
            dst / VIDEO.format(video_key=f"observation.images.{cam}", chunk_index=0, file_index=i),
            f[f"observations/images/{cam}"],
            fps,
        )
    return qpos, act


def _episode_row(i: int, text: str, n: int, cursor: int) -> dict:
    """The ``meta/episodes`` row of episode ``i``: ``n`` frames from row ``cursor``, one video file per camera."""
    row = {
        "episode_index": i,
        "tasks": [text],
        "length": n,
        "dataset_from_index": cursor,
        "dataset_to_index": cursor + n,
    }
    for cam in CAMERAS:
        key = f"observation.images.{cam}"
        row.update({f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": i, f"videos/{key}/from_timestamp": 0.0})
    return row


def convert(src: Path, dst: Path, tasks=None, episodes=None, fps: float = 15.0) -> None:
    import h5py
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    if dst.exists():
        raise SystemExit(f"{dst} exists")
    task_dirs = sorted(p for p in src.iterdir() if p.is_dir() and (not tasks or p.name in tasks))
    if tasks and len(task_dirs) != len(tasks):
        raise SystemExit(f"tasks not found under {src}: {sorted(set(tasks) - {p.name for p in task_dirs})}")
    states, actions, ep_rows, texts, shapes = [], [], [], {}, {}
    cursor = 0
    for task_dir in task_dirs:
        eps = sorted((p for p in task_dir.iterdir() if p.is_dir()), key=lambda p: int(p.name.split("_")[-1]))
        for ep_dir in eps[:episodes]:
            i = len(ep_rows)
            with h5py.File(ep_dir / f"{ep_dir.name}.hdf5", "r") as f:
                qpos, act = _read_episode(f, ep_dir, dst, i, fps, shapes)
            pool = json.loads((ep_dir / "instructions.json").read_text())["seen"]
            text = pool[i % len(pool)]
            texts.setdefault(text, len(texts))
            n = len(qpos)
            states.append(qpos.astype(np.float32))
            actions.append(act.astype(np.float32))
            ep_rows.append(_episode_row(i, text, n, cursor))
            cursor += n
        print(f"{task_dir.name}: {min(len(eps), episodes or len(eps))} episodes")
    if not ep_rows:
        raise SystemExit(f"no episodes under {src}")
    state, action = np.concatenate(states), np.concatenate(actions)
    episode = np.concatenate([np.full(r["length"], r["episode_index"]) for r in ep_rows])
    (dst / "data/chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "action": list(action),
                "observation.state": list(state),
                "index": np.arange(len(state)),
                "episode_index": episode,
            }
        ),
        dst / "data/chunk-000/file-000.parquet",
    )
    (dst / "meta/episodes/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(ep_rows), dst / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"task_index": list(texts.values())}, index=list(texts))),
        dst / "meta/tasks.parquet",
    )
    features = {
        "action": {"shape": [DIM]},
        "observation.state": {"shape": [DIM]},
        **{f"observation.images.{c}": {"shape": [3, *shapes[c]]} for c in CAMERAS},
    }
    (dst / "meta/info.json").write_text(json.dumps({"fps": fps, "video_path": VIDEO, "features": features}, indent=1))
    print(f"wrote {dst}: {len(ep_rows)} episodes, {len(state)} frames, {len(texts)} instructions")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--tasks", nargs="*", help="task directory names (default: all)")
    p.add_argument("--episodes", type=int, default=None, help="first N episodes per task (default: all)")
    p.add_argument("--fps", type=float, default=15.0, help="the recordings' rate (RoboTwin: 15)")
    a = p.parse_args(argv)
    convert(a.src, a.dst, a.tasks, a.episodes, a.fps)


if __name__ == "__main__":
    main()
