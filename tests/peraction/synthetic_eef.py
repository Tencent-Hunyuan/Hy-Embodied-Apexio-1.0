"""A tiny synthetic dual-arm EEF dataset in the LeRobot v3 layout (2 episodes, 3 cameras), for the
tests and ``scripts/ci/train_smoke.sh``; writing it needs ``av`` and ``pyarrow`` (the ``[train]`` extra)."""

import json
from pathlib import Path

import numpy as np

FPS, STATE_DIM, ACTION_DIM = 30, 56, 32
CAMERAS = {"head": (48, 64), "left_wrist": (60, 64), "right_wrist": (60, 64)}
TASKS = ["move to sink", "wipe the stains"]
VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def _write_video(path: Path, frames: np.ndarray) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        stream.height, stream.width, stream.pix_fmt = frames.shape[1], frames.shape[2], "yuv420p"
        stream.options = {"g": "8"}
        for f in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def make_dataset(root, lengths=(40, 36), seed=0) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    root, rng = Path(root), np.random.default_rng(seed)
    total = sum(lengths)
    state = rng.uniform(-1, 1, (total, STATE_DIM)).astype(np.float32)
    action = rng.uniform(-1, 1, (total, ACTION_DIM)).astype(np.float32)
    state[:, [39, 40]] = rng.uniform(0, 1, (total, 2))
    action[:, [18, 19]] = rng.uniform(0, 1, (total, 2))
    episode = np.concatenate([np.full(n, i) for i, n in enumerate(lengths)])
    (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "action": list(action),
                "observation.state": list(state),
                "index": np.arange(total),
                "episode_index": episode,
            }
        ),
        root / "data/chunk-000/file-000.parquet",
    )
    for cam, (h, w) in CAMERAS.items():
        frames = (rng.integers(0, 255, (1, h, w, 3)) + np.arange(total)[:, None, None, None] * 3) % 255
        _write_video(
            root / VIDEO.format(video_key=f"observation.images.{cam}", chunk_index=0, file_index=0),
            frames.astype(np.uint8),
        )
    starts = np.concatenate([[0], np.cumsum(lengths)])
    eps = {
        "episode_index": list(range(len(lengths))),
        "tasks": [[TASKS[i % 2]] for i in range(len(lengths))],
        "length": list(lengths),
        "dataset_from_index": starts[:-1].tolist(),
        "dataset_to_index": starts[1:].tolist(),
    }
    for cam in CAMERAS:
        key = f"observation.images.{cam}"
        eps[f"videos/{key}/chunk_index"] = [0] * len(lengths)
        eps[f"videos/{key}/file_index"] = [0] * len(lengths)
        eps[f"videos/{key}/from_timestamp"] = (starts[:-1] / FPS).tolist()
    (root / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(eps), root / "meta/episodes/chunk-000/file-000.parquet")
    import pandas as pd

    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"task_index": range(len(TASKS))}, index=TASKS)), root / "meta/tasks.parquet"
    )
    features = {
        "action": {"shape": [ACTION_DIM]},
        "observation.state": {"shape": [STATE_DIM]},
        **{f"observation.images.{c}": {"shape": [3, h, w]} for c, (h, w) in CAMERAS.items()},
    }
    (root / "meta/info.json").write_text(json.dumps({"fps": FPS, "video_path": VIDEO, "features": features}))

    def stats(x):
        return {
            "min": x.min(0).tolist(),
            "max": x.max(0).tolist(),
            "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(),
            "q01": np.quantile(x, 0.01, 0).tolist(),
            "q99": np.quantile(x, 0.99, 0).tolist(),
            "count": [len(x)],
        }

    (root / "meta/stats.json").write_text(json.dumps({"action": stats(action), "observation.state": stats(state)}))
    return root
