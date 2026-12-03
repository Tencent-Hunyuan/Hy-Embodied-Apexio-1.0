"""A recorded episode as the robot: the ROS client with no ROS (docs/agent/deploy.md, "Without the robot: a recorded
body").

    python examples/clients/ros/replay.py --config CONFIG --data-root DATASET --episode N \
        [--gripper r_aperture=0,-0.9 ...] [--video head=observation.images.head ...] [--probe SECONDS] [--seconds S]

The episode of a LeRobot v3 dataset (its parquet rows, its videos decoded by OpenCV) goes into the client's ``Sync``
at the dataset's rate, as the robot's topics would carry it, and loops: each camera's frame (its video key from the
server's embodiment in ``/info``; ``--video`` overrides it), and ``observation.state`` cut into the fields of the policy server's
handshake (``policy_info``) in robot units. A gripper goes back from the data's 0 open .. 1 closed to robot units
with the config's ``units:`` (backend policy) or ``--gripper FIELD=OPEN,CLOSED`` (backend control, whose
``control.layout.gripper`` converts it; G2: ``0,-0.9``).

The client then runs as it does on a robot: ``--probe``, serial or parallel, limits, grasp, ``record`` and
``record_frames``, the 5 s line. Its publish reaches nothing: it only counts. No ROS node starts, so a robot driver on
this machine's ROS domain hears nothing. The replayed state does not follow the actions: a replay says nothing about
tracking, timing on the robot or whether the task succeeds, and when the episode was trained on, its numbers are
optimistic.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import client
import numpy as np

log = client.log


def read_episode(root: Path, episode: int) -> dict:
    """The episode's ``observation.state`` rows (in order), its instruction, fps, and each video's file and the
    file's frame the episode starts at."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    row = next(
        (
            r
            for f in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
            for r in pq.read_table(f).to_pylist()
            if int(r["episode_index"]) == episode
        ),
        None,
    )
    if row is None:
        raise ValueError(f"{root}: no episode {episode}")
    a, b = int(row["dataset_from_index"]), int(row["dataset_to_index"])
    parts = []
    for f in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        t = pq.read_table(f, columns=["observation.state", "index"])
        index = t.column("index").to_numpy()
        keep = (index >= a) & (index < b)
        if keep.any():
            t = t.filter(pa.array(keep))
            state = np.asarray(t.column("observation.state").combine_chunks().flatten()).reshape(len(t), -1)
            parts.append((t.column("index").to_numpy(), state))
    if not parts:
        raise ValueError(f"{root}: episode {episode} has no data rows")
    index = np.concatenate([i for i, _ in parts])
    state = np.concatenate([s for _, s in parts])[np.argsort(index)]
    fps = float(info["fps"])
    videos = {}
    for key in info.get("features", {}):
        if f"videos/{key}/chunk_index" in row:
            path = root / info["video_path"].format(
                video_key=key,
                chunk_index=int(row[f"videos/{key}/chunk_index"]),
                file_index=int(row[f"videos/{key}/file_index"]),
            )
            videos[key] = (path, int(round(float(row[f"videos/{key}/from_timestamp"]) * fps)))
    tasks = row.get("tasks") or [""]
    return {"fps": fps, "state": state.astype(np.float32), "videos": videos, "instruction": str(list(tasks)[0])}


class Video:
    """One camera's frames of the episode, RGB, decoded in order; after its last frame, its first again."""

    def __init__(self, path: Path, first: int, frames: int) -> None:
        self.path, self.first, self.frames = str(path), first, frames
        self.cap = None
        self.at = frames

    def next(self) -> np.ndarray:
        import cv2

        if self.at >= self.frames:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.path)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.first)
            self.at = 0
        ok, bgr = self.cap.read()
        if not ok:
            raise ValueError(f"{self.path}: cannot decode frame {self.first + self.at} (is OpenCV's codec there?)")
        self.at += 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


def gripper_units(cfg: dict, given: dict, info: dict | None) -> dict:
    """field -> (robot value at the data's 0, at its 1): ``--gripper`` over the config's ``units:``. Backend control
    needs one for every gripper of the data: control converts the robot units the client sends."""
    units = {k: (float(v[0]), float(v[1])) for k, v in cfg["units"].items()}
    units.update(given)
    grippers = ((info or {}).get("embodiment") or {}).get("grippers") or []
    missing = [g for g in grippers if g in cfg["state"] and g not in units]
    if cfg["backend"] == "control" and missing:
        raise ValueError(
            f"backend control sends robot units: give --gripper FIELD=OPEN,CLOSED for {missing} "
            "(control.layout.gripper's open and closed; G2: 0,-0.9)"
        )
    return units


class RecordedBody:
    """Puts the episode's next frame into ``sync`` per ``put_next``, as the robot's topics would; ``run`` at its fps."""

    def __init__(self, cfg: dict, sync, episode: dict, state_fields, grippers: dict, videos: dict, now=time.time):
        self.sync, self.episode, self.grippers, self.now = sync, episode, grippers, now
        self.slices, start = {}, 0
        for name, dim in state_fields:
            spec = cfg["state"].get(name)
            if spec is not None and spec["type"] != "constant":
                self.slices[name] = slice(start, start + int(dim))
            start += int(dim)
        if start != episode["state"].shape[1]:
            raise ValueError(f"the server's state is {start} wide, the episode's {episode['state'].shape[1]}")
        frames = len(episode["state"])
        self.videos = {cam: Video(*episode["videos"][key], frames) for cam, key in videos.items()}
        self.at = 0

    def put_next(self) -> None:
        stamp, out = self.now(), {}
        for cam, video in self.videos.items():
            out[cam] = video.next()
        row = self.episode["state"][self.at % len(self.episode["state"])]
        for name, cut in self.slices.items():
            value = row[cut].astype(np.float32)
            if name in self.grippers:
                opened, closed = self.grippers[name]
                value = opened + value * (closed - opened)
            out[name] = value
        # the trigger camera last: a reader that sees its new frame finds every other source at the same stamp
        for key in sorted(out, key=lambda k: k == self.sync.trigger):
            self.sync.stamped[key] = True
            self.sync.put(key, stamp, out[key])
        self.at += 1

    def run(self, stop: threading.Event) -> None:
        period, deadline = 1.0 / self.episode["fps"], time.monotonic()
        try:
            while not stop.is_set():
                self.put_next()
                deadline += period
                stop.wait(max(0.0, deadline - time.monotonic()))
        except Exception:
            log.exception("the recorded body stopped")
            stop.set()

    def close(self) -> None:
        for video in self.videos.values():
            video.close()


def video_keys(cameras, info: dict | None, given: list[str]) -> dict:
    """Each camera's video key: ``--video CAMERA=KEY``, else the served embodiment's (``/info``), else
    ``observation.images.<camera>``."""
    served = ((info or {}).get("embodiment") or {}).get("cameras") or {}
    keys = {cam: (served.get(cam) or {}).get("video") or f"observation.images.{cam}" for cam in cameras}
    return keys | dict(v.split("=", 1) for v in given)


def _pair(text: str) -> tuple:
    name, ends = text.split("=", 1)
    opened, closed = (float(x) for x in ends.split(","))
    return name, (opened, closed)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", required=True, help="a LeRobot v3 dataset")
    p.add_argument("--episode", type=int, required=True)
    p.add_argument("--gripper", action="append", default=[], metavar="FIELD=OPEN,CLOSED", help="robot units")
    p.add_argument("--video", action="append", default=[], metavar="CAMERA=KEY", help="the camera's video key")
    p.add_argument("--probe", type=float, metavar="SECONDS", help="report the sources and their sync, no server")
    p.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl+C)")
    args = p.parse_args(argv)
    client.setup_logging()
    cfg = client.load_config(args.config)
    info = client.server_info(cfg)
    fields = ((info or {}).get("handshake") or {}).get("layout", {}).get("state_fields")
    if not fields:
        log.error("the replay cuts the state by the policy server's handshake: no /info at policy_info %r",
                  cfg["policy_info"])  # fmt: skip
        return 1
    try:
        episode = read_episode(Path(args.data_root), args.episode)
        grippers = gripper_units(cfg, dict(_pair(g) for g in args.gripper), info)
        keys = video_keys(cfg["cameras"], info, args.video)
        if missing := {cam: key for cam, key in keys.items() if key not in episode["videos"]}:
            raise ValueError(f"no video for {missing}; the episode has {sorted(episode['videos'])} (--video)")
        sync = client.ObservationSynchronizer(cfg)
        body = RecordedBody(cfg, sync, episode, fields, grippers, keys)
    except ValueError as e:
        log.error("%s", e)
        return 1
    if cfg["instruction"] and cfg["instruction"] != episode["instruction"]:
        log.warning("the config's instruction %r is not this episode's %r", cfg["instruction"], episode["instruction"])
    log.info(
        "replaying episode %d of %s: %d frames at %.1f fps, looping; grippers in robot units %s; nothing is "
        "published anywhere",
        args.episode,
        args.data_root,
        len(episode["state"]),
        episode["fps"],
        grippers,
    )
    stop = threading.Event()
    feeder = threading.Thread(target=body.run, args=(stop,), daemon=True)
    feeder.start()
    end = time.monotonic() + args.seconds if args.seconds else None

    def ok() -> bool:
        return not stop.is_set() and (end is None or time.monotonic() < end)

    try:
        if args.probe:
            return client.probe(cfg, sync, time.time, ok, args.probe)
        try:
            runner = client.RosClientRunner(cfg, client.build_backend(cfg), sync, lambda fields: None, time.time)
        except client.ClientHaltError as e:
            log.error("%s", e)
            return 1
        return client.run(runner, ok)
    except KeyboardInterrupt:
        return 0
    finally:
        stop.set()
        feeder.join(timeout=2.0)
        body.close()


if __name__ == "__main__":
    sys.exit(main())
