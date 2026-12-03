"""LeRobot v3 reader for PerAction post-training, for any body described by an embodiment (``data.embodiment``).

The dataset has ``observation.state`` and ``action`` (the embodiment's dims) and one mp4 per episode and camera under
the embodiment's video keys; any camera set works (a head camera alone too). On the shared fields the action is the
command the robot was sent or the next state, ``action[t] == state[t + 1]`` (``deploy_info.action_leads`` tells
them apart); the reader treats both alike.

Time (horizon ``num_frames - 1`` control steps, frames at ``range(0, num_frames, video_stride)``): a control step is
``round(fps / target_fps)`` frames (2 at 30 fps -> 15 Hz). For anchor ``t`` (a source frame):

* ``state = state[t]``, ``state_future[k] = state[t + step * (k + 1)]``, ``k < horizon``,
* ``action[k] = action[t + step * (k + 1) - 1]`` (the command that produces ``state_future[k]``),
* video frames at ``t + step * o`` for ``o`` in the frame offsets,
* indices past the episode end are clamped (hold-last) and masked,
* ``cognition_sys1_images`` are frame 0 of every camera (train: a frame drawn from the first ``cognition_sys1_jitter_s`` s).

Both vectors are put in the pretraining-aligned frame (``Embodiment.align``) and the ``relative`` action poses in the
current frame; ``hold_raw`` is the do-nothing action. z-score with the pretraining soft tail (``SOFT_TAIL``) over
``apexio-peraction data stats`` stats (relative-pose rot6d pinned to identity, a per-kind std floor on near-constant
dims), images center-cropped to the ``H:W`` aspect, the instruction wrapped with ``PROMPT_PREFIX``, and ``state_aug`` (one shared
rigid base transform of the relative poses, added in the affine scale). ``masked_state`` dims are zeroed after
normalisation in the current and the future state and their future-state loss is masked; deploy zeroes the same dims.
Split: ``val_every`` holds out every ``val_every``-th episode of each task (by episode index, offset ``val_every //
2``).

    apexio-peraction data stats --embodiment <name | yaml> --data-root <dataset> --stats-out <stats.safetensors>
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from apexio_peraction.config import get_cfg
from apexio_peraction.data.embodiment import STD_FLOOR, Embodiment, build_normalizer, load_embodiment
from apexio_peraction.data.transforms.clip_augment import ClipAugmentation
from apexio_peraction.data.transforms.normalize import (
    _NORMALIZE_STATS_KEY,
    Normalizer,
    load_mode_stats,
    stats_recipe,
)
from apexio_peraction.data.video_io import decode_video_frames
from apexio_peraction.model.config import PROMPT_PREFIX

logger = logging.getLogger(__name__)

MIN_EPISODE_LEN = 10
COGNITION_SYS1_CACHE = 512  # frame-0 images of this many episodes kept per worker
DATA_KEYS = ("data_root", "normalization_stats_path", "val_every", "max_episodes", "image_aug", "image_clean_p",
             "num_frames", "video_stride", "target_fps", "anchor_stride", "image_height", "image_width",
             "cognition_sys1_jitter_s", "state_aug", "eval_components")  # fmt: skip


def keep_image_aug(clean_p: float) -> bool:
    """One coin per sample. False: every camera stays pixel-clean, the view deploy sees (``clean_p`` is that share);
    the image aug and Cognition-Sys1's photometric aug both follow this coin."""
    p = float(clean_p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"image_clean_p = {clean_p} is not in [0, 1]")
    return random.random() >= p


def task_slug(index: int, text: str) -> str:
    return f"t{index}_" + re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def _matrix(table, name: str, dim: int) -> np.ndarray:
    """``[N, dim]`` float32 of a fixed-width list column."""
    col = table.column(name).combine_chunks()
    flat = col.flatten().to_numpy(zero_copy_only=False)
    return np.ascontiguousarray(flat.reshape(len(col), dim), dtype=np.float32)


def _state_aug(state_aug: dict | None, emb: Embodiment, split: str) -> dict | None:
    """The ``state_aug`` scales the train split applies (None: none)."""
    if state_aug and set(state_aug) - {"root_pos", "root_rot"}:
        raise ValueError(f"state_aug keys must be root_pos / root_rot, got {sorted(state_aug)}")
    if state_aug and not emb.relative:
        raise ValueError(f"state_aug moves the relative poses; embodiment {emb.name!r} has none")
    if not (state_aug and split == "train"):
        return None
    return {k: float(state_aug.get(k, 0.0)) for k in ("root_pos", "root_rot")}


def _check_features(features: dict, emb: Embodiment, video_keys: dict, root: Path) -> None:
    """The dataset's action / state widths and camera videos are the embodiment's."""
    for name, dim in (("action", emb.action_dim), ("observation.state", emb.state_dim)):
        if tuple(features[name]["shape"]) != (dim,):
            raise ValueError(f"{name} shape {features[name]['shape']} != ({dim},) of embodiment {emb.name!r}")
    missing = [k for k in video_keys.values() if k not in features]
    if missing:
        raise ValueError(f"{root}: no video {missing} for the cameras of embodiment {emb.name!r}")


def _episodes(data_root: str, split: str, val_every: int, max_episodes: int | None) -> tuple:
    """The episodes of ``split`` (every ``val_every``-th of each task is val), long enough: ``(episodes, task
    names)``."""
    import pandas as pd

    root = Path(data_root)
    eps = pd.concat(
        [pq.read_table(f).to_pandas() for f in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))]
    )
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    eps["task"] = [t[0] if len(t) else "" for t in eps["tasks"]]
    tasks = pq.read_table(root / "meta" / "tasks.parquet").to_pandas()  # index = task text
    task_ids = {text: int(row["task_index"]) for text, row in tasks.iterrows()}
    eps["task_id"] = eps["task"].map(task_ids)
    task_names = [task_slug(i, t) for t, i in sorted(task_ids.items(), key=lambda kv: kv[1])]
    rank = eps.groupby("task_id").cumcount()  # position within the task, by episode index
    is_val = (rank % max(int(val_every), 1)) == (max(int(val_every), 1) // 2) if val_every else rank < 0
    eps = eps[is_val if split == "val" else ~is_val]
    eps = eps[eps["length"] >= MIN_EPISODE_LEN].reset_index(drop=True)
    if max_episodes:
        eps = eps.iloc[: int(max_episodes)].reset_index(drop=True)
    if eps.empty:
        raise ValueError(f"{split}: no episodes in {data_root} (val_every={val_every})")
    return eps, task_names


def _stats(path: str, name: str, step: int, horizon: int) -> tuple[dict, dict]:
    """The embodiment's action stats by mode and its state stats, made for this reader's step x horizon."""
    made = stats_recipe(path)
    if made and (int(made["step"]), int(made["horizon"])) != (step, horizon):
        raise ValueError(
            f"{path}: stats of step {made['step']} x horizon {made['horizon']}, this reader "
            f"cuts step {step} x horizon {horizon}: rerun apexio-peraction data stats with --target-fps / --horizon"
        )
    stats = load_mode_stats(path, name)
    if stats is None or _NORMALIZE_STATS_KEY not in stats:
        raise KeyError(f"{path} lacks {name!r} / {name + '_state'!r} stats")
    state_stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.pop(_NORMALIZE_STATS_KEY).items()}
    return {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}, state_stats


class LeRobotDataset(Dataset):
    @classmethod
    def from_config(cls, config, embodiment, split: str = "train"):
        """``data`` config + embodiment -> dataset; ``eval_components`` belongs to the trainer."""
        keys = set(config.keys()) if hasattr(config, "keys") else set()
        unknown = sorted(keys - set(DATA_KEYS))
        if unknown:
            raise KeyError(f"data: unknown keys {unknown}; the reader reads {list(DATA_KEYS)}")

        def get(key, default=None):
            return get_cfg(config, key, default)

        return cls(
            load_embodiment(embodiment),
            data_root=get("data_root"),
            split=split,
            val_every=int(get("val_every", 30)),
            normalization_stats_path=get("normalization_stats_path"),
            image_aug=get("image_aug") if split == "train" else None,
            image_clean_p=float(get("image_clean_p", 0.0) or 0.0),
            num_frames=int(get("num_frames", 16)),
            video_stride=int(get("video_stride", 15)),
            target_fps=float(get("target_fps", 15)),
            anchor_stride=int(get("anchor_stride", 1)),
            image_height=int(get("image_height", 192)),
            image_width=int(get("image_width", 256)),
            max_episodes=get("max_episodes"),
            cognition_sys1_jitter_s=float(get("cognition_sys1_jitter_s", 0.0) or 0.0),
            state_aug=get("state_aug") if split == "train" else None,
        )

    def __init__(
        self,
        embodiment: Embodiment,
        data_root: str,
        *,
        split: str = "train",
        val_every: int = 30,
        normalization_stats_path: str | None = None,
        image_aug: dict | None = None,
        image_clean_p: float = 0.0,
        num_frames: int = 16,
        video_stride: int = 15,
        target_fps: float = 15.0,
        anchor_stride: int = 1,
        image_height: int = 192,
        image_width: int = 256,
        max_episodes: int | None = None,
        cognition_sys1_jitter_s: float = 0.0,
        state_aug: dict | None = None,
    ) -> None:
        super().__init__()
        if split not in ("train", "val"):
            raise ValueError(f"split must be train|val, got {split!r}")
        self.embodiment = emb = embodiment
        self.cognition_sys1_jitter_s = float(cognition_sys1_jitter_s) if split == "train" else 0.0
        self._state_aug = _state_aug(state_aug, emb, split)
        self.root = Path(data_root)
        self.split = split
        info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(info["fps"])
        self.step = max(1, int(round(self.fps / float(target_fps))))
        self.num_frames = int(num_frames)
        self.horizon = self.num_frames - 1
        self.frame_offsets = list(range(0, self.num_frames, int(video_stride)))
        self.anchor_stride = max(1, int(anchor_stride))
        self.image_height, self.image_width = int(image_height), int(image_width)
        self.cameras = [c.name for c in emb.cameras]
        self._video_keys = {c.name: c.video for c in emb.cameras}
        self.video_path_template = info["video_path"]
        _check_features(info["features"], emb, self._video_keys, self.root)
        self.masked_state_dims = np.asarray(emb.masked_state_dims, dtype=np.int64)
        self._state_keep = np.ones(emb.state_dim, dtype=bool)
        self._state_keep[self.masked_state_dims] = False
        self.image_aug = ClipAugmentation.from_config(image_aug)
        self._image_clean_p = float(image_clean_p) if split == "train" else 1.0

        # episodes: task text, length, row offset into the concatenated data, video file per camera
        eps, self.task_names = _episodes(data_root, split, val_every, max_episodes)
        self.eps = eps
        self.ep_from = eps["dataset_from_index"].to_numpy(np.int64)
        self.ep_len = eps["length"].to_numpy(np.int64)
        self.ep_index = eps["episode_index"].to_numpy(np.int64)
        self.ep_task = eps["task_id"].to_numpy(np.int64)
        self.ep_text = eps["task"].tolist()
        self._video_cols = {
            cam: (
                eps[f"videos/{key}/chunk_index"].to_numpy(np.int64),
                eps[f"videos/{key}/file_index"].to_numpy(np.int64),
                eps[f"videos/{key}/from_timestamp"].to_numpy(np.float64),
            )
            for cam, key in self._video_keys.items()
        }

        # samples: every anchor_stride-th frame of every kept episode
        counts = -(-self.ep_len // self.anchor_stride)
        self._starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        logger.info("[%s:%s] %d episodes, %d samples (step %d frames, %d tasks)", emb.name, split, len(eps),
                    int(self._starts[-1]), self.step, len(self.task_names))  # fmt: skip

        self._load_arrays(int(eps["dataset_to_index"].max()))
        self.states, self.actions = emb.align(self.states, "state"), emb.align(self.actions, "action")
        self._cognition_sys1_cache: OrderedDict = OrderedDict()

        if not normalization_stats_path or not os.path.isfile(normalization_stats_path):
            raise FileNotFoundError(f"normalization_stats_path={normalization_stats_path!r} missing; build it with "
                                    "`apexio-peraction data stats`")  # fmt: skip
        self.normalization_stats_path = normalization_stats_path
        self._mode_stats, state_stats = _stats(normalization_stats_path, emb.name, self.step, self.horizon)
        self._action_normalizer = build_normalizer(self._mode_stats)
        # as deploy: the action block unnormalizes actions, the sibling _state block normalizes the state
        self._normalizer = build_normalizer({**self._mode_stats, _NORMALIZE_STATS_KEY: state_stats})

    def _load_arrays(self, total: int) -> None:
        """All of ``action`` / ``observation.state`` in memory (float32; ~0.3 GB at 750k frames), in dataset order."""
        files = sorted((self.root / "data").glob("chunk-*/file-*.parquet"))
        actions, states, index = [], [], []
        for f in files:
            t = pq.read_table(f, columns=["action", "observation.state", "index"])
            actions.append(_matrix(t, "action", self.embodiment.action_dim))
            states.append(_matrix(t, "observation.state", self.embodiment.state_dim))
            index.append(t.column("index").to_numpy())
        index = np.concatenate(index)
        order = np.argsort(index, kind="stable")
        if not (np.diff(index[order]) == 1).all() or index[order][0] != 0:
            raise ValueError(f"{self.root}/data: frame index is not 0..N-1 contiguous")
        self.actions = np.concatenate(actions)[order]
        self.states = np.concatenate(states)[order]
        if len(self.actions) < total:
            raise ValueError(f"{self.root}/data has {len(self.actions)} rows, episodes need {total}")

    # ------------------------------------------------------------------ metadata

    @property
    def normalizer(self) -> Normalizer:
        return self._normalizer

    def __len__(self) -> int:
        return int(self._starts[-1])

    def _locate(self, index: int) -> tuple[int, int]:
        ep = int(np.searchsorted(self._starts, index, side="right")) - 1
        return ep, (index - int(self._starts[ep])) * self.anchor_stride

    def task_of(self, index: int) -> str:
        return self.task_names[int(self.ep_task[self._locate(index)[0]])]

    def task_groups(self) -> dict[str, list[int]]:
        ep_of = np.repeat(np.arange(len(self.ep_len)), np.diff(self._starts))
        groups: dict[str, list[int]] = {}
        for name_id in np.unique(self.ep_task):
            groups[self.task_names[int(name_id)]] = np.flatnonzero(self.ep_task[ep_of] == name_id).tolist()
        return groups

    # ------------------------------------------------------------------ sample

    def _prompt(self, ep: int) -> str:
        return PROMPT_PREFIX + self.ep_text[ep]

    def _video_file(self, ep: int, cam: str) -> str:
        chunk, file, _ = self._video_cols[cam]
        return str(
            self.root
            / self.video_path_template.format(
                video_key=self._video_keys[cam], chunk_index=int(chunk[ep]), file_index=int(file[ep])
            )
        )

    def _decode(self, ep: int, cam: str, frames: list[int]) -> np.ndarray:
        """uint8 ``[len(frames), 3, H, W]``: center-cropped to the ``H:W`` aspect and resized as the pretraining data
        (``decode_video_frames``; deploy: ``ObservationPreprocessor``, the same ``fit_image``)."""
        offset = int(round(self._video_cols[cam][2][ep] * self.fps))
        ids = [f + offset for f in frames]
        imgs = decode_video_frames(self._video_file(ep, cam), ids, self.image_height, self.image_width)
        return np.stack([np.asarray(im) for im in imgs]).transpose(0, 3, 1, 2)

    def _cognition_sys1_frames(self, ep: int) -> np.ndarray:
        """uint8 ``[n_cam, 3, H, W]``: frame 0 of every camera (per-worker LRU: every sample of an episode reads it),
        or in training with ``cognition_sys1_jitter_s`` a uniform pick from the episode's first seconds."""
        span = min(int(self.fps * self.cognition_sys1_jitter_s), int(self.ep_len[ep]))
        frame = random.randrange(span) if span > 1 else 0
        cache, key = self._cognition_sys1_cache, (ep, frame)
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        frames = np.stack([self._decode(ep, cam, [frame])[0] for cam in self.cameras])
        cache[key] = frames
        if len(cache) > COGNITION_SYS1_CACHE:
            cache.popitem(last=False)
        return frames

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        """State rows (current / future) normalised, masked dims zeroed."""
        out = self._normalizer.normalize(x).astype(np.float32)
        out[..., self.masked_state_dims] = 0.0
        return out

    def _normalize_action(self, x: np.ndarray) -> np.ndarray:
        return self._action_normalizer.normalize(x).astype(np.float32)

    def __getitem__(self, index: int) -> dict:
        for _ in range(8):  # a corrupt / short video: draw another sample instead of killing the run
            try:
                return self._sample(index)
            except (RuntimeError, OSError) as e:
                logger.warning(
                    "[%s] sample %d failed (%s: %s), redrawing", self.embodiment.name, index, type(e).__name__, e
                )
                index = random.randrange(len(self))
        return self._sample(index)

    def _sample(self, index: int) -> dict:
        emb = self.embodiment
        ep, t = self._locate(index)
        n, base, step = int(self.ep_len[ep]), int(self.ep_from[ep]), self.step
        ks = step * (1 + np.arange(self.horizon))
        fut_pad = t + ks >= n
        act_pad = t + ks - 1 >= n
        frame_planned = t + step * np.asarray(self.frame_offsets)
        frame_pad = frame_planned >= n

        state = self.states[base + t]
        state_future = self.states[base + np.minimum(t + ks, n - 1)]
        action = self.actions[base + np.minimum(t + ks - 1, n - 1)]
        action = emb.relative_actions(action, state)
        proprio, future = self._normalize(state[None]), self._normalize(state_future)
        if self._state_aug is not None:
            # in the affine scale after the normalization, as the pretraining data: clean rows stay what deploy feeds
            shift = emb.rigid_shift(np.concatenate([state[None], state_future]),
                                    np.random.default_rng(random.getrandbits(64)), **self._state_aug)  # fmt: skip
            shift = (shift * self._normalizer.state_inv_std).astype(np.float32)
            shift[:, self.masked_state_dims] = 0.0
            proprio, future = proprio + shift[:1], future + shift[1:]
        frame_ids = np.minimum(frame_planned, n - 1).tolist()
        images = torch.from_numpy(np.stack([self._decode(ep, cam, frame_ids) for cam in self.cameras]))
        cognition_sys1_images = torch.from_numpy(self._cognition_sys1_frames(ep).copy())

        augment = self.split == "train" and keep_image_aug(self._image_clean_p)
        if augment and self.image_aug is not None:
            images = self.image_aug(images)

        sample = {
            "images": images,
            "cognition_sys1_images": cognition_sys1_images,
            "augment_images": augment,
            "camera_names": self.cameras,
            "video_mask": torch.from_numpy(~frame_pad),
            "proprio": torch.from_numpy(proprio),
            "state_raw": torch.from_numpy(state),
            "hold_raw": torch.from_numpy(emb.hold_action(state)),
            "state_future": torch.from_numpy(future),
            "state_future_mask": torch.from_numpy(~fut_pad[:, None] & self._state_keep[None, :]),
            "action": torch.from_numpy(self._normalize_action(action)),
            "action_mask": torch.from_numpy(np.repeat(~act_pad[:, None], emb.action_dim, axis=1)),
            "instruction": self._prompt(ep),
            "task_name": self.task_names[int(self.ep_task[ep])],
            "episode_path": f"{emb.name}/ep{int(self.ep_index[ep]):05d}",
            "start_frame": t,
        }
        sample["step_progress"] = torch.tensor(t / max(n - 1, 1), dtype=torch.float32)
        sample["progress_valid"] = torch.tensor(True)
        return sample


# ---------------------------------------------------------------------- preparation CLI


def finalize_stats(values: np.ndarray, embodiment: Embodiment, vector: str) -> dict:
    """Per-dim stats of ``vector`` (``state`` / ``action``) rows ``[N, D]`` as the pretraining data's
    ``finalize_stats`` (mean / std / min / max / q01 / q99), with the relative-pose rot6d pinned to identity (the
    pretrained slots), the masked state dims identity, and a per-kind std floor (``STD_FLOOR``) so near-constant dims
    (a torso, a gripper that never closes) do not blow up at deploy. Other rot6d (e.g. a torso at a constant
    non-identity rotation) is standardised like the rest."""
    from apexio_peraction.data.transforms.normalize import pin_rot6d_identity

    v = np.asarray(values, dtype=np.float64)
    q01, q99 = np.quantile(v, [0.01, 0.99], axis=0)
    floor = np.array([STD_FLOOR.get(k, STD_FLOOR["other"]) for k in embodiment.dim_kinds(vector)])
    stats = {
        "mean": v.mean(0),
        "std": np.maximum(v.std(0), floor),
        "min": v.min(0),
        "max": v.max(0),
        "q01": q01,
        "q99": q99,
    }
    stats = {k: x.astype(np.float32) for k, x in stats.items()}
    pinned = [embodiment.field(vector, name).rot6d for name in embodiment.relative]
    pin_rot6d_identity(stats, [d for r in pinned for d in range(r.start, r.stop)])
    if vector == "state":
        for k, x in {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0, "q01": -1.0, "q99": 1.0}.items():
            stats[k][embodiment.masked_state_dims] = x
    stats["count"] = np.int64(len(v))
    return stats


def build_stats(
    data_root: str, embodiment: Embodiment, *, target_fps: float = 15.0, horizon: int = 15, frame_stride: int = 10
) -> dict:
    """``{name: action stats, name_state: state stats}`` in the reader's representation, as the pretraining data's
    ``compute_stats``: the state over every ``frame_stride``-th frame, the action over the relative chunks anchored
    there (step ``round(fps / target_fps)``, ``horizon`` steps, hold-last at the episode end)."""
    emb = embodiment
    root = Path(data_root)
    fps = float(json.loads((root / "meta" / "info.json").read_text())["fps"])
    step = max(1, int(round(fps / target_fps)))
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    tabs = [pq.read_table(f, columns=["action", "observation.state", "index", "episode_index"]) for f in files]
    index = np.concatenate([t.column("index").to_numpy() for t in tabs])
    order = np.argsort(index, kind="stable")
    actions = emb.align(np.concatenate([_matrix(t, "action", emb.action_dim) for t in tabs])[order], "action")
    states = emb.align(np.concatenate([_matrix(t, "observation.state", emb.state_dim) for t in tabs])[order], "state")
    epi = np.concatenate([t.column("episode_index").to_numpy() for t in tabs])[order]
    starts = np.r_[0, np.flatnonzero(np.diff(epi)) + 1, len(epi)]
    ks = step * (1 + np.arange(horizon))
    s_rows, a_rows = [], []
    for a, b in zip(starts[:-1], starts[1:]):
        n = b - a
        for t in range(int(epi[a]) % frame_stride, n, frame_stride):
            s_rows.append(states[a + t])
            a_rows.append(emb.relative_actions(actions[a + np.minimum(t + ks - 1, n - 1)], states[a + t]))
    return {
        emb.name: finalize_stats(np.concatenate(a_rows), emb, "action"),
        emb.name + "_state": finalize_stats(np.stack(s_rows), emb, "state"),
    }
