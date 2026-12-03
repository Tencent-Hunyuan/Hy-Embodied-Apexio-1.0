"""A robot body as PerAction sees it: one ``configs/embodiment/<robot>.yaml``, saved in every checkpoint's config.

Fields are ``[name, dim, kind]`` in vector order using the canonical semantic kind vocabulary shared with
``apexio.control.layout``: ``eef_pose``, ``eef_wrench``, ``gripper_aperture``, ``base_pose_se2``,
``base_velocity_se2``, ``joint_position``, ``joint_velocity``, ``padding``, ``other``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from apexio.schema import FIELD_KINDS

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "embodiment"
KINDS = tuple(sorted(FIELD_KINDS))
# z-score std floor per dim kind (near-constant dims: a torso, a gripper that never closes)
STD_FLOOR = {
    "pos": 0.01,
    "rot6d": 0.02,
    "gripper_aperture": 0.02,
    "eef_wrench": 0.02,
    "base_pose_se2": 0.02,
    "base_velocity_se2": 0.02,
    "joint_position": 0.02,
    "joint_velocity": 0.02,
    "padding": 0.02,
    "other": 0.02,
}
SOFT_TAIL = (5.0, 2.0)  # the pretraining data's normalize_soft_tail / _scale
IDENTITY_ROT6D = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
KEYS = (
    "name",
    "cameras",
    "state",
    "action",
    "grippers",
    "masked_state",
    "relative",
    "flip_rotation",
    "invert",
    "pretrain_slots",
)


@dataclass(frozen=True)
class EmbodimentField:
    name: str
    start: int
    stop: int
    kind: str

    @property
    def dims(self) -> slice:
        return slice(self.start, self.stop)

    @property
    def xyz(self) -> slice:
        return slice(self.start, self.start + 3)

    @property
    def rot6d(self) -> slice:
        return slice(self.start + 3, self.stop)


@dataclass(frozen=True)
class EmbodimentCamera:
    name: str
    video: str  # the LeRobot video key
    merge: bool  # 2x2 token merge in the model (vision.merged_cameras)
    pretrain: str | None  # the pretrained camera its per-camera weights start from (None: fresh)


def _fields(where: str, raw) -> tuple[EmbodimentField, ...]:
    out, cursor = [], 0
    for i, f in enumerate(raw or ()):
        if not (
            isinstance(f, (list, tuple))
            and len(f) == 3
            and isinstance(f[0], str)
            and type(f[1]) is int
            and f[1] > 0
            and f[2] in KINDS
        ):
            raise ValueError(f"embodiment.{where}[{i}] must be [name, dim > 0, kind in {KINDS}], got {f!r}")
        if f[2] == "eef_pose" and f[1] != 9:
            raise ValueError(f"embodiment.{where}.{f[0]}: an eef_pose is xyz + rot6d (9-D), got {f[1]}")
        out.append(EmbodimentField(f[0], cursor, cursor + f[1], f[2]))
        cursor += f[1]
    if not out or len({f.name for f in out}) != len(out):
        raise ValueError(f"embodiment.{where} needs uniquely named fields")
    return tuple(out)


@dataclass(frozen=True)
class Embodiment:
    name: str
    cameras: tuple[EmbodimentCamera, ...]
    state: tuple[EmbodimentField, ...]
    action: tuple[EmbodimentField, ...]
    grippers: tuple[str, ...] = ()
    masked_state: tuple[str, ...] = ()
    relative: tuple[str, ...] = ()
    flip_rotation: tuple[str, ...] = ()
    invert: tuple[str, ...] = ()
    pretrain_slots: Mapping[str, str] = field(default_factory=dict)
    _state: dict[str, EmbodimentField] = field(init=False, repr=False)
    _action: dict[str, EmbodimentField] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("embodiment.name is required (the stats key and the policy handshake embodiment)")
        if not self.cameras:
            raise ValueError("embodiment.cameras must name at least one camera")
        object.__setattr__(self, "pretrain_slots", dict(self.pretrain_slots))
        object.__setattr__(self, "_state", {f.name: f for f in self.state})
        object.__setattr__(self, "_action", {f.name: f for f in self.action})
        self._check()

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> Embodiment:
        d = dict(d or {})
        unknown = sorted(set(d) - set(KEYS))
        if unknown:
            raise ValueError(f"embodiment: unknown keys {unknown}")
        name = str(d.get("name") or "")
        if not name:
            raise ValueError("embodiment.name is required (the stats key and the policy handshake embodiment)")
        cams = []
        for cam_name, spec in (d.get("cameras") or {}).items():
            spec = dict(spec or {})
            if set(spec) - {"video", "merge", "pretrain"} or not spec.get("video"):
                raise ValueError(
                    f"embodiment.cameras.{cam_name} needs video (and optionally merge, pretrain), got {spec}"
                )
            cams.append(
                EmbodimentCamera(
                    str(cam_name), str(spec["video"]), bool(spec.get("merge", False)), spec.get("pretrain")
                )
            )
        if not cams:
            raise ValueError("embodiment.cameras must name at least one camera")

        def names(key: str) -> tuple[str, ...]:
            return tuple(str(x) for x in d.get(key) or ())

        return cls(
            name=name,
            cameras=tuple(cams),
            state=_fields("state", d.get("state")),
            action=_fields("action", d.get("action")),
            grippers=names("grippers"),
            masked_state=names("masked_state"),
            relative=names("relative"),
            flip_rotation=names("flip_rotation"),
            invert=names("invert"),
            pretrain_slots={str(k): str(v) for k, v in (d.get("pretrain_slots") or {}).items()},
        )

    def _check(self) -> None:
        both = set(self._state) | set(self._action)
        empty = EmbodimentField("", 0, 0, "")
        bad = {
            "grippers": [
                g for g in self.grippers if g not in self._action or self._action[g].stop - self._action[g].start != 1
            ],
            "masked_state": [m for m in self.masked_state if m not in self._state],
            "relative": [
                r
                for r in self.relative
                if self._state.get(r, empty).kind != "eef_pose" or self._action.get(r, empty).kind != "eef_pose"
            ],
            "flip_rotation": [
                r
                for r in self.flip_rotation
                if r not in both or any(v[r].kind != "eef_pose" for v in (self._state, self._action) if r in v)
            ],
            "invert": [r for r in self.invert if r not in both],
            "pretrain_slots": [r for r in self.pretrain_slots if r not in both],
        }
        hints = {
            "grippers": "1-D action fields",
            "masked_state": "state fields",
            "relative": "eef_pose fields in both state and action",
            "flip_rotation": "eef_pose fields",
            "invert": "state / action fields",
            "pretrain_slots": "state / action fields",
        }
        for key, wrong in bad.items():
            if wrong:
                raise ValueError(f"embodiment.{key} must name {hints[key]}, got {wrong}")

    @property
    def state_dim(self) -> int:
        return self.state[-1].stop

    @property
    def action_dim(self) -> int:
        return self.action[-1].stop

    def fields(self, vector: str) -> tuple[EmbodimentField, ...]:
        return self.state if vector == "state" else self.action

    def field(self, vector: str, name: str) -> EmbodimentField:
        return (self._state if vector == "state" else self._action)[name]

    @property
    def gripper_dims(self) -> list[int]:
        return [self._action[g].start for g in self.grippers]

    @property
    def state_gripper_dims(self) -> list[int]:
        return [self._state[g].start for g in self.grippers if g in self._state]

    @property
    def masked_state_dims(self) -> list[int]:
        return [d for m in self.masked_state for d in range(self._state[m].start, self._state[m].stop)]

    def dim_kinds(self, vector: str) -> list[str]:
        """Per-dim kind of a vector (``eef_pose`` expands to pos x 3 + rot6d x 6): the key of its std floor."""
        kinds: list[str] = []
        for f in self.fields(vector):
            kinds += ["pos"] * 3 + ["rot6d"] * 6 if f.kind == "eef_pose" else [f.kind] * (f.stop - f.start)
        return kinds

    def eval_components(self) -> dict[str, tuple[int, int]]:
        return {f.name: (f.start, f.stop) for f in self.action}

    def apply_to_model(self, model_cfg) -> None:
        from omegaconf import OmegaConf

        want = {
            "vision.cameras": [c.name for c in self.cameras],
            "vision.merged_cameras": [c.name for c in self.cameras if c.merge],
            "layout.action_dim": self.action_dim,
            "layout.state_dim": self.state_dim,
            "layout.gripper_dims": self.gripper_dims,
        }
        for key, value in want.items():
            have = OmegaConf.select(model_cfg, key, default=None)
            if have is not None:
                have = OmegaConf.to_object(have) if OmegaConf.is_config(have) else have
                if (list(have) if isinstance(value, list) else have) != value:
                    raise ValueError(f"model.{key}={have!r} but embodiment {self.name!r} has {value!r}")
            OmegaConf.update(model_cfg, key, value, merge=False, force_add=True)

    def align(self, x: np.ndarray, vector: str) -> np.ndarray:
        out = np.array(x, dtype=np.float32, copy=True)
        fields = self._state if vector == "state" else self._action
        for name in self.flip_rotation:
            if name in fields:
                out[..., fields[name].rot6d] *= -1.0
        idx = [fields[n].start for n in self.invert if n in fields]
        if idx:
            out[..., idx] = 1.0 - out[..., idx]
        return out

    def relative_actions(self, action: np.ndarray, state: np.ndarray) -> np.ndarray:
        out = np.array(action, dtype=np.float64, copy=True)
        state = np.asarray(state, dtype=np.float64)
        for name in self.relative:
            s, a = self._state[name], self._action[name]
            r0 = rot6d_to_matrix_batch(state[s.rot6d])
            out[:, a.xyz] = (out[:, a.xyz] - state[s.xyz]) @ r0
            rel = r0.T @ rot6d_to_matrix_batch(out[:, a.rot6d])
            out[:, a.rot6d] = np.concatenate([rel[:, :, 0], rel[:, :, 1]], axis=1)
        return out.astype(np.float32)

    def absolute_actions(self, action: np.ndarray, state: np.ndarray) -> np.ndarray:
        out = np.array(action, dtype=np.float64, copy=True)
        state = np.asarray(state, dtype=np.float64)
        for name in self.relative:
            s, a = self._state[name], self._action[name]
            r0 = rot6d_to_matrix_batch(orthonormal_rot6d(state[s.rot6d]))
            out[:, a.xyz] = state[s.xyz] + out[:, a.xyz] @ r0.T
            r = r0 @ rot6d_to_matrix_batch(orthonormal_rot6d(out[:, a.rot6d]))
            out[:, a.rot6d] = np.concatenate([r[:, :, 0], r[:, :, 1]], axis=1)
        return out.astype(np.float32)

    def hold_action(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=np.float32)
        hold = np.zeros(self.action_dim, dtype=np.float32)
        for f in self.action:
            if f.name in self.relative:
                hold[f.xyz], hold[f.rot6d] = 0.0, IDENTITY_ROT6D
            elif f.name in self._state:
                hold[f.dims] = state[self._state[f.name].dims]
        return hold

    def rigid_shift(self, rows: np.ndarray, rng: np.random.Generator, root_pos: float, root_rot: float) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        r = Rotation.from_rotvec(rng.normal(0.0, root_rot, 3)).as_matrix() if root_rot > 0 else np.eye(3)
        t = rng.normal(0.0, root_pos, 3) if root_pos > 0 else np.zeros(3)
        v = np.asarray(rows, dtype=np.float64)
        shift = np.zeros_like(v)
        for name in self.relative:
            f = self._state[name]
            shift[:, f.xyz] = v[:, f.xyz] @ r.T + t - v[:, f.xyz]
            for col in (slice(f.rot6d.start, f.rot6d.start + 3), slice(f.rot6d.start + 3, f.rot6d.stop)):
                shift[:, col] = v[:, col] @ r.T - v[:, col]
        return shift


def load_embodiment(spec) -> Embodiment:
    if isinstance(spec, Embodiment):
        return spec
    if isinstance(spec, (str, os.PathLike)):
        from omegaconf import OmegaConf

        path = Path(spec)
        if not path.suffix:
            path = CONFIG_DIR / f"{spec}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"embodiment {spec!r}: no {path}")
        spec = OmegaConf.load(path)
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(spec):
            spec = OmegaConf.to_container(spec, resolve=True)
    except ImportError:  # pragma: no cover
        pass
    return Embodiment.from_dict(spec)


def rot6d_to_matrix_batch(r6: np.ndarray) -> np.ndarray:
    """Convert orthonormal 6D rotation batch ``[..., 6]`` (first two columns of R) to ``[..., 3, 3]``."""
    c0, c1 = r6[..., :3], r6[..., 3:]
    return np.stack([c0, c1, np.cross(c0, c1)], axis=-1)


def orthonormal_rot6d(r6: np.ndarray) -> np.ndarray:
    a, c = r6[..., :3], r6[..., 3:]
    with np.errstate(invalid="ignore", divide="ignore"):
        a = a / np.linalg.norm(a, axis=-1, keepdims=True)
        c = c - (a * c).sum(-1, keepdims=True) * a
        c = c / np.linalg.norm(c, axis=-1, keepdims=True)
    return np.concatenate([a, c], axis=-1)


def build_normalizer(stats: dict):
    """The z-score + soft-tail normalizer every embodiment uses (training and deploy)."""
    from apexio_peraction.data.transforms.normalize import Normalizer

    return Normalizer(stats=stats, soft_tail=SOFT_TAIL[0], soft_tail_scale=SOFT_TAIL[1])


class EmbodimentTransform:
    """Robot-space <-> model-space transform for a checkpoint's embodiment, handed to ``PerActionInferenceEngine``."""

    def __init__(self, embodiment: Embodiment, checkpoint_dir: str) -> None:
        from apexio_peraction.data.transforms.normalize import STATS_FILE, load_mode_stats

        self.embodiment = embodiment
        self.name = embodiment.name
        self.masked_state_dims = tuple(embodiment.masked_state_dims)
        stats_path = os.path.join(checkpoint_dir, STATS_FILE)
        if not os.path.exists(stats_path):
            raise FileNotFoundError(
                f"{STATS_FILE} missing in checkpoint dir {checkpoint_dir}: not a run directory of this code "
                "(training writes it beside config.yaml)"
            )
        mode_stats = load_mode_stats(stats_path, self.name)
        if mode_stats is None:
            raise KeyError(f"{stats_path} has no {self.name!r} stats; rebuild it with `apexio-peraction data stats`")
        logger.info("[normalizer] %s z-score, soft tail %s, dim %d", self.name, SOFT_TAIL, len(mode_stats["mean"]))
        self.normalizer = build_normalizer(mode_stats)

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str) -> EmbodimentTransform:
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(os.path.join(checkpoint_dir, "config.yaml"))
        if OmegaConf.select(cfg, "embodiment", default=None) is None:
            raise KeyError(f"{checkpoint_dir}/config.yaml has no embodiment section")
        embodiment = load_embodiment(cfg.embodiment)
        embodiment.apply_to_model(cfg.model)
        return cls(embodiment, checkpoint_dir)

    def model_state(self, raw: np.ndarray) -> np.ndarray:
        return self.embodiment.align(np.asarray(raw, dtype=np.float32).reshape(-1), "state")

    def robot_actions(self, actions: np.ndarray, state: np.ndarray) -> np.ndarray:
        return self.embodiment.align(self.embodiment.absolute_actions(actions, state), "action")

    def model_actions(self, raw_actions: np.ndarray, aligned_state: np.ndarray) -> np.ndarray:
        aligned = self.embodiment.align(np.asarray(raw_actions, dtype=np.float32), "action")
        return self.embodiment.relative_actions(aligned, aligned_state)
