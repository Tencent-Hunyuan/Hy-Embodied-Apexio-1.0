"""Robot layout from the deployment profile: wire state / action vectors, cameras, gripper units, base pose.

Field semantic kinds follow the shared canonical vocabulary across training embodiments and control layouts:
``eef_pose``, ``eef_wrench``, ``gripper_aperture``, ``base_pose_se2``, ``base_velocity_se2``, ``joint_position``,
``joint_velocity``, ``padding``, ``other``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from apexio.profile import reject_unknown
from apexio.schema import VELOCITY_KINDS, parse_field_specs


def _fields(where: str, raw: object) -> tuple[tuple[str, int, str], ...]:
    return tuple(spec.as_tuple() for spec in parse_field_specs(where, raw))


def _cameras(raw: Any) -> tuple[LayoutCamera, ...]:
    cams = []
    for name, spec in (raw or {}).items():
        spec = dict(spec or {})
        reject_unknown(f"layout.cameras.{name}", spec, ("aliases", "policy_name", "warmup_shape"))
        shape = tuple(spec.get("warmup_shape") or ())
        if not (len(shape) == 3 and shape[2] == 3 and all(type(x) is int and x > 0 for x in shape)):
            raise ValueError(f"layout.cameras.{name}.warmup_shape must be [H, W, 3]")
        cams.append(
            LayoutCamera(str(name), tuple(spec.get("aliases") or (name,)), str(spec.get("policy_name") or name), shape)
        )
    if not cams:
        raise ValueError("layout.cameras must name at least one camera")
    return tuple(cams)


def _gripper(grip: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "gripper_state": tuple(int(i) for i in grip.get("state_indices") or ()),
        "gripper_action": tuple(int(i) for i in grip.get("action_indices") or ()),
        "gripper_open": float(grip.get("open", 0.0)),
        "gripper_closed": float(grip.get("closed", 1.0)),
    }


def _parts_and_limits(d: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "parts": {str(k): tuple(str(f) for f in v or ()) for k, v in (d.get("parts") or {}).items()},
        "unactuated": tuple(str(f) for f in d.get("unactuated") or ()),
        "limits": {str(k): tuple(v) if isinstance(v, (list, tuple)) else v for k, v in (d.get("limits") or {}).items()},
    }


def _offsets(fields: Sequence[tuple[str, int, str]]) -> dict[str, slice]:
    out, cursor = {}, 0
    for name, dim, _ in fields:
        out[name] = slice(cursor, cursor + dim)
        cursor += dim
    return out


@dataclass(frozen=True)
class LayoutCamera:
    name: str
    aliases: tuple[str, ...]  # keys the robot client may use for this camera
    policy_name: str  # key the policy server expects
    warmup_shape: tuple[int, int, int]  # (H, W, 3) of the blank frame sent at warmup


@dataclass(frozen=True)
class Layout:
    embodiment: str
    cameras: tuple[LayoutCamera, ...]
    state_fields: tuple[tuple[str, int, str], ...]  # (name, dim, kind), in wire state order
    model_action_fields: tuple[tuple[str, int, str], ...]  # (name, dim, kind), in policy chunk order
    base_pose: str  # state / wire action field integrated from base_velocity ("" = no mobile base)
    base_velocity: str  # model action field (body vx, vy, wz) ("" = no mobile base)
    gripper_state: tuple[int, ...]  # state indices in robot units
    gripper_action: tuple[int, ...]  # model action indices in model units
    gripper_open: float  # robot units of model 0 (open)
    gripper_closed: float  # robot units of model 1 (closed)
    parts: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict
    )  # part name -> wire action fields; skills.<id>.active_part names one
    unactuated: tuple[str, ...] = ()  # state fields the robot client does not drive: skill poses ignore them
    limits: Mapping[str, Any] = field(
        default_factory=dict
    )  # velocity model action field -> max |value| per dim of a policy chunk

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Layout:
        d = dict(d or {})
        reject_unknown(
            "layout",
            d,
            (
                "embodiment",
                "cameras",
                "state_fields",
                "model_action_fields",
                "base",
                "gripper",
                "parts",
                "unactuated",
                "limits",
            ),
        )
        cams = _cameras(d.get("cameras"))
        state, model = (
            _fields("layout.state_fields", d.get("state_fields")),
            _fields("layout.model_action_fields", d.get("model_action_fields")),
        )
        base, grip = dict(d.get("base") or {}), dict(d.get("gripper") or {})
        reject_unknown("layout.base", base, ("pose", "velocity"))
        reject_unknown("layout.gripper", grip, ("state_indices", "action_indices", "open", "closed"))
        layout = cls(
            embodiment=str(d.get("embodiment") or ""),
            cameras=cams,
            state_fields=state,
            model_action_fields=model,
            base_pose=str(base.get("pose") or ""),
            base_velocity=str(base.get("velocity") or ""),
            **_gripper(grip),
            **_parts_and_limits(d),
        )
        layout._check()
        return layout

    def _check(self) -> None:
        if not self.state_fields or not self.model_action_fields:
            raise ValueError("layout needs state_fields and model_action_fields")
        if bool(self.base_pose) != bool(self.base_velocity):
            raise ValueError("layout.base needs both pose and velocity (or neither: a fixed base)")
        if self.has_base:
            self._check_base()
        self._check_gripper()
        self._check_parts()
        self._check_limits()

    def _check_base(self) -> None:
        if self.base_pose not in self.state_offsets or self.base_pose in {f[0] for f in self.model_action_fields}:
            raise ValueError("layout.base.pose must be a state field that the model does not output")
        if self.state_offsets[self.base_pose].stop - self.state_offsets[self.base_pose].start != 3:
            raise ValueError("layout.base.pose must be 3-D (x, y, yaw)")
        velocity = self.model_offsets.get(self.base_velocity)
        if velocity is None or velocity.stop - velocity.start != 3:
            raise ValueError("layout.base.velocity must be a 3-D model action field")
        want = {self.base_pose: "base_pose_se2", self.base_velocity: "base_velocity_se2"}
        bad = {f[0]: f[2] for f in self.state_fields + self.model_action_fields if want.get(f[0], f[2]) != f[2]}
        if bad:
            raise ValueError(
                f"layout.base: the pose field's kind must be base_pose_se2 and the velocity field's "
                f"base_velocity_se2, got {bad}"
            )

    def _check_gripper(self) -> None:
        if len(self.gripper_state) != len(self.gripper_action):
            raise ValueError("layout.gripper needs as many state_indices as action_indices")
        if any(not 0 <= i < self.state_dim for i in self.gripper_state) or any(
            not 0 <= i < self.model_action_dim for i in self.gripper_action
        ):
            raise ValueError("layout.gripper indices out of range")
        if self.gripper_open == self.gripper_closed:
            raise ValueError("layout.gripper open and closed must differ")

    def _check_parts(self) -> None:
        actions = {f[0] for f in self.action_fields}
        for name, members in self.parts.items():
            if not members or not set(members) <= actions:
                raise ValueError(f"layout.parts.{name} must list wire action fields, got {list(members)}")
        if not set(self.unactuated) <= set(self.state_offsets):
            raise ValueError(f"layout.unactuated must list state fields, got {list(self.unactuated)}")

    def _check_limits(self) -> None:
        for name, limit in self.limits.items():
            f = next((f for f in self.model_action_fields if f[0] == name and f[2] in VELOCITY_KINDS), None)
            ok = all(type(x) in (int, float) and 0 < x < float("inf") for x in np.atleast_1d(limit).tolist())
            if f is None or not ok or np.size(limit) not in (1, f[1]):
                raise ValueError(
                    f"layout.limits.{name} must be a positive max |value| (one, or one per dim) of a model "
                    f"action field with a kind in {sorted(VELOCITY_KINDS)}, got {limit!r}"
                )

    @property
    def has_base(self) -> bool:
        return bool(self.base_pose)

    @property
    def state_offsets(self) -> dict:
        return _offsets(self.state_fields)

    @property
    def model_offsets(self) -> dict:
        return _offsets(self.model_action_fields)

    @property
    def state_dim(self) -> int:
        return sum(f[1] for f in self.state_fields)

    @property
    def model_action_dim(self) -> int:
        return sum(f[1] for f in self.model_action_fields)

    @property
    def action_fields(self) -> tuple:
        if not self.has_base:
            return self.model_action_fields
        pose = next(f for f in self.state_fields if f[0] == self.base_pose)
        return self.model_action_fields + (pose,)

    @property
    def motion_dims(self) -> list:
        still = {"eef_wrench", "padding", "gripper_aperture", *VELOCITY_KINDS}
        return [
            i
            for name, _, kind in self.state_fields
            if kind not in still
            for i in range(*self.state_offsets[name].indices(self.state_dim))
        ]

    def state_schema(self) -> tuple:
        return tuple(name for name, _, _ in self.state_fields)

    def action_schema(self) -> tuple:
        out, start = [], 0
        for name, dim, _ in self.action_fields:
            out.append({"name": name, "start": start, "end": start + dim, "action_use_kind": "passthrough"})
            start += dim
        return tuple(out)

    @property
    def action_dim(self) -> int:
        return sum(f[1] for f in self.action_fields)

    def as_state(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        state = np.asarray(values, dtype=np.float32).reshape(-1)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError(f"state must be finite {self.state_dim}-D, got {state.shape}")
        return state

    def gripper_to_model(self, robot: np.ndarray) -> np.ndarray:
        scale = (np.asarray(robot, dtype=np.float64) - self.gripper_open) / (self.gripper_closed - self.gripper_open)
        return scale.astype(np.float32)

    def gripper_to_robot(self, model: np.ndarray) -> np.ndarray:
        unit = np.asarray(model, dtype=np.float64)
        return (self.gripper_open + unit * (self.gripper_closed - self.gripper_open)).astype(np.float32)

    def model_state(self, state: np.ndarray) -> np.ndarray:
        vector = np.array(self.as_state(state), copy=True)
        idx = list(self.gripper_state)
        vector[idx] = np.clip(self.gripper_to_model(vector[idx]), 0.0, 1.0)
        return vector

    def clip(self, chunk: np.ndarray) -> tuple:
        model, clipped = np.array(chunk, dtype=np.float32, copy=True), 0
        for name, limit in self.limits.items():
            part = model[:, self.model_offsets[name]]
            clipped += int((np.abs(part) > limit).sum())
            np.clip(part, -np.asarray(limit, np.float32), limit, out=part)
        return model, clipped

    def wire_actions(self, chunk: np.ndarray, state: np.ndarray, *, dt: float) -> list:
        model = np.array(chunk, dtype=np.float32, copy=True)
        if model.ndim == 1:
            model = model[None, :]
        if model.ndim != 2 or model.shape[1] != self.model_action_dim or not np.isfinite(model).all():
            raise ValueError(f"policy chunk must be finite [T, {self.model_action_dim}], got {model.shape}")
        model, _ = self.clip(model)
        idx = list(self.gripper_action)
        model[:, idx] = self.gripper_to_robot(model[:, idx])
        state = self.as_state(state)
        if self.has_base:
            poses = integrate_base_se2(
                state[self.state_offsets[self.base_pose]], model[:, self.model_offsets[self.base_velocity]], dt
            )
        else:
            poses = np.zeros((len(model), 0), dtype=np.float32)
        actions = []
        for row, pose in zip(model, poses):
            raw = np.concatenate((row, pose)).astype(np.float32)
            fields_map, start = {}, 0
            for name, dim, _ in self.action_fields:
                fields_map[name] = raw[start : start + dim].tolist()
                start += dim
            actions.append({"raw_action": raw.tolist(), "fields": fields_map})
        return actions

    def model_actions(self, wire_actions: np.ndarray | Sequence[Mapping[str, Any]]) -> np.ndarray:
        if isinstance(wire_actions, np.ndarray):
            raw = np.asarray(wire_actions, dtype=np.float32)
        else:
            raw = np.asarray([a["raw_action"] for a in wire_actions], dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[None, :]
        if raw.ndim != 2 or raw.shape[1] < self.model_action_dim:
            raise ValueError(f"wire actions must have >= {self.model_action_dim} dims, got {raw.shape}")
        model = np.array(raw[:, : self.model_action_dim], dtype=np.float32, copy=True)
        idx = list(self.gripper_action)
        if idx:
            model[:, idx] = np.clip(self.gripper_to_model(model[:, idx]), 0.0, 1.0)
        return model

    def camera_image(self, images: Mapping[str, Any], camera: LayoutCamera) -> np.ndarray:
        for name in camera.aliases:
            if images.get(name) is not None:
                return hwc_uint8(images[name], camera.name)
        raise ValueError(f"history frame is missing camera {camera.name!r}, has {sorted(images)}")


def integrate_base_se2(anchor: np.ndarray, body_velocity: np.ndarray, dt: float) -> np.ndarray:
    pose = np.asarray(anchor, dtype=np.float64).reshape(3).copy()
    velocity = np.asarray(body_velocity, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(pose).all() or not np.isfinite(velocity).all():
        raise ValueError("base pose / velocity must be finite")
    if float(dt) <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    out = np.empty((velocity.shape[0], 3), dtype=np.float32)
    for i, (vx, vy, wz) in enumerate(velocity):
        c, s = float(np.cos(pose[2])), float(np.sin(pose[2]))
        pose[0] += (c * vx - s * vy) * dt
        pose[1] += (s * vx + c * vy) * dt
        pose[2] += wz * dt
        out[i] = pose
    return out


def hwc_uint8(value: Any, name: str) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim == 4:
        image = image[-1]
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"camera {name} must be HWC RGB, got {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        peak = float(np.nanmax(image)) if image.size else 1.0
        image = np.clip(image * 255.0 if peak <= 1.5 else image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image.astype(np.uint8))
