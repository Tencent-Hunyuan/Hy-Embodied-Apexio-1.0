"""Moving a robot to a target pose (numpy only): rot6d rotations, a minimum-jerk path, the arrival check.

Robot-agnostic and public: control's prepare lane (``control.lanes.prepare``) uses it for a skill's start / end pose,
and a robot client that talks to the policy server directly (``examples/clients/ros``) uses it for its own start
pose.

A pose is given per field, in the format of a skill's ``start_pose`` (``docs/reference/profile.md``): ``min_duration_s``,
``timeout_s`` and ``fields.<name>`` with ``target``, ``tolerance``, ``max_velocity``, ``max_acceleration`` (+
``rotation_tolerance``, ``max_angular_velocity``, ``max_angular_acceleration`` for a rotation). A field's ``kind``
says how it moves: ``eef_pose`` (xyz, or xyz + rot6d: the rotation is interpolated and checked), ``base_pose_se2``
(planar x, y, yaw: the yaw is wrapped), anything else a plain vector.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "PoseField",
    "PosePreset",
    "StateFieldSlice",
    "Trajectory",
    "require_positive",
    "rot6d_to_matrix",
    "rotation_path",
    "wrap_angle",
]


@dataclass(frozen=True)
class StateFieldSlice:
    """Where a field sits in the state vector."""

    name: str
    state: slice
    kind: str = ""


def rot6d_to_matrix(rot6d: Any) -> np.ndarray:
    """Convert 6D column-major rotation representation (first two columns of R) to a 3x3 rotation matrix."""
    a, b = np.asarray(rot6d, dtype=float).reshape(2, 3)
    if np.linalg.norm(a) < 1e-8:
        raise ValueError("invalid rotation column")
    a = a / np.linalg.norm(a)
    b = b - np.dot(a, b) * a
    if np.linalg.norm(b) < 1e-8:
        raise ValueError("collinear rotation columns")
    b = b / np.linalg.norm(b)
    return np.column_stack((a, b, np.cross(a, b)))


def rotation_path(start: Any, target: Any):
    r0, r1 = rot6d_to_matrix(start), rot6d_to_matrix(target)
    relative = r0.T @ r1
    angle = math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    if angle < 1e-7:
        axis = np.array([1.0, 0.0, 0.0])
    elif math.pi - angle < 1e-5:
        values, vectors = np.linalg.eigh((relative + relative.T) / 2)
        axis = vectors[:, np.argmax(values)]
        skew_axis = np.array(
            [relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1]]
        )
        if np.dot(axis, skew_axis) < 0:
            axis = -axis
    else:
        axis = np.array(
            [relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1]]
        )
        axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])

    def sample(u: float) -> np.ndarray:
        theta = angle * u
        r = r0 @ (np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * (skew @ skew))
        return np.concatenate((r[:, 0], r[:, 1]))

    return angle, sample


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def require_positive(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(name + " must be finite and positive")
    return result


@dataclass
class PoseField:
    field: Any  # a StateFieldSlice, or anything with name / state / kind
    target: np.ndarray
    tolerance: float
    max_velocity: float
    max_acceleration: float
    rotation_tolerance: float = 0
    max_angular_velocity: float = 0
    max_angular_acceleration: float = 0

    @property
    def has_rotation(self) -> bool:
        return self.rotation_tolerance > 0 and self.target.size == 9

    @property
    def is_planar(self) -> bool:
        return self.field.kind == "base_pose_se2"

    def within(self, state: np.ndarray, reference: np.ndarray | None = None) -> bool:
        target = self.target if reference is None else reference[self.field.state]
        current = state[self.field.state]
        linear = slice(0, 2) if self.is_planar else (slice(0, 3) if self.has_rotation else slice(None))
        if np.max(np.abs(current[linear] - target[linear])) > self.tolerance:
            return False
        if self.is_planar:
            return abs(wrap_angle(float(current[2] - target[2]))) <= self.rotation_tolerance
        return not self.has_rotation or rotation_path(current[3:], target[3:])[0] <= self.rotation_tolerance


class PosePreset:
    """A validated pose over ``slots`` (field name -> ``StateFieldSlice``)."""

    def __init__(self, config: Mapping[str, Any], slots: Mapping[str, Any]) -> None:
        self.min_duration = require_positive(config.get("min_duration_s", 2), "min_duration_s")
        self.timeout = require_positive(config.get("timeout_s", 30), "timeout_s")
        if self.timeout > 300:
            raise ValueError("preparation timeout must be <= 300 seconds")
        self.fields: list[PoseField] = []
        for name, spec in config["fields"].items():
            f = slots[name]
            target = np.asarray(spec["target"], dtype=float)
            if target.shape != (f.state.stop - f.state.start,) or not np.isfinite(target).all():
                raise ValueError("invalid target dimensions or values: " + name)
            pose = f.kind == "eef_pose" and target.size == 9
            planar = f.kind == "base_pose_se2"
            if planar and target.size != 3:
                raise ValueError("base restoration needs SE2 state and base_velocity_se2 actions")
            if f.kind == "eef_pose" and target.size not in (3, 9):
                raise ValueError("pose must be xyz or xyz + column-major rotation6d")
            angular: dict[str, float] = {}
            if pose or planar:
                if pose:
                    rot6d_to_matrix(target[3:])
                angular = {
                    "rotation_tolerance": require_positive(spec["rotation_tolerance"], "rotation_tolerance"),
                    "max_angular_velocity": require_positive(spec["max_angular_velocity"], "max_angular_velocity"),
                    "max_angular_acceleration": require_positive(
                        spec["max_angular_acceleration"], "max_angular_acceleration"
                    ),
                }
            self.fields.append(
                PoseField(
                    f,
                    target,
                    require_positive(spec["tolerance"], "tolerance"),
                    require_positive(spec["max_velocity"], "max_velocity"),
                    require_positive(spec["max_acceleration"], "max_acceleration"),
                    **angular,
                )
            )
        if not self.fields:
            raise ValueError("start pose needs at least one position field")

    def within(self, state: np.ndarray, reference: np.ndarray | None = None) -> bool:
        return all(f.within(state, reference) for f in self.fields)


class Trajectory:
    """From ``state`` at ``step`` to the preset's targets, at ``fps``, taking at least ``min_steps`` steps."""

    def __init__(self, profile: PosePreset, state: np.ndarray, step: int, fps: float, min_steps: int = 0) -> None:
        self.start = state.copy()
        self.start_step, self.fps = step, fps
        duration = max(profile.min_duration, min_steps / fps)
        self.paths = []
        # quintic polynomial minimum-jerk trajectory: peak velocity = 1.875·d/T, peak acceleration = (10/√3)·d/T²
        for f in profile.fields:
            a, b = state[f.field.state], f.target
            linear = slice(0, 2) if f.is_planar else (slice(0, 3) if f.has_rotation else slice(None))
            distance = float(np.linalg.norm(b[linear] - a[linear]))
            duration = max(
                duration,
                1.875 * distance / f.max_velocity,
                math.sqrt((10 / math.sqrt(3)) * distance / f.max_acceleration),
            )
            angle, orient = rotation_path(a[3:], b[3:]) if f.has_rotation else (0.0, None)
            if f.is_planar:
                angle = abs(wrap_angle(float(b[2] - a[2])))
            if f.has_rotation or f.is_planar:
                duration = max(
                    duration,
                    1.875 * angle / f.max_angular_velocity,
                    math.sqrt((10 / math.sqrt(3)) * angle / f.max_angular_acceleration),
                )
            self.paths.append((f, a.copy(), b, orient))
        self.steps = math.ceil(duration * fps)
        self.end_step = step + self.steps

    def at(self, step: int) -> np.ndarray:
        t = float(np.clip((step - self.start_step) / self.steps, 0, 1))
        u = t * t * t * (10 + t * (-15 + 6 * t))
        state = self.start.copy()
        for f, start, target, orient in self.paths:
            result = start + (target - start) * u
            if f.is_planar:
                result[2] = wrap_angle(float(start[2]) + wrap_angle(float(target[2] - start[2])) * u)
            if orient is not None:
                result[3:] = orient(u)
            state[f.field.state] = result
        return state
