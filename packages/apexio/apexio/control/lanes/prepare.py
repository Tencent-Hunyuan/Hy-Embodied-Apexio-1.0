"""Skill start/end poses and step-indexed multi-chunk restoration trajectory (geometry in ``apexio.motion``)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from apexio import motion
from apexio.motion import require_positive, wrap_angle

STOPPED = 0.5


def find_base_velocity_field(codec):
    """The body-velocity field (kind ``base_velocity_se2``) driving a planar ``base_pose_se2`` pose; None if absent."""
    return next((f for f in codec.state_fields.values() if f.kind == "base_velocity_se2"), None)


class ControlPosePreset(motion.PosePreset):
    """A skill pose over control's codec: only fields with an absolute action (a base: its body velocity) restore."""

    def __init__(self, config, codec):
        velocity = find_base_velocity_field(codec)
        for name in config["fields"]:
            f = codec.state_fields[name]
            if f.zero or f.kind in ("padding", "eef_wrench"):
                raise ValueError("not a restorable position field: " + name)
            if f.kind == "base_pose_se2":
                if velocity is None or velocity.action.stop - velocity.action.start != 3:
                    raise ValueError("base restoration needs SE2 state and base_velocity_se2 actions")
            elif f.action.stop == f.action.start:
                raise ValueError("position field has no absolute action: " + name)
        super().__init__(config, codec.state_fields)


def _trajectory(profile, state, step, codec, fps):
    """At least two chunks long, so a trajectory never ends inside the chunk that started it."""
    return motion.Trajectory(profile, state, step, fps, min_steps=2 * codec.horizon)


@dataclass
class PreparationJob:
    """One preparation in progress; its life cycle is managed by ``CommandApplier``."""

    profile: ControlPosePreset
    deadline: float  # time.monotonic()
    settle_step: int
    previous: np.ndarray
    last_step: int
    trajectory: Any = None
    arrived_frames: int = 0
    velocities: dict = field(default_factory=dict)
    brake_step: Any = None
    cmd: object = None
    epoch: int = 0
    session: object = None
    mux: object = None
    resume: str = "hold"


class PrepareLane:
    name = "prepare"

    def __init__(self, stream, codec, fps, start_poses, end_poses=None):
        self.stream, self.codec = stream, codec
        self.fps = require_positive(fps, "control fps")
        self.skills = set(start_poses)
        self.start_poses = {name: ControlPosePreset(spec, codec) for name, spec in start_poses.items() if spec}
        self.end_poses = {name: ControlPosePreset(spec, codec) for name, spec in (end_poses or {}).items() if spec}
        self.job: PreparationJob | None = None

    def state(self, item):
        state = np.asarray(item.value.state, dtype=float).reshape(-1)
        if state.size != self.codec.state_dim or not np.isfinite(state).all():
            raise ValueError("preparation needs a finite, schema-matched measured state")
        return state

    def stopped(self, state, base):
        if base is None:
            return True
        velocity = state[find_base_velocity_field(self.codec).state]
        return (
            np.linalg.norm(velocity[:2]) <= base.max_velocity * STOPPED
            and abs(velocity[2]) <= base.max_angular_velocity * STOPPED
        )

    def lead_steps(self) -> int:
        return math.ceil(self.codec.horizon * 0.5)

    def begin(self, skill, item, end=False):
        profile, state = (self.end_poses if end else self.start_poses)[skill], self.state(item)
        if time.time_ns() - item.timestamp_ns > 5e9:
            raise ValueError("preparation observation is stale")
        base = next((f for f in profile.fields if f.is_planar), None)
        if profile.within(state) and self.stopped(state, base):
            return False
        lead = self.lead_steps()
        trajectory = _trajectory(profile, state, item.step + lead, self.codec, self.fps)
        if trajectory.steps / self.fps + lead / self.fps >= profile.timeout:
            raise ValueError("restoration needs more time than timeout; increase timeout or reduce displacement")
        ready = self.stopped(state, base)
        self.job = PreparationJob(
            profile,
            time.monotonic() + profile.timeout,
            item.step,
            state,
            item.step,
            trajectory=trajectory if ready else None,
        )
        return True

    def observe(self, item):
        job = self.job
        if job is None or item.step <= job.last_step:
            return
        state = self.state(item)
        job.last_step = item.step
        profile = job.profile
        if job.trajectory is None:
            base = next((f for f in profile.fields if f.is_planar), None)
            slow = self.stopped(state, base)
            if item.step >= job.settle_step and slow and profile.within(state, job.previous):
                lead = self.lead_steps()
                trajectory = _trajectory(profile, state, item.step + lead, self.codec, self.fps)
                if time.monotonic() + (trajectory.steps + lead) / self.fps >= job.deadline:
                    raise ValueError("not enough time left for bounded restoration")
                job.trajectory = trajectory
                if job.brake_step is None or job.brake_step > trajectory.start_step:
                    job.brake_step = trajectory.start_step
        elif item.step >= job.trajectory.end_step:
            base = next((f for f in profile.fields if f.is_planar), None)
            job.arrived_frames = job.arrived_frames + 1 if profile.within(state) and self.stopped(state, base) else 0
        job.previous = state

    def sample(self, step):
        item = self.stream.latest("obs.state")
        if self.job is None or item is None or item.step != step:
            return None
        self.observe(item)
        trajectory = self.job.trajectory
        if trajectory is None:
            chunk = self.codec.hold_chunk(self.state(item), step)
            chunk["metadata"]["source"] = "prepare"
        else:
            chunk = self.codec.chunk_from_states(
                [trajectory.at(step + i) for i in range(self.codec.horizon)], step, source="prepare"
            )
        base = next((f for f in self.job.profile.fields if f.is_planar), None)
        if base is not None:
            self._base_velocities(item, chunk, base)
        return {"chunk": chunk, "diagnostics": {}, "server_timing": {}, "partial": False}

    def _base_velocities(self, item, chunk, base):
        job = self.job
        assert job is not None
        state = self.state(item)
        velocity_field = find_base_velocity_field(self.codec)
        cache = job.velocities
        trajectory = job.trajectory
        if job.brake_step is None:
            job.brake_step = trajectory.start_step if trajectory is not None else item.step + self.codec.horizon
        estimated = state[base.field.state].copy()
        previous = cache.get(item.step - 1, state[velocity_field.state].copy())
        for step in range(item.step, item.step + self.codec.horizon):
            yaw = estimated[2]
            c, s = math.cos(yaw), math.sin(yaw)
            rotate = np.array([[c, -s], [s, c]])
            if step not in cache:
                desired = previous.copy() if step < job.brake_step else np.zeros(3)
                if trajectory is not None:
                    ref, nxt = trajectory.at(step)[base.field.state], trajectory.at(step + 1)[base.field.state]
                    world = (nxt[:2] - ref[:2]) * self.fps + (ref[:2] - estimated[:2])
                    desired[:2] = rotate.T @ world
                    desired[2] = wrap_angle(nxt[2] - ref[2]) * self.fps + wrap_angle(ref[2] - estimated[2])
                speed = np.linalg.norm(desired[:2])
                if step >= job.brake_step:
                    if speed > base.max_velocity:
                        desired[:2] *= base.max_velocity / speed
                    desired[2] = np.clip(desired[2], -base.max_angular_velocity, base.max_angular_velocity)
                change = desired - previous
                accel = np.linalg.norm(change[:2])
                limit = base.max_acceleration / self.fps
                if accel > limit:
                    change[:2] *= limit / accel
                change[2] = np.clip(
                    change[2], -base.max_angular_acceleration / self.fps, base.max_angular_acceleration / self.fps
                )
                cache[step] = previous + change
            velocity = cache[step]
            action = dict(chunk["actions"][step - item.step])
            chunk["actions"][step - item.step] = action
            raw = np.asarray(action["raw_action"])
            raw[velocity_field.action] = velocity
            action.update(self.codec.action_dict(raw))
            estimated[:2] += rotate @ velocity[:2] / self.fps
            estimated[2] = wrap_angle(estimated[2] + velocity[2] / self.fps)
            previous = velocity
        for old in [s for s in cache if s < item.step - self.codec.horizon]:
            del cache[old]
