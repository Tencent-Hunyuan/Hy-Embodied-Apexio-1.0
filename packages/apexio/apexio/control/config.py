"""Control configuration: the deployment profile's ``control:`` section -> ``ControlConfig``."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from apexio.control.layout import Layout
from apexio.profile import UPSTREAM_PORT, reject_unknown
from apexio.routing import TASK_MODES

TRANSPORT_KEYS = ("realtime_window_s", "gil_watchdog", "idle_timeout_s", "max_message_bytes")
SKILL_KEYS = {"instruction", "description", "active_part", "done_image", "arrival", "start_pose", "end_pose"}
POSE_KEYS = {"min_duration_s", "timeout_s", "fields"}
POSE_FIELD_KEYS = {
    "target",
    "tolerance",
    "max_velocity",
    "max_acceleration",
    "rotation_tolerance",
    "max_angular_velocity",
    "max_angular_acceleration",
}


def _arrival_target(spec: Mapping[str, Any], base: str | None):
    arrival = spec["arrival"]
    if "target" in arrival:
        return arrival["target"]
    return ((spec.get("end_pose") or {}).get("fields") or {}).get(base, {}).get("target")


@dataclass(frozen=True)
class PolicyConfig:
    url: str = ""
    checkpoint: str = ""
    actions_per_chunk: int = 15
    control_fps: float = 15.0
    future_steps: int = 15
    vision_predictor: str = "prediction"  # prediction | intent_decoder
    prediction: bool = True
    request_timeout_s: float = 3.0


@dataclass(frozen=True)
class ControlConfig:
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    layout: Layout | None = None
    host: str = "127.0.0.1"
    port: int = 9000
    health_port: int | None = None
    image_format: str = "raw"
    stream_port: int = UPSTREAM_PORT
    log_dir: str = ""
    transport: dict[str, Any] = field(default_factory=dict)  # the TRANSPORT_KEYS given, for ControlServer
    authority: str = ""
    task_mode: str = "passthrough"
    skills: dict[str, Any] = field(default_factory=dict)
    hold_without_goal: bool = False

    @property
    def skill_instructions(self) -> dict[str, str]:
        return {k: v["instruction"] for k, v in self.skills.items()}

    @property
    def done_images(self) -> dict[str, str]:
        return {k: v["done_image"] for k, v in self.skills.items() if v.get("done_image")}

    @property
    def skill_descriptions(self) -> dict[str, str]:
        return {k: v["description"] for k, v in self.skills.items() if v.get("description")}

    @property
    def active_parts(self) -> dict[str, tuple]:
        """goal instruction -> the wire action fields its skill releases."""
        parts = self.layout.parts if self.layout else {}
        return {v["instruction"]: parts[v["active_part"]] for v in self.skills.values() if v.get("active_part")}

    @property
    def skill_arrivals(self) -> dict[str, dict]:
        base = self.layout.base_pose if self.layout else None
        return {
            k: {**v["arrival"], "target": _arrival_target(v, base)} for k, v in self.skills.items() if v.get("arrival")
        }

    def _actuated(self, pose: Mapping | None) -> Mapping | None:
        if not pose or self.layout is None:
            return pose
        pose_fields = pose.get("fields") or {}
        return {**pose, "fields": {k: f for k, f in pose_fields.items() if k not in self.layout.unactuated}}

    @property
    def start_poses(self) -> dict:
        poses = {k: self._actuated(v.get("start_pose")) for k, v in self.skills.items()}
        return poses if any(poses.values()) else {}

    @property
    def end_poses(self) -> dict:
        return {k: self._actuated(v["end_pose"]) for k, v in self.skills.items() if v.get("end_pose")}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, base_dir: Path | None = None) -> ControlConfig:
        d = dict(d or {})
        scalar = {f.name for f in fields(cls)} - {"policy", "layout", "transport", "skills"}
        reject_unknown("control", d, {*scalar, *TRANSPORT_KEYS, "policy", "layout", "skills"})
        pol = dict(d.get("policy") or {})
        reject_unknown("control.policy", pol, PolicyConfig.__dataclass_fields__)
        layout = Layout.from_dict(d["layout"]) if d.get("layout") else None
        skills = {k: dict(v) if isinstance(v, Mapping) else v for k, v in (d.get("skills") or {}).items()}
        _check_skills(skills, layout, base_dir)
        raw_cfg = cls(
            policy=PolicyConfig(**pol),
            layout=layout,
            transport={k: d[k] for k in TRANSPORT_KEYS if k in d},
            skills=skills,
            **{k: d[k] for k in scalar if k in d},
        )
        task_mode = str(raw_cfg.task_mode)
        if task_mode not in TASK_MODES:
            raise ValueError(f"control.task_mode must be one of {TASK_MODES}, got {task_mode!r}")
        return cls(
            policy=raw_cfg.policy,
            layout=raw_cfg.layout,
            host=str(raw_cfg.host),
            port=int(raw_cfg.port),
            health_port=None if raw_cfg.health_port is None else int(raw_cfg.health_port),
            image_format=str(raw_cfg.image_format).lower(),
            stream_port=int(raw_cfg.stream_port),
            log_dir=str(raw_cfg.log_dir),
            transport=raw_cfg.transport,
            authority=str(raw_cfg.authority),
            task_mode=task_mode,
            skills=raw_cfg.skills,
            hold_without_goal=bool(raw_cfg.hold_without_goal),
        )

    @classmethod
    def from_profile(cls, path: str | None = None, overrides: Iterable[str] = ()) -> ControlConfig:
        from apexio.profile import load_profile_section

        section, base_dir = load_profile_section(path, "control", overrides)
        return cls.from_dict(section, base_dir=base_dir)


def _check_skills(skills: dict, layout: Layout | None, base_dir: Path | None) -> None:
    parts = layout.parts if layout else {}
    instructions: dict = {}
    for name, spec in skills.items():
        if (
            not isinstance(spec, dict)
            or not isinstance(spec.get("instruction"), str)
            or not spec["instruction"].strip()
        ):
            raise ValueError(f"control.skills.{name} needs a non-empty instruction")
        if spec["instruction"] in instructions:
            raise ValueError(
                f"control.skills.{name} has the same instruction as control.skills.{instructions[spec['instruction']]}"
            )
        instructions[spec["instruction"]] = name
        reject_unknown(f"control.skills.{name}", spec, SKILL_KEYS)
        if spec.get("description") is not None and not (
            isinstance(spec["description"], str) and spec["description"].strip()
        ):
            raise ValueError(f"control.skills.{name}.description must be a non-empty string")
        if spec.get("active_part") is not None and spec["active_part"] not in parts:
            raise ValueError(
                f"control.skills.{name}.active_part must be one of layout.parts {sorted(parts)}, "
                f"got {spec['active_part']!r}"
            )
        _check_done_image(name, spec, base_dir)
        _check_poses(name, spec)
        _check_arrival(name, spec, layout)


def _check_done_image(name: str, spec: dict, base_dir: Path | None) -> None:
    image = spec.get("done_image")
    if isinstance(image, str) and base_dir is not None:
        image = spec["done_image"] = str(Path(base_dir) / image)
    if image is not None and not (isinstance(image, str) and Path(image).is_file()):
        raise ValueError(f"control.skills.{name}.done_image is not a file: {image!r}")


def _check_poses(name: str, spec: dict) -> None:
    for key in ("start_pose", "end_pose"):
        pose = spec.get(key)
        if isinstance(pose, Mapping):
            reject_unknown(f"control.skills.{name}.{key}", pose, POSE_KEYS)
            for field_name, field_spec in (pose.get("fields") or {}).items():
                if isinstance(field_spec, Mapping):
                    reject_unknown(f"control.skills.{name}.{key}.fields.{field_name}", field_spec, POSE_FIELD_KEYS)


def _check_arrival(name: str, spec: dict, layout: Layout | None) -> None:
    arrival = spec.get("arrival")
    if isinstance(arrival, Mapping):
        reject_unknown(f"control.skills.{name}.arrival", arrival, ("target", "tolerance", "rotation_tolerance"))
    if arrival is not None and layout is not None and not layout.has_base:
        raise ValueError(f"control.skills.{name}.arrival needs a mobile base (control.layout.base)")
    if arrival is None:
        return
    try:
        target = _arrival_target(spec, layout.base_pose if layout else None)
        ok = (
            len(target) == 3
            and all(math.isfinite(float(x)) for x in target)
            and float(arrival["tolerance"]) > 0
            and float(arrival["rotation_tolerance"]) > 0
        )
    except (TypeError, KeyError, ValueError, AttributeError):
        ok = False
    if not ok:
        raise ValueError(
            f"control.skills.{name}.arrival needs target [x, y, yaw] (or an end_pose "
            "base target) and positive tolerance / rotation_tolerance"
        )
