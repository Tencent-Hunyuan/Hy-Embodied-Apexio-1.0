"""Shared robot field schema vocabulary (zero third-party dependencies).

Canonical semantic field kinds shared by ``apexio.control.layout`` and ``apexio_peraction.data.embodiment``:
``eef_pose``, ``eef_wrench``, ``gripper_aperture``, ``base_pose_se2``, ``base_velocity_se2``, ``joint_position``,
``joint_velocity``, ``padding``, ``other``.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "FIELD_KINDS",
    "FieldSpec",
    "VELOCITY_KINDS",
    "parse_field_specs",
]

FIELD_KINDS: frozenset[str] = frozenset(
    {
        "eef_pose",
        "eef_wrench",
        "gripper_aperture",
        "base_pose_se2",
        "base_velocity_se2",
        "joint_position",
        "joint_velocity",
        "padding",
        "other",
    }
)
VELOCITY_KINDS: frozenset[str] = frozenset({"base_velocity_se2", "joint_velocity"})


@dataclass(frozen=True)
class FieldSpec:
    """One named slice inside a flat robot state or action vector."""

    name: str
    dim: int
    kind: str

    def as_tuple(self) -> tuple[str, int, str]:
        return (self.name, self.dim, self.kind)


def parse_field_specs(where: str, raw: object) -> tuple[FieldSpec, ...]:
    """Parse ``[[name, dim, kind], ...]`` entries and validate uniqueness and canonical ``kind``."""
    specs: list[FieldSpec] = []
    items = raw if isinstance(raw, (list, tuple)) else ()
    for i, entry in enumerate(items):
        if not (
            isinstance(entry, (list, tuple))
            and len(entry) == 3
            and isinstance(entry[0], str)
            and type(entry[1]) is int
            and entry[1] > 0
            and isinstance(entry[2], str)
        ):
            raise ValueError(f"{where}[{i}] must be [name, dim > 0, kind], got {entry!r}")
        if entry[2] not in FIELD_KINDS:
            raise ValueError(f"{where}[{i}] kind must be one of {sorted(FIELD_KINDS)}, got {entry[2]!r}")
        specs.append(FieldSpec(entry[0], entry[1], entry[2]))
    if len({s.name for s in specs}) != len(specs):
        raise ValueError(f"{where}: duplicate field names")
    return tuple(specs)
