"""ROS example client configuration loading, validation, and server ``/info`` checks."""

from __future__ import annotations

import difflib
import logging

import messages
import numpy as np
import yaml

log = logging.getLogger("apexio.ros")

CAMERA_KINDS = ("image", "compressed")
GRASP_KEYS = {
    "closed",
    "opened",
    "close_above",
    "open_below",
    "open_floor",
    "confirm",
    "hand",
    "still_mm_s",
    "lockout_s",
    "open_on_plan",
}
STATE_KINDS = (
    "joint_state",
    "pose",
    "odom_se2",
    "odom_twist",
    "pose_se2",
    "twist_stamped",
    "wrench",
    "float_array",
    "float",
    "constant",
)


class ClientHaltError(RuntimeError):
    """Stop publishing for good: a limit was exceeded, the server failed or the config does not fit the server."""


# -------------------------------------------------------------------------------------------------------------- config


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("dry_run", True)
    cfg.setdefault("inference_mode", "serial")
    cfg.setdefault("instruction", "")
    cfg.setdefault("replan_steps", None)
    cfg.setdefault("request_timeout_s", 5.0)
    cfg.setdefault("max_chunk_age_s", None)
    cfg.setdefault("publish_hz", None)
    cfg.setdefault("limits", {})
    cfg.setdefault("units", {})
    cfg.setdefault("snap", {})
    cfg.setdefault("grasp", {})
    cfg.setdefault("tracking_delay_s", {})
    cfg.setdefault("action_lead_s", {})
    cfg.setdefault("tasks", [])
    cfg.setdefault("start_pose", None)
    cfg.setdefault("unactuated", [])
    cfg.setdefault("record", "")
    cfg.setdefault("record_frames", "")
    cfg["sync"] = {"tolerance_s": 0.04, "stale_s": 0.5, **(cfg.get("sync") or {})}
    for key in ("backend", "server", "rate_hz", "cameras", "state", "action"):
        if not cfg.get(key):
            raise ValueError(f"{path}: `{key}` is required")
    _check_modes(cfg)
    _check_fields(cfg)
    _check_poses(cfg)
    _check_limits(cfg)
    _check_grasp(cfg)
    _check_leads(cfg)
    _check_topics(cfg)
    cfg.setdefault("policy_info", cfg["server"] if cfg["backend"] == "policy" else "")
    return cfg


def _check_modes(cfg: dict) -> None:
    """backend, inference_mode, publish_hz, and what each backend needs (units, an instruction)."""
    if cfg["backend"] not in ("control", "policy"):
        raise ValueError(f"backend must be control or policy, got {cfg['backend']!r}")
    if cfg["inference_mode"] not in ("serial", "parallel"):
        raise ValueError(f"inference_mode must be serial or parallel, got {cfg['inference_mode']!r}")
    if cfg["publish_hz"] and float(cfg["publish_hz"]) < float(cfg["rate_hz"]):
        raise ValueError(
            f"publish_hz {cfg['publish_hz']} is below rate_hz {cfg['rate_hz']}: leave it unset for one command per step"
        )
    if cfg["backend"] == "control" and cfg["units"]:
        raise ValueError(
            "units: is for backend policy only; with control, control.layout.gripper converts the "
            "grippers, and converting them here too would flip or rescale them twice"
        )
    if cfg["backend"] == "policy" and not cfg["instruction"] and not cfg["tasks"]:
        raise ValueError(
            "backend policy needs `instruction` (the training text, byte for byte), or `tasks` to pick "
            "one from with --interact"
        )
    if not str(cfg["instruction"]).isascii():
        log.warning(
            "instruction %r has non-ASCII characters: compare it byte for byte with the training text",
            cfg["instruction"],
        )


def _check_fields(cfg: dict) -> None:
    """The types of cameras / state / action."""
    for name, spec in cfg["cameras"].items():
        spec.setdefault("type", "image")
        if spec["type"] not in CAMERA_KINDS:
            raise ValueError(f"cameras.{name}.type must be one of {CAMERA_KINDS}")
    for name, spec in cfg["state"].items():
        if spec.get("type") not in STATE_KINDS:
            raise ValueError(f"state.{name}.type must be one of {STATE_KINDS}")
        if spec["type"] == "constant" and not (isinstance(spec.get("value"), list) and spec["value"]):
            raise ValueError(f"state.{name}: a constant field needs `value`, a non-empty list")
    for name, spec in cfg["action"].items():
        if spec.get("type") not in messages.WRITE_TYPES:
            raise ValueError(f"action.{name}.type must be one of {sorted(messages.WRITE_TYPES)}")
        if spec.get("names_topic") and spec["type"] != "joint_state":
            raise ValueError(f"action.{name}.names_topic is for joint_state commands")


def _check_poses(cfg: dict) -> None:
    """start_pose's fields, and the joint order of every joint_state field."""
    if cfg["start_pose"] is not None:
        fields = (cfg["start_pose"] or {}).get("fields") or {}
        bad = [
            n
            for n in fields
            if n not in cfg["state"] or n not in cfg["action"] or cfg["action"][n]["type"] in messages.TWISTS
        ]
        if not fields or bad:
            raise ValueError(f"start_pose.fields must name fields that are both state and action, not twists: {bad}")
    for group in ("state", "action"):
        for name, spec in cfg[group].items():
            if spec["type"] == "joint_state" and not spec.get("names"):
                raise ValueError(f"{group}.{name}: a joint_state field needs `names` (the joint order of the data)")


def _check_limits(cfg: dict) -> None:
    """limits / snap name action fields, snap's specs, the tasks."""
    for key in ("limits", "snap"):
        unknown = set(cfg[key]) - set(cfg["action"])
        if unknown:
            raise ValueError(f"{key} name fields that are not in action: {sorted(unknown)}")
    for name, spec in cfg["snap"].items():
        if set(spec) != {"threshold", "to", "release"} or spec["to"] == spec["threshold"]:
            raise ValueError(f"snap.{name} needs threshold, to (a different value) and release")
    if not all(isinstance(t, str) and t for t in cfg["tasks"]):
        raise ValueError("tasks must be a list of non-empty instructions")


def _check_grasp(cfg: dict) -> None:
    """grasp.<field>: an action field without a snap; its keys, its closedness thresholds, a pose field as the hand."""
    for name, spec in cfg["grasp"].items():
        where = f"grasp.{name}"
        if name not in cfg["action"] or name in cfg["snap"]:
            raise ValueError(f"{where}: an action field, and not also in snap")
        if (
            not isinstance(spec, dict)
            or set(spec) - GRASP_KEYS
            or {"closed", "opened", "close_above", "open_below"} - set(spec)
        ):
            raise ValueError(f"{where} needs closed, opened, close_above, open_below (optional: "
                             f"{sorted(GRASP_KEYS - {'closed', 'opened', 'close_above', 'open_below'})}), got {spec}")  # fmt: skip
        if spec["closed"] == spec["opened"]:
            raise ValueError(f"{where}: closed and opened must differ")
        if not (0 < spec["close_above"] < 1 and 0 < spec["open_below"] < 1):
            raise ValueError(f"{where}: close_above and open_below are shares of opened -> closed, in (0, 1)")
        if not 0 <= spec.get("open_floor", 0.0) < spec["close_above"] or int(spec.get("confirm", 3)) < 1:
            raise ValueError(f"{where}: open_floor in [0, close_above), confirm >= 1")
        if ("hand" in spec) != ("still_mm_s" in spec):
            raise ValueError(f"{where}: hand and still_mm_s go together")
        if "hand" in spec and (cfg["state"].get(spec["hand"]) or {}).get("type") != "pose":
            raise ValueError(f"{where}.hand must be a pose state field, got {spec['hand']!r}")
        if spec.get("open_on_plan", 0) and "hand" not in spec:
            raise ValueError(f"{where}.open_on_plan needs hand and still_mm_s: it opens only while the hand is still")


def _check_leads(cfg: dict) -> None:
    """tracking_delay_s / action_lead_s: seconds per action field."""
    for key in ("tracking_delay_s", "action_lead_s"):
        if not isinstance(cfg[key], dict):
            raise ValueError(f"{key} maps action fields to seconds, got {cfg[key]!r}")
        unknown = set(cfg[key]) - set(cfg["action"])
        if unknown:
            raise ValueError(f"{key} names fields that are not in action: {sorted(unknown)}")
        bad = {
            n: v
            for n, v in cfg[key].items()
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < 2
        }
        if bad:
            raise ValueError(f"{key} must be seconds in [0, 2): {bad}")


def _check_topics(cfg: dict) -> None:
    """The sync trigger is a camera; one topic carries one message type."""
    trigger = cfg["sync"].setdefault("trigger", next(iter(cfg["cameras"])))
    if trigger not in cfg["cameras"]:
        raise ValueError(f"sync.trigger {trigger!r} is not a camera")
    by_topic: dict = {}
    for spec in [*cfg["cameras"].values(), *cfg["state"].values()]:
        if spec["type"] != "constant":
            by_topic.setdefault(spec["topic"], set()).add(messages.READ_TYPES[spec["type"]])
    mixed = {t: sorted(v) for t, v in by_topic.items() if len(v) > 1}
    if mixed:
        raise ValueError(f"one topic, one message type: {mixed}")


def sources(cfg: dict) -> dict:
    """topic -> [(sync key, kind, spec)]: one subscription per topic (an Odometry feeds both base fields)."""
    out: dict = {}
    for group in ("cameras", "state"):
        for name, spec in cfg[group].items():
            if spec["type"] != "constant":
                out.setdefault(spec["topic"], []).append((name, spec["type"], spec))
    return out


def check_against_server(cfg: dict, backend) -> None:
    """The config must name exactly the server's fields and cameras: a mismatch is a wrong robot or checkpoint."""
    problems = []
    if set(cfg["state"]) != set(backend.state_fields):
        problems.append(f"state: server has {list(backend.state_fields)}, config has {list(cfg['state'])}")
    if set(cfg["cameras"]) != set(backend.cameras):
        problems.append(f"cameras: server has {list(backend.cameras)}, config has {list(cfg['cameras'])}")
    extra = set(cfg["action"]) - set(backend.action_dims)
    if extra:
        problems.append(
            f"action fields not in the server's action: {sorted(extra)} (server has {list(backend.action_dims)})"
        )
    left = set(backend.action_dims) - set(cfg["action"]) - set(cfg["unactuated"])
    if left:
        problems.append(
            f"server action fields with no publisher: {sorted(left)}; publish them or list them in `unactuated`"
        )
    for name, spec in cfg["action"].items():
        want = len(spec["names"]) if spec["type"] == "joint_state" else messages.WRITE_DIMS[spec["type"]]
        have = backend.action_dims.get(name)
        if want is not None and have is not None and want != have:
            problems.append(f"action.{name}: a {spec['type']} carries {want} values, the server's field has {have}")
    if problems:
        raise ClientHaltError("config does not fit the server:\n  " + "\n  ".join(problems))
    if backend.rate_hz and abs(backend.rate_hz - cfg["rate_hz"]) > 1e-6:
        log.warning(
            "rate_hz %.3f differs from the server's %.3f: the model learned one action per 1/%.3f s",
            cfg["rate_hz"],
            backend.rate_hz,
            backend.rate_hz,
        )


# ------------------------------------------------------------------------------------- the policy server's GET /info


def server_info(cfg: dict) -> dict | None:
    """The policy server's ``GET /info`` (``policy_info``: its host:port; the policy backend's ``server`` by default):
    the checkpoint served and what its training data says (instructions, ranges, per-step motion, video sizes)."""
    if not cfg.get("policy_info"):
        return None
    from apexio.wire.policy import fetch_info

    try:
        info = fetch_info(cfg["policy_info"])
    except Exception as e:  # noqa: BLE001 - the checks below are extra; the run does not depend on them
        log.warning(
            "no GET /info from %s (%s): the checks against the training data are skipped", cfg["policy_info"], e
        )
        return None
    if info is None:
        log.info(
            "the policy server at %s has no /info: the checks against the training data are skipped", cfg["policy_info"]
        )
    else:
        ckpt = info.get("checkpoint") or {}
        log.info("policy server serves %s / %s", ckpt.get("run"), ckpt.get("file"))
    return info


def check_against_info(cfg: dict, info: dict | None) -> list:
    """Warnings from the config against the training data the server reports: instructions not byte for byte a
    training one, per-step ``limits`` that would stop normal motion or catch no jump, no ``tracking_delay_s`` (with
    what the model's actions are, or that the server does not say)."""
    data = (info or {}).get("data") or {}
    out = []
    known = [d["text"] for d in data.get("instructions") or ()]
    for text in [cfg["instruction"], *cfg["tasks"]]:
        if text and known and text not in known:
            close = difflib.get_close_matches(text, known, n=1, cutoff=0.6)
            out.append(
                f"instruction {text!r} is not one of the {len(known)} training instructions byte for byte"
                + (f" (closest: {close[0]!r})" if close else "")
                + ": a paraphrase is off the training distribution"
            )
    q = data.get("action_step_q999") or {}
    for name, limit in cfg["limits"].items():
        if name in cfg["units"] or not q.get(name):
            continue  # robot units differ from the data's
        m = max(q[name])
        if float(limit) < m:
            out.append(
                f"limits.{name} {limit} is below the data's per-step motion (q99.9 {m:.4g}): normal motion stops"
            )
        elif float(limit) > 3 * m:
            out.append(
                f"limits.{name} {limit} is over 3 x the data's per-step motion (q99.9 {m:.4g}): no jump trips it"
            )
    leads = data.get("action_lead_s")
    if leads is not None and not cfg["tracking_delay_s"]:
        out.append(
            f"tracking_delay_s is unset: the model's actions lead the measured state by {leads} s in its data (0: the "
            "next state), and nothing more of this robot's controller delay is covered; measure it "
            "(examples/clients/ros/report.py on a serial run: tracking_delay_ms) and set it before parallel"
        )
    elif data and not cfg["tracking_delay_s"]:
        out.append(
            "tracking_delay_s is unset, and the server does not say what the model's actions are (a deploy_info.json "
            "from before action_lead_s): with actions that are the next state, the command steps back by this "
            "robot's tracking delay at every chunk boundary; measure it (examples/clients/ros/report.py on a serial run: "
            "tracking_delay_ms), set it, and set action_lead_s or rewrite the deploy_info (`apexio-peraction data export-deploy-info`)"
        )
    return out + _grasp_warnings(cfg, data, set((info or {}).get("embodiment", {}).get("invert") or ()))


def _grasp_warnings(cfg: dict, data: dict, invert: set) -> list:
    """The gripper logic against the data's grasps (``data.gripper_grasps``): a gripper the data grasps with but no
    logic decided for, a close threshold the hold level of a task never reaches (policy backend: ``units`` map the
    data's levels to the robot's)."""
    out = []
    for name, per in (data.get("gripper_grasps") or {}).items():
        holds = {t: g["hold"]["min"] for t, g in per.items() if g.get("grasps")}
        if not holds or name not in cfg["action"]:
            continue
        if name not in cfg["grasp"] and name not in cfg["snap"]:
            out.append(
                f"the data grasps with {name} in {len(holds)} instructions, and neither grasp nor snap is set: its "
                "command is the model's, the next measured aperture (where the fingers stopped, not how hard to "
                "close); decide its logic from tools/inspect_server.py --grippers (docs/agent/deploy.md, the gripper logic)"
            )
            continue
        if name not in cfg["units"]:
            continue
        a, b = cfg["units"][name]
        for text, hold in holds.items():
            robot = a + (hold if name in invert else 1.0 - hold) * (b - a)
            if name in cfg["grasp"]:
                g = cfg["grasp"][name]
                share = (robot - g["opened"]) / (g["closed"] - g["opened"])
                if g["close_above"] >= share:
                    out.append(f"grasp.{name}.close_above {g['close_above']} is not below the hold level of {text!r} "
                               f"({share:.2f} of opened -> closed): that grasp never closes")  # fmt: skip
            else:
                s = cfg["snap"][name]
                sign = 1.0 if s["to"] > s["threshold"] else -1.0
                if sign * robot <= sign * s["threshold"]:
                    out.append(f"snap.{name}.threshold {s['threshold']} is beyond the hold level of {text!r} "
                               f"({robot:.3f} robot units): that grasp never snaps")  # fmt: skip
    return out


def suggested_limits(cfg: dict, info: dict | None) -> dict:
    """1.5 x the data's per-step q99.9 per published field (robot units = data units: not for ``units`` fields)."""
    q = ((info or {}).get("data") or {}).get("action_step_q999") or {}
    return {n: round(1.5 * max(q[n]), 4) for n in cfg["action"] if q.get(n) and n not in cfg["units"]}


def check_observation_against_info(info: dict | None, state: dict, images: dict, skip=()) -> list:
    """Warnings for the first observation: a state dim outside the data's range (units, order, frame) or outside the
    demonstrations' start poses, a camera whose aspect differs from the recording's (another field of view).
    ``state`` in the data's units; ``skip``: fields whose units this client does not convert (control's grippers)."""
    data = (info or {}).get("data") or {}
    out = []

    def outside(values, rng):
        lo, hi = np.asarray(rng["min"], np.float64), np.asarray(rng["max"], np.float64)
        pad = 0.1 * (hi - lo) + 1e-6
        return np.flatnonzero((values < lo - pad) | (values > hi + pad))

    for name, values in state.items():
        if name in skip:
            continue
        v = np.asarray(values, np.float64).reshape(-1)
        full, start = (data.get("state_range") or {}).get(name), (data.get("start_state") or {}).get(name)
        if full and len(full["min"]) == len(v) and len(bad := outside(v, full)):
            out.append(
                f"state.{name} dims {bad.tolist()} = {np.round(v[bad], 4).tolist()} are outside the data's range "
                f"[{np.round(np.asarray(full['min'])[bad], 4).tolist()}, "
                f"{np.round(np.asarray(full['max'])[bad], 4).tolist()}]: "
                "units, order or frame"
            )
        elif start and len(start["min"]) == len(v) and len(bad := outside(v, start)):
            out.append(
                f"state.{name} dims {bad.tolist()} = {np.round(v[bad], 4).tolist()} are outside the demonstrations' "
                f"start poses [{np.round(np.asarray(start['min'])[bad], 4).tolist()}, "
                f"{np.round(np.asarray(start['max'])[bad], 4).tolist()}]: move the robot to a start like theirs"
            )
    for name, image in images.items():
        size = (data.get("video_size") or {}).get(name)
        if not size or getattr(image, "ndim", 0) < 2:
            continue
        h, w = image.shape[:2]
        if abs((w / h) / (size[1] / size[0]) - 1) > 0.02:
            out.append(
                f"camera {name} streams {w}x{h}, the data was recorded at {size[1]}x{size[0]}: another aspect, "
                "so the center crop shows another field of view"
            )
    return out
