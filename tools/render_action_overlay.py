"""Chunks drawn on a camera image in 2.5D: where the hand goes, how it turns and when it closes, against where the task
needs it; the hand measured now doubles as a check of the extrinsics and the pose frame (docs/agent/deploy.md,
"Projecting the predicted path onto an image").

    python tools/render_action_overlay.py camera --size W H (--fov HFOV VFOV | --intrinsics FX FY CX CY) [--dist K1 K2 P1 P2 K3]
                                   [--tf X Y Z QX QY QZ QW] [--nominal] [--table-z Z]
                                   [--approach z --jaw y --max-open 0.08 --tcp 0] --out cam.yaml
    python tools/render_action_overlay.py fit    --camera cam.yaml --points points.json [--out cam.yaml]
    python tools/render_action_overlay.py draw   --camera cam.yaml --image head.jpg --paths paths.json --out overlay.png
    python tools/render_action_overlay.py record --camera cam.yaml --record RECORD.jsonl --frames DIR --field F [--field F ...]
                                   [--gripper F=G ...] [--info HOST:PORT] [--history 3] [--camera-name head] --out DIR

How a chunk is drawn: a tube along the tool point, coloured by time (purple to yellow over the chunk) and narrower
with distance; a simplified gripper (stem, palm, two fingers) at points spaced along it, its turn and opening at that
step, fading in, the last one solid; the hand measured at the request as a light-blue gripper; with ``table_z``, the
path's shadow on the table and dashed drops from each gripper to it (height). The light-blue gripper is drawn at the
measured pose, so it must cover the real gripper in the image: when it does not, the extrinsics or the pose frame are
wrong. ``record`` adds the earlier chunks faded with a dot at each request's measured hand; ``tools/evaluate_open_loop.py``
draws the recording in green beside the prediction.

``cam.yaml``: ``size`` ``[W, H]`` (the resolution ``K`` belongs to), ``K`` (3 x 3), ``dist`` (OpenCV order, zeros:
none), ``T_cam_base`` (4 x 4, the pose frame to the camera's optical frame), ``nominal`` (K from a datasheet field of
view, not a calibration), and optional ``table_z`` (the table's height in the pose frame, z up) and ``gripper``
(``approach``: the tool axis pointing at the object, ``jaw``: the axis the fingers open along, ``max_open`` in m,
``tcp``: the tool point's distance from the pose's origin along ``approach`` in m, 0 when the pose is the tool point;
a wrist or flange pose: about the gripper's length). A frame of the same aspect at another size scales K; another
aspect is a crop: refused. ``--tf``: the translation and quaternion (xyzw) ``tf2_echo <camera>_optical_frame <base>``
prints.

``points.json``: ``[{"xyz": [x, y, z], "uv": [u, v]}, ...]`` from 6 to 10 frames with the hand at different places and
depths: the measured tool point, and its pixel in the same frame at ``size``; or ``{"pose": [x, y, z, r1 .. r6], ...}``,
the measured hand pose, its tool point taken ``tcp`` along ``approach``. ``fit`` prints each point's reprojection error
with every point in the fit and with that point left out of it. It needs K: the marks cannot tell a wider lens from a
camera further away unless they span the image and the depths.

``paths.json``: ``{"predicted": P, "recorded": P, "now": pose, "now_open": o}``, any of them. ``P``: ``[[x, y, z],
...]`` (a tube only, at the poses' origin), ``[[x, y, z, r1 .. r6], ...]`` (xyz + rot6d: grippers too), or ``{"poses":
[...], "open": [...]}`` with the opening per step (1 open .. 0 closed). ``now``: one pose; ``now_open``: its opening
(default: the prediction's first, else open).

``record``: a ROS client run with ``record:`` and ``record_frames:``. One image per chunk, on the frame its request was
planned on, per ``--field`` (a 9-D pose field). ``--gripper l_hand_pose_root=l_aperture``: the opening comes from that
field (the data's units; ``--info`` reads which ones the embodiment inverts, else ``--closed-is-one``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages" / "apexio"))
from apexio.motion import rot6d_to_matrix

AXES = {"x": 0, "y": 1, "z": 2}
NOW = np.array([250.0, 205.0, 150.0])  # the measured hand (BGR light blue)
HALO = (22, 22, 22)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ------------------------------------------------------------------------------------------------------- the camera


def k_from_fov(w: float, h: float, hfov_deg: float, vfov_deg: float) -> np.ndarray:
    fx, fy = w / 2 / np.tan(np.radians(hfov_deg) / 2), h / 2 / np.tan(np.radians(vfov_deg) / 2)
    return np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], dtype=np.float64)


def tf_to_matrix(x, y, z, qx, qy, qz, qw) -> np.ndarray:
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    qx, qy, qz, qw = q / np.linalg.norm(q)
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]
    T[:3, 3] = [x, y, z]
    return T


def load_camera(path) -> dict:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    T = raw.get("T_cam_base")
    grip = raw.get("gripper") or {}
    return {
        "size": [int(raw["size"][0]), int(raw["size"][1])],
        "K": np.asarray(raw["K"], np.float64).reshape(3, 3),
        "dist": np.asarray(raw.get("dist") or [0.0] * 5, np.float64),
        "T_cam_base": None if T is None else np.asarray(T, np.float64).reshape(4, 4),
        "nominal": bool(raw.get("nominal", False)),
        "table_z": None if raw.get("table_z") is None else float(raw["table_z"]),
        "gripper": {
            "approach": str(grip.get("approach", "z")),
            "jaw": str(grip.get("jaw", "y")),
            "max_open": float(grip.get("max_open", 0.08)),
            "tcp": float(grip.get("tcp", 0.0)),
        },
    }


def save_camera(path, cam: dict) -> None:
    T = cam.get("T_cam_base")
    out = {
        "size": list(cam["size"]),
        "K": np.asarray(cam["K"]).round(6).tolist(),
        "dist": np.asarray(cam["dist"]).round(8).tolist(),
        "T_cam_base": None if T is None else np.asarray(T).round(6).tolist(),
        "nominal": bool(cam.get("nominal", False)),
        "table_z": cam.get("table_z"),
        "gripper": dict(cam.get("gripper") or {"approach": "z", "jaw": "y", "max_open": 0.08, "tcp": 0.0}),
    }
    Path(path).write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf-8")


def camera_at(cam: dict, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """``(K, dist)`` for a ``w`` x ``h`` frame of the camera: K scaled from ``size``; another aspect is refused."""
    W, H = cam["size"]
    if abs((w / h) / (W / H) - 1) > 0.01:
        raise ValueError(f"a {w}x{h} frame is not the aspect of the camera's {W}x{H}: a crop shifts cx, cy")
    K = cam["K"].copy()
    K[0, 0], K[0, 2], K[1, 1], K[1, 2] = K[0, 0] * w / W, K[0, 2] * w / W, K[1, 1] * h / H, K[1, 2] * h / H
    return K, cam["dist"]


def project(xyz, K, dist, T) -> tuple[np.ndarray, np.ndarray]:
    """``(uv [N, 2], in front of the camera [N])`` of points in the pose frame."""
    xyz = np.ascontiguousarray(np.asarray(xyz, np.float64).reshape(-1, 3))  # a field's slice is strided: OpenCV refuses
    front = xyz @ T[2, :3] + T[2, 3] > 1e-6
    rvec = cv2.Rodrigues(np.ascontiguousarray(T[:3, :3]))[0]
    tvec = np.ascontiguousarray(T[:3, 3])
    uv = cv2.projectPoints(xyz, rvec, tvec, np.asarray(K, np.float64), np.asarray(dist, np.float64))[0].reshape(-1, 2)
    return uv, front


def in_view(cam: dict, w: int, h: int, rows) -> float:
    """The share of the poses' origins (``rows``: xyz first) in front of the camera and inside a ``w`` x ``h`` frame.
    0 for a whole run: the image shows none of the path, and the overlay checks nothing."""
    xyz = np.asarray(rows, np.float64).reshape(len(rows), -1)[:, :3]
    if not len(xyz) or cam["T_cam_base"] is None:
        return 0.0
    K, dist = camera_at(cam, w, h)
    uv, front = project(xyz, K, dist, cam["T_cam_base"])
    inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return float(inside.mean())


def view_summary(shares: list) -> str:
    """One line on how much of the drawn paths fell inside the images (``in_view`` per image)."""
    blind = sum(1 for s in shares if s == 0)
    line = f"{len(shares)} images, {blind} with no path point inside the image"
    if shares and blind == len(shares):
        line += (": the overlays show nothing to check. The extrinsics, the pose frame or the field is wrong, or the "
                 "hand is out of this camera's view (docs/agent/deploy.md, Projecting the predicted path)")  # fmt: skip
    return line


def _solve(xyz, uv, K, dist) -> np.ndarray:
    ok, rvec, tvec = cv2.solvePnP(xyz, uv, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise RuntimeError("solvePnP found no pose: check the marks and the measured positions")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return T


def fit_extrinsics(xyz, uv, K, dist) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(T_cam_base, px error per point, px error per point when it is left out of the fit)``."""
    xyz, uv = np.asarray(xyz, np.float64).reshape(-1, 3), np.asarray(uv, np.float64).reshape(-1, 2)
    if len(xyz) < 4:
        raise ValueError(f"{len(xyz)} points: mark at least 4 frames (6 to 10 with the hand at different places)")
    T = _solve(xyz, uv, K, dist)
    err = np.linalg.norm(project(xyz, K, dist, T)[0] - uv, axis=1)
    held = np.array(
        [
            np.linalg.norm(
                project(xyz[i], K, dist, _solve(np.delete(xyz, i, 0), np.delete(uv, i, 0), K, dist))[0][0] - uv[i]
            )
            for i in range(len(xyz))
        ]
    )
    return T, err, held


# -------------------------------------------------------------------------------------------------------- the poses


def poses(rows) -> tuple[np.ndarray, list | None]:
    """``[N, 3]`` positions and, for 9-D rows (xyz + rot6d), their rotations."""
    a = np.asarray(rows, np.float64).reshape(len(rows), -1)
    return a[:, :3], ([rot6d_to_matrix(r[3:9]) for r in a] if a.shape[1] >= 9 else None)


def tool_rows(rows, gripper: dict) -> np.ndarray:
    """9-D rows moved ``tcp`` along ``approach``, to the tool point; other rows as they are."""
    a = np.array(rows, np.float64).reshape(len(rows), -1)
    if gripper.get("tcp") and a.shape[1] >= 9:
        a[:, :3] += gripper["tcp"] * np.array([rot6d_to_matrix(r[3:9])[:, AXES[gripper["approach"]]] for r in a])
    return a


def _slerp(R0, R1, t):
    return R0 @ cv2.Rodrigues(cv2.Rodrigues(R0.T @ R1)[0].ravel() * t)[0]


def resample(P, Rs, opening, sub=8):
    """Catmull-Rom through the steps, rotations slerped, openings linear; ``s`` in [0, 1] along the chunk."""
    n = len(P)
    if n < 2:
        return P, Rs, opening, np.zeros(n)
    ext = np.vstack([P[0] - (P[1] - P[0]), P, P[-1] + (P[-1] - P[-2])])
    pts, rots, opens, s = [], [], [], []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i : i + 4]
        for k in range(sub):
            t = k / sub
            pts.append(
                0.5
                * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3)
            )
            if Rs is not None:
                rots.append(_slerp(Rs[i], Rs[i + 1], t))
            opens.append(opening[i] * (1 - t) + opening[i + 1] * t)
            s.append((i + t) / (n - 1))
    pts.append(P[-1])
    if Rs is not None:
        rots.append(Rs[-1])
    opens.append(opening[-1])
    s.append(1.0)
    return np.array(pts), (rots if Rs is not None else None), np.array(opens), np.array(s)


# ------------------------------------------------------------------------------------------------------ the drawing


def palette(name: str) -> np.ndarray:
    """256 BGR colours over a chunk's time: ``predicted`` (plasma, purple to yellow) or ``recorded`` (greens)."""
    if name == "predicted":
        return (
            cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_PLASMA)
            .reshape(-1, 3)
            .astype(float)
        )
    a = np.linspace(0, 1, 256)[:, None]
    return np.array([70.0, 120, 25]) * (1 - a) + np.array([170.0, 245, 170]) * a


def _c(color) -> tuple:
    return tuple(int(np.clip(v, 0, 255)) for v in color)


def _p(uv) -> tuple:
    return int(round(float(uv[0]))), int(round(float(uv[1])))


def _blend(img, layer, mask, alpha):
    m = (mask.astype(np.float32) / 255.0 * alpha)[..., None]
    img[:] = (img * (1 - m) + layer * m).astype(np.uint8)


class CameraView:
    """A frame being drawn on: the camera at its (supersampled) size, the scene's table and the gripper's geometry."""

    def __init__(self, cam: dict, w: int, h: int, ss: int = 2):
        K, self.dist = camera_at(cam, w, h)
        self.K = K.copy()
        self.K[:2] *= ss
        self.T, self.ss = cam["T_cam_base"], ss
        self.table_z, self.gripper = cam.get("table_z"), cam["gripper"]

    def project(self, xyz) -> tuple[np.ndarray, np.ndarray]:
        xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
        depth = xyz @ self.T[2, :3] + self.T[2, 3]
        return project(xyz, self.K, self.dist, self.T)[0], depth

    def px(self, metres, depth) -> float:
        return float(self.K[0, 0] * metres / max(float(depth), 1e-3))


def draw_shadow(img, view: CameraView, P, alpha=0.32, width_m=0.012):
    uv, z = view.project(np.c_[P[:, :2], np.full(len(P), view.table_z)])
    mask = np.zeros(img.shape[:2], np.uint8)
    for i in range(len(P) - 1):
        cv2.line(mask, _p(uv[i]), _p(uv[i + 1]), 255, max(1, int(view.px(width_m, z[i]))), cv2.LINE_AA)
    _blend(img, np.zeros_like(img), cv2.GaussianBlur(mask, (0, 0), 4 * view.ss), alpha)


def _dashed(img, a, b, color, th, dash):
    n = max(1, int(np.linalg.norm(np.subtract(b, a)) / dash))
    for k in range(0, n, 2):
        cv2.line(img, _p(a + (b - a) * k / n), _p(a + (b - a) * min(k + 1, n) / n), _c(color), th, cv2.LINE_AA)


def draw_drop(img, view: CameraView, p, alpha=0.45):
    (a, b), _ = view.project([p, [p[0], p[1], view.table_z]])
    layer = img.copy()
    _dashed(layer, a, b, (235, 235, 235), view.ss, 4 * view.ss)
    cv2.ellipse(layer, _p(b), (3 * view.ss, 2 * view.ss), 0, 0, 360, (60, 60, 60), -1, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)


def draw_tube(img, view: CameraView, P, s, pal, radius_m=0.005, alpha=1.0):
    """The path: a halo, then the time colours far to near, a highlight along its top edge."""
    uv, z = view.project(P)
    w = np.maximum(2.0, [2 * view.px(radius_m, d) for d in z])
    layer = img.copy() if alpha < 1 else img
    for i in range(len(P) - 1):
        cv2.line(layer, _p(uv[i]), _p(uv[i + 1]), HALO, int(w[i] + 3 * view.ss), cv2.LINE_AA)
    for i in sorted(range(len(P) - 1), key=lambda i: -z[i]):
        col = _c(pal[int(np.clip(s[i], 0, 1) * 255)])
        cv2.line(layer, _p(uv[i]), _p(uv[i + 1]), col, int(w[i]), cv2.LINE_AA)
        cv2.circle(layer, _p(uv[i + 1]), int(w[i] / 2), col, -1, cv2.LINE_AA)
    for i in range(len(P) - 1):
        off = np.array([0.0, -0.22 * w[i]])
        hi = _c(pal[int(np.clip(s[i], 0, 1) * 255)] * 0.5 + 127)
        cv2.line(layer, _p(uv[i] + off), _p(uv[i + 1] + off), hi, max(1, int(w[i] * 0.22)), cv2.LINE_AA)
    if alpha < 1:
        cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)


def gripper_segments(p, R, opening, gripper: dict):
    """Stem, palm bar, two fingers; the tool point between the fingertips, ``approach`` pointing at the object."""
    a, j = R[:, AXES[gripper["approach"]]], R[:, AXES[gripper["jaw"]]]
    w = 0.012 + float(np.clip(opening, 0, 1)) * gripper["max_open"]
    palm, wrist = p - 0.045 * a, p - 0.085 * a
    k0, k1, t0, t1 = palm + w / 2 * j, palm - w / 2 * j, p + w / 2 * j, p - w / 2 * j
    return [(wrist, palm), (k0, k1), (k0, t0), (k1, t1)], (t0, t1)


def draw_gripper(img, view: CameraView, p, R, opening, color, alpha=1.0, width_m=0.0042):
    segs, tips = gripper_segments(p, R, opening, view.gripper)
    layer = img.copy() if alpha < 1 else img
    mask = np.zeros(img.shape[:2], np.uint8) if alpha < 1 else None
    drawn = []
    for k, (a, b) in enumerate(segs):
        (ua, ub), (za, zb) = view.project([a, b])
        drawn.append((ua, ub, max(2, int((0.65 if k == 0 else 1.0) * view.px(width_m, 0.5 * (za + zb))))))
    for ua, ub, th in drawn:  # the halo under all of it
        for target, col in ((layer, HALO), (mask, 255)):
            if target is not None:
                cv2.line(target, _p(ua), _p(ub), col, th + 3 * view.ss, cv2.LINE_AA)
                for q in (ua, ub):
                    cv2.circle(target, _p(q), (th + 3 * view.ss) // 2, col, -1, cv2.LINE_AA)
    for k, (ua, ub, th) in enumerate(drawn):
        col = _c(np.asarray(color, float) * (0.6 if k == 0 else 1.0))  # the stem darker than palm and fingers
        cv2.line(layer, _p(ua), _p(ub), col, th, cv2.LINE_AA)
        for q in (ua, ub):
            cv2.circle(layer, _p(q), th // 2, col, -1, cv2.LINE_AA)
    for t in tips:
        (ut,), (zt,) = view.project([t])
        cv2.circle(
            layer,
            _p(ut),
            max(2, int(view.px(width_m * 0.9, zt))),
            _c(np.asarray(color, float) * 0.5 + 127),
            -1,
            cv2.LINE_AA,
        )
    if alpha < 1:
        _blend(img, layer, mask, alpha)


def pick_ghosts(uv, min_px) -> list:
    """Steps to draw a gripper at: the first, the last, none in between closer than ``min_px`` on screen."""
    keep = [0]
    for i in range(1, len(uv) - 1):
        if np.linalg.norm(uv[i] - uv[keep[-1]]) >= min_px and np.linalg.norm(uv[-1] - uv[i]) >= 0.6 * min_px:
            keep.append(i)
    return keep + ([len(uv) - 1] if len(uv) > 1 else [])


def draw_chunk(img, view: CameraView, rows, opening=None, pal=None, *, now=None, now_open=1.0, alpha=1.0, ghosts=True,
               min_px=60, tube_m=0.005, ghost_alpha=(0.35, 0.9), drops=True):  # fmt: skip
    """One chunk: shadow, tube, grippers spaced along it (``rows`` 9-D) fading in, the last solid; ``now`` (a pose):
    the hand measured at the request, light blue."""
    pal = palette("predicted") if pal is None else pal
    P, Rs = poses(tool_rows(rows, view.gripper))
    now = None if now is None else tool_rows([now], view.gripper)[0]
    opening = np.ones(len(P)) if opening is None else np.asarray(opening, float)
    Q, _, _, s = resample(P, Rs, opening)
    if view.table_z is not None:
        draw_shadow(img, view, Q, alpha=0.32 * alpha)
    draw_tube(img, view, Q, s, pal, radius_m=tube_m, alpha=alpha)
    if not ghosts or Rs is None:
        return
    uv, z = view.project(P)
    keep = pick_ghosts(uv, min_px * view.ss)
    if now is not None:
        n_uv = view.project(np.asarray(now, float)[:3])[0][0]
        keep = [i for i in keep if i == len(P) - 1 or np.linalg.norm(uv[i] - n_uv) >= min_px * view.ss]
    for i in sorted(keep, key=lambda i: -z[i]) if (drops and view.table_z is not None) else []:
        draw_drop(img, view, P[i], alpha=0.45 * alpha)
    if now is not None:
        n_P, n_R = poses([now])
        if n_R is not None:
            draw_gripper(img, view, n_P[0], n_R[0], now_open, NOW, alpha=alpha)
    last = len(P) - 1
    for i in sorted(keep, key=lambda i: -z[i]):
        t = i / max(last, 1)
        lo, hi = ghost_alpha
        a = alpha if i == last else alpha * (lo + (hi - lo) * t)
        draw_gripper(
            img, view, P[i], Rs[i], opening[i], pal[int(t * 255)], alpha=a, width_m=0.005 if i == last else 0.0042
        )


def draw_dot(img, view: CameraView, p, color=NOW):
    uv = view.project(tool_rows([p], view.gripper)[0][:3])[0][0]
    cv2.circle(img, _p(uv), 6 * view.ss, HALO, -1, cv2.LINE_AA)
    cv2.circle(img, _p(uv), 4 * view.ss, _c(color), -1, cv2.LINE_AA)


def draw_ties(img, view: CameraView, a_rows, b_rows, every=3, labels=True):
    """Dashed lines between the same steps of two paths, with the tool points' distance in mm."""
    a, b = tool_rows(a_rows, view.gripper)[:, :3], tool_rows(b_rows, view.gripper)[:, :3]
    ua, ub = view.project(a)[0], view.project(b)[0]
    err = np.linalg.norm(a[: len(b)] - b[: len(a)], axis=1) * 1000
    for i in range(every, min(len(ua), len(ub)), every):
        _dashed(img, ua[i], ub[i], (255, 255, 255), view.ss, 3 * view.ss)
        if labels:
            cv2.putText(img, f"{err[i]:.0f}", _p((ua[i] + ub[i]) / 2 + [7 * view.ss, 4 * view.ss]), FONT, 0.4 * view.ss,
                        (255, 255, 255), view.ss, cv2.LINE_AA)  # fmt: skip
    return err


# `view` keeps the callers as they are
def legend(img, view: CameraView, entries, lines=()):
    """Top left, on a dark band (the hands work in the lower part of a head camera's view): ``lines`` of text, then a
    colour bar per palette entry ``(label, palette)`` and a dot per ``(label, colour)``."""
    h, w_img = img.shape[:2]
    u = float(np.clip(w_img / 960.0, 0.5, 3.0))  # sizes follow the (supersampled) frame's width
    th = max(1, int(round(u)))
    scale = 0.42 * u
    pad = int(8 * u)
    top = pad + (int((len(lines) * 19 + 10) * u) if lines else 0)
    x, y = int(18 * u), top + int(26 * u)
    widths = [int(170 * u) + int(30 * u) if np.asarray(item).ndim == 2 else int(140 * u) for _, item in entries]
    fit = [w for k, w in enumerate(widths) if x + sum(widths[: k + 1]) < w_img]
    if fit and y + int(34 * u) < h:
        roi = img[top + pad // 2 : y + int(34 * u), pad : x + sum(fit) - int(14 * u)]
        roi[:] = (roi * 0.45).astype(np.uint8)
    for label, item in entries:
        item = np.asarray(item, float)
        if item.ndim == 2:
            w = int(170 * u)
            if x + w >= w_img or y + int(34 * u) >= h:
                break
            for i in range(w):
                img[y : y + int(11 * u), x + i] = _c(item[int(i / (w - 1) * 255)])
            cv2.rectangle(img, (x, y), (x + w, y + int(11 * u)), HALO, th)
            cv2.putText(img, label, (x, y - int(6 * u)), FONT, scale, (245, 245, 245), th, cv2.LINE_AA)
            cv2.putText(img, "start", (x, y + int(26 * u)), FONT, scale, (230, 230, 230), th, cv2.LINE_AA)
            cv2.putText(
                img, "end", (x + w - int(26 * u), y + int(26 * u)), FONT, scale, (230, 230, 230), th, cv2.LINE_AA
            )
            x += w + int(30 * u)
        else:
            if x + int(140 * u) >= w_img or y + int(34 * u) >= h:
                break
            c = (x + int(6 * u), y + int(6 * u))
            cv2.circle(img, c, int(6 * u), HALO, -1, cv2.LINE_AA)
            cv2.circle(img, c, int(4 * u), _c(item), -1, cv2.LINE_AA)
            cv2.putText(img, label, (x + int(16 * u), y + int(11 * u)), FONT, scale, (245, 245, 245), th, cv2.LINE_AA)
            x += int(140 * u)
    if lines:
        width = min(w_img - pad, max(cv2.getTextSize(t, FONT, scale * 1.1, th)[0][0] for t in lines) + 2 * pad)
        roi = img[pad : pad + int((len(lines) * 19 + 10) * u), pad:width]
        roi[:] = (roi * 0.3).astype(np.uint8)
        for k, t in enumerate(lines):
            cv2.putText(
                img, t, (2 * pad, pad + int((19 * k + 21) * u)), FONT, scale * 1.1, (245, 245, 245), th, cv2.LINE_AA
            )


def render(bgr, cam: dict, paint, ss: int = 2) -> np.ndarray:
    """``paint(img, view)`` on the frame supersampled ``ss`` times, back at the frame's size."""
    if cam["T_cam_base"] is None:
        raise ValueError("the camera file has no T_cam_base: fill it from TF or `render_action_overlay.py fit` first")
    h, w = bgr.shape[:2]
    big = cv2.resize(bgr, (w * ss, h * ss), interpolation=cv2.INTER_LINEAR)
    paint(big, CameraView(cam, w, h, ss))
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)


def _path(spec):
    """paths.json entry -> (rows, opening or None)."""
    if isinstance(spec, dict):
        return np.asarray(spec["poses"], float), spec.get("open")
    return np.asarray(spec, float), None


def draw(bgr, paths: dict, cam: dict) -> np.ndarray:
    """``paths``: ``{"predicted": ..., "recorded": ..., "now": pose}`` as in paths.json."""

    def paint(img, view):
        entries = []
        if "recorded" in paths:
            rows, op = _path(paths["recorded"])
            draw_chunk(img, view, rows, op, palette("recorded"), alpha=0.8, tube_m=0.0035, ghost_alpha=(0.25, 0.45),
                       min_px=120, drops=False)  # fmt: skip
            entries.append(("recorded", palette("recorded")))
        if "predicted" in paths and "recorded" in paths:
            draw_ties(img, view, _path(paths["predicted"])[0], _path(paths["recorded"])[0])
        if "predicted" in paths:
            rows, op = _path(paths["predicted"])
            now_open = paths.get("now_open", 1.0 if op is None else float(op[0]))
            draw_chunk(img, view, rows, op, palette("predicted"), now=paths.get("now"), now_open=now_open)
            entries.insert(0, ("predicted", palette("predicted")))
        elif paths.get("now") is not None:
            n_P, n_R = poses(tool_rows([paths["now"]], view.gripper))
            if n_R is not None:
                draw_gripper(img, view, n_P[0], n_R[0], paths.get("now_open", 1.0), NOW)
        if paths.get("now") is not None:
            entries.append(("hand now", NOW))
        legend(img, view, entries)

    return render(bgr, cam, paint)


def gripper_opening(values, inverted: bool) -> np.ndarray:
    """A gripper field in the data's units -> opening (1 open .. 0 closed)."""
    v = np.clip(np.asarray(values, float).reshape(-1), 0, 1)
    return 1 - v if inverted else v


def record_overlays(cam: dict, record, frames_dir, fields, camera_name: str, out_dir, grippers=None, inverted=(),
                    history: int = 3) -> list:  # fmt: skip
    """One image per chunk of a ROS client record (``record_frames`` images): the chunk, its measured hand, and the
    ``history`` chunks before it faded with a dot at each one's measured hand. Returns the files written."""
    grippers = grippers or {}
    rows = [json.loads(line) for line in Path(record).read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = {r["step"]: r for r in rows if "step" in r}
    chunks = [r for r in rows if "actions" in r]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written, shares = [], []

    def measured(step, field):
        st = steps.get(step, {}).get("state", {}).get(field)
        return st if st is not None and len(st) >= 9 else None

    for k, chunk in enumerate(chunks):
        step = int(chunk.get("requested", chunk["chunk"]))
        frame = Path(frames_dir) / f"{step:06d}_{camera_name}.jpg"
        if not frame.exists():
            continue

        def paint(img, view, k=k, chunk=chunk, step=step):
            for old in chunks[max(0, k - history) : k]:
                age = k - chunks.index(old)
                for field in fields:
                    pred = [a[field] for a in old["actions"] if field in a]
                    if len(pred) > 1:
                        draw_chunk(img, view, pred, alpha=0.75 - 0.15 * age, ghosts=False, tube_m=0.0035)
                    m = measured(int(old.get("requested", old["chunk"])), field)
                    if m is not None:
                        draw_dot(img, view, m)
            for field in fields:
                pred = [a[field] for a in chunk["actions"] if field in a]
                if len(pred) < 2:
                    continue
                g = grippers.get(field)
                opening = gripper_opening([a[g] for a in chunk["actions"]], g in inverted) if g else None
                draw_chunk(
                    img, view, pred, opening, now=measured(step, field), now_open=1.0 if opening is None else opening[0]
                )
            legend(img, view, [("chunk", palette("predicted")), ("hand now", NOW)], [f"chunk asked at step {step}"])

        path = out_dir / f"chunk_{step:06d}.png"
        bgr = cv2.imread(str(frame))
        cv2.imwrite(str(path), render(bgr, cam, paint))
        written.append(path)
        drawn = [a[f] for f in fields for a in chunk["actions"] if f in a]
        shares.append(in_view(cam, bgr.shape[1], bgr.shape[0], drawn) if drawn else 0.0)
    if written:
        print(view_summary(shares))
    return written


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n", maxsplit=1)[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("camera", help="write a camera file")
    c.add_argument("--size", nargs=2, type=int, required=True, metavar=("W", "H"))
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--fov", nargs=2, type=float, metavar=("HFOV", "VFOV"), help="degrees, from the datasheet")
    g.add_argument(
        "--intrinsics", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY"), help="from camera_info or the SDK"
    )
    c.add_argument("--dist", nargs="+", type=float, default=[0.0] * 5)
    c.add_argument("--tf", nargs=7, type=float, metavar=("X", "Y", "Z", "QX", "QY", "QZ", "QW"))
    c.add_argument("--nominal", action="store_true", help="K from a datasheet, not a calibration")
    c.add_argument("--table-z", type=float, help="the table's height in the pose frame (shadows, drop lines)")
    c.add_argument("--approach", default="z", choices=AXES, help="the tool axis pointing at the object")
    c.add_argument("--jaw", default="y", choices=AXES, help="the tool axis the fingers open along")
    c.add_argument("--max-open", type=float, default=0.08, help="the gripper's opening, m")
    c.add_argument("--tcp", type=float, default=0.0, help="the tool point along approach from the pose's origin, m")
    c.add_argument("--out", required=True)
    f = sub.add_parser("fit", help="T_cam_base from marked frames")
    f.add_argument("--camera", required=True)
    f.add_argument("--points", required=True)
    f.add_argument("--out", help="default: the camera file itself")
    d = sub.add_parser("draw", help="a chunk (and a recording) on one image")
    d.add_argument("--camera", required=True)
    d.add_argument("--image", required=True)
    d.add_argument("--paths", required=True)
    d.add_argument("--out", required=True)
    r = sub.add_parser("record", help="one image per chunk of a ROS client record")
    r.add_argument("--camera", required=True)
    r.add_argument("--record", required=True)
    r.add_argument("--frames", required=True, help="the client's record_frames directory")
    r.add_argument("--field", action="append", required=True, help="a 9-D pose field (repeat for both hands)")
    r.add_argument("--gripper", action="append", default=[], metavar="POSE=GRIPPER", help="the opening of a pose field")
    r.add_argument(
        "--info", help="apexio-peraction serve core's host:port: which gripper fields the embodiment inverts"
    )
    r.add_argument("--closed-is-one", action="store_true", help="without --info: the gripper fields read 1 when closed")
    r.add_argument("--history", type=int, default=3, help="earlier chunks drawn faded")
    r.add_argument("--camera-name", default="head", help="the fixed camera the camera file describes")
    r.add_argument("--out", required=True)
    return p


def main(argv=None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if args.cmd == "camera":
        _write_camera(args)
    elif args.cmd == "fit":
        _fit(args)
    elif args.cmd == "draw":
        _draw_one(p, args)
    else:
        _record(args)
    return 0


def _write_camera(args) -> None:
    w, h = args.size
    K = (
        k_from_fov(w, h, *args.fov)
        if args.fov
        else np.array(
            [[args.intrinsics[0], 0, args.intrinsics[2]], [0, args.intrinsics[1], args.intrinsics[3]], [0, 0, 1]]
        )
    )
    T = tf_to_matrix(*args.tf) if args.tf else None
    save_camera(
        args.out,
        {
            "size": [w, h],
            "K": K,
            "dist": args.dist,
            "T_cam_base": T,
            "nominal": bool(args.fov or args.nominal),
            "table_z": args.table_z,
            "gripper": {"approach": args.approach, "jaw": args.jaw, "max_open": args.max_open, "tcp": args.tcp},
        },
    )
    print(
        f"wrote {args.out}"
        + ("" if T is not None else ": no T_cam_base yet (`--tf`, or `render_action_overlay.py fit`)")
    )


def _fit(args) -> None:
    cam = load_camera(args.camera)
    pts = json.loads(Path(args.points).read_text(encoding="utf-8"))
    xyz = [q["xyz"] if "xyz" in q else tool_rows([q["pose"]], cam["gripper"])[0, :3] for q in pts]
    T, err, held = fit_extrinsics(xyz, [q["uv"] for q in pts], cam["K"], cam["dist"])
    print(f"{'point':>5} {'error px':>9} {'left out px':>12}")
    for i, (e, o) in enumerate(zip(err, held)):
        print(f"{i:5d} {e:9.2f} {o:12.2f}")
    print(
        f"median {np.median(err):.2f} px, max {err.max():.2f} px; left out: median {np.median(held):.2f}, max "
        f"{held.max():.2f}"
    )
    print(f"camera at {np.round(-T[:3, :3].T @ T[:3, 3], 3).tolist()} in the pose frame: check it against the URDF")
    cam["T_cam_base"] = T
    save_camera(args.out or args.camera, cam)
    print(f"wrote T_cam_base to {args.out or args.camera}")


def _draw_one(p: argparse.ArgumentParser, args) -> None:
    img = cv2.imread(args.image)
    if img is None:
        p.error(f"cannot read {args.image}")
    paths, cam = json.loads(Path(args.paths).read_text(encoding="utf-8")), load_camera(args.camera)
    cv2.imwrite(args.out, draw(img, paths, cam))
    rows = [r for k in ("predicted", "recorded") if k in paths for r in _path(paths[k])[0]]
    rows += [paths["now"]] if paths.get("now") is not None else []
    print(f"wrote {args.out}; {in_view(cam, img.shape[1], img.shape[0], rows):.0%} of the poses inside the image")


def _record(args) -> None:
    grippers = dict(s.split("=", 1) for s in args.gripper)
    inverted = set(grippers.values()) if args.closed_is_one else set()
    if args.info:
        from apexio.wire.policy import fetch_info

        inverted = set(((fetch_info(args.info) or {}).get("embodiment") or {}).get("invert") or [])
    written = record_overlays(load_camera(args.camera), args.record, args.frames, args.field, args.camera_name,
                              args.out, grippers, inverted, args.history)  # fmt: skip
    print(
        f"wrote {len(written)} images to {args.out}" + ("" if written else ": no record_frames image matched a chunk")
    )


if __name__ == "__main__":
    sys.exit(main())
