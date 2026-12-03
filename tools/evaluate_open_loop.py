"""Stage 2 of "Before the robot moves" (docs/agent/deploy.md): replay a held-out episode against a running policy server
the way a robot client sends it, and compare each chunk with what the demonstration did next.

    python tools/evaluate_open_loop.py --server HOST:PORT --data-root DATASET --episode N [--every FRAMES] [--count 15]
                              [--client-resize] [--instruction TEXT] [--camera cam.yaml --field F ... [--gripper F=G ...]
                              [--camera-name head]] [--out DIR]

The server serves one client: stop the robot client first. Frames are decoded at the video's own size (with
``--client-resize``, fitted to the handshake's ``image_size`` first, as apexio control does), the state is the
episode's raw ``observation.state`` and the instruction byte for byte; ``reset``, then one ``obs`` every
``--every`` frames (default one chunk: ``count x step``, ``step = round(fps / control_fps)``). Action ``k`` of the
chunk for frame ``t`` is compared with the recorded ``action[t + step * (k + 1) - 1]``.

Per action field: the chunk's mean error, that of holding the last recorded action, and their ratio. Pass: the ratio
well below 1 on every field that moves; near 1 is a policy that holds still; a field offset, scaled or mirrored is
units, order, a frame or a gripper direction. Gripper fields: the steps where the recording and the executed part of
the chunks cross 0.5. With ``--camera`` and ``--field`` (pose fields): one image per request in ``tools/render_action_overlay.py``'s
2.5D style, the prediction (purple to yellow) beside the recording (green), dashed ties between their same steps in
mm, the measured hand light blue; ``--gripper l_hand_pose_root=l_aperture`` draws the opening (the embodiment's
``invert`` from ``/info``). ``--out``: report.json, chunks.npz, overlays. Runs where the dataset and apexio-peraction
are (its video decoder).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "packages" / "apexio-peraction"),
    str(ROOT / "packages" / "apexio"),
    str(Path(__file__).parent),
]


def read_episode(root: Path, episode: int) -> dict:
    """The episode's raw state / action rows, its instruction, and where each video's frames are."""
    import pandas as pd
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text())
    eps = pd.concat(
        [pq.read_table(f).to_pandas() for f in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))]
    )
    rows = eps[eps["episode_index"] == episode]
    if rows.empty:
        raise ValueError(f"{root}: no episode {episode}")
    ep = rows.iloc[0]
    a, b = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
    frames = []
    for f in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        t = pq.read_table(f, columns=["action", "observation.state", "index"]).to_pandas()
        frames.append(t[(t["index"] >= a) & (t["index"] < b)])
    data = pd.concat(frames).sort_values("index")
    return {
        "info": info,
        "row": ep,
        "fps": float(info["fps"]),
        "action": np.stack(data["action"]).astype(np.float64),
        "state": np.stack(data["observation.state"]).astype(np.float64),
        "instruction": str(list(ep["tasks"])[0]),
    }


def decode(root: Path, ep: dict, video_key: str, frame: int) -> np.ndarray:
    """RGB frame ``frame`` of the episode from ``video_key``'s file, at the recorded size."""
    from apexio_peraction.data.deploy_info import video_size
    from apexio_peraction.data.video_io import decode_video_frames

    row, info = ep["row"], ep["info"]
    path = root / info["video_path"].format(
        video_key=video_key,
        chunk_index=int(row[f"videos/{video_key}/chunk_index"]),
        file_index=int(row[f"videos/{video_key}/file_index"]),
    )
    h, w = video_size(info["features"][video_key]) or (192, 256)
    offset = int(round(float(row[f"videos/{video_key}/from_timestamp"]) * ep["fps"]))
    return np.asarray(decode_video_frames(str(path), [offset + frame], h, w)[0])


def compare(chunks: dict, action: np.ndarray, fields, step: int) -> list:
    """Per field: the chunks' mean |error| against the recording, that of holding the last recorded action, ratio."""
    cuts = np.cumsum([0] + [int(d) for _, d in fields])
    out = []
    for (name, _), a, b in zip(fields, cuts[:-1], cuts[1:]):
        err = hold = 0.0
        for t, c in chunks.items():
            ks = np.minimum(t + step * (1 + np.arange(len(c))) - 1, len(action) - 1)
            err += float(np.abs(np.asarray(c)[:, a:b] - action[ks, a:b]).mean())
            hold += float(np.abs(action[max(t - 1, 0), a:b] - action[ks, a:b]).mean())
        n = max(len(chunks), 1)
        out.append(
            {
                "field": name,
                "error": err / n,
                "hold": hold / n,
                "ratio": err / max(hold, 1e-9),
                "moves": hold / n > 1e-6,
            }
        )
    return out


def crossings(series: dict) -> list:
    """Frames where a gripper series ``{frame: value}`` crosses 0.5, with the direction."""
    frames = sorted(series)
    out = []
    for f0, f1 in zip(frames, frames[1:]):
        if (series[f0] - 0.5) * (series[f1] - 0.5) < 0:
            out.append({"frame": f1, "to": "high" if series[f1] > 0.5 else "low"})
    return out


def gripper_timing(chunks: dict, action: np.ndarray, dims: dict, step: int, every: int) -> dict:
    """Per gripper field: its 0.5 crossings in the recording and in the executed part of each chunk (the actions
    before the next request), and each recorded one's nearest predicted one in steps."""
    out = {}
    for name, d in dims.items():
        pred = {}
        for t, c in chunks.items():
            for k in range(len(c)):
                f = t + step * (k + 1) - 1
                if f < min(t + every, len(action)):
                    pred[f] = float(np.asarray(c)[k, d])
        rec = crossings({f: float(action[f, d]) for f in pred})
        got = crossings(pred)
        out[name] = [
            {
                **r,
                "predicted": min(got, key=lambda g, at=r["frame"]: abs(g["frame"] - at))["frame"] if got else None,
                "steps_off": (min(abs(g["frame"] - r["frame"]) for g in got) / step) if got else None,
            }
            for r in rec
        ]
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n", maxsplit=1)[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--server", required=True, help="apexio-peraction serve core's host:port")
    p.add_argument("--data-root", required=True, help="the LeRobot v3 dataset")
    p.add_argument("--episode", type=int, required=True, help="a held-out episode index")
    p.add_argument("--every", type=int, help="frames between requests (default: one chunk)")
    p.add_argument("--count", type=int, default=15, help="actions per request (the chunk)")
    p.add_argument("--client-resize", action="store_true", help="fit the frames to image_size before sending")
    p.add_argument("--instruction", help="default: the episode's instruction")
    p.add_argument("--camera", help="a camera file (tools/render_action_overlay.py) for overlays")
    p.add_argument("--camera-name", help="the fixed camera that file describes (default: the first)")
    p.add_argument("--field", action="append", default=[], help="a pose field to draw (repeat)")
    p.add_argument("--gripper", action="append", default=[], metavar="POSE=GRIPPER", help="the opening of a pose field")
    p.add_argument("--out", help="a directory for report.json, chunks.npz and the overlays")
    return p


def main(argv=None) -> int:
    from apexio.wire.policy import PolicyClient, fetch_info

    args = build_parser().parse_args(argv)
    root = Path(args.data_root)
    ep = read_episode(root, args.episode)
    info = fetch_info(args.server) or {}
    client = PolicyClient(args.server)
    pong = client.handshake()
    fields, state_fields, cams, videos = _server_layout(pong, info)
    step = max(1, int(round(ep["fps"] / float(pong.get("control_fps") or 15))))
    every = args.every or args.count * step
    instruction = args.instruction if args.instruction is not None else ep["instruction"]
    print(
        f"episode {args.episode}: {len(ep['action'])} frames at {ep['fps']} fps, step {step}, a request every {every} "
        f"frames, instruction {instruction!r}"
    )
    chunks, heads = _requests(client, args, root, ep, videos, instruction, every, pong.get("image_size"))
    client.close()

    table = compare(chunks, ep["action"], fields, step)
    starts = dict(zip([n for n, _ in fields], np.cumsum([0] + [d for _, d in fields])))
    timing = gripper_timing(chunks, ep["action"], _gripper_starts(fields, starts, pong), step, every)
    _print_table(table, timing)

    report = {"episode": args.episode, "instruction": instruction, "step": step, "every": every, "requests": len(chunks),
              "checkpoint": info.get("checkpoint"), "fields": table, "grippers": timing}  # fmt: skip
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
        np.savez(out / "chunks.npz", **{f"t{t:06d}": c for t, c in chunks.items()})
        if args.camera and args.field:
            layout = (fields, state_fields, starts, cams)
            report["overlays"] = _write_overlays(out, args, info, ep, layout, chunks, heads, table, step)
            print(f"\noverlays: {report['overlays']}")
            (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(f"\nwrote {out}/report.json")
    return 0


def _server_layout(pong: dict, info: dict) -> tuple:
    """``(action fields, state fields, cameras, {camera: video key})`` as the server reports them."""
    fields = [(str(n), int(d)) for n, d in pong["layout"]["action_fields"]]
    state_fields = [(str(n), int(d)) for n, d in pong["layout"].get("state_fields") or []]
    cams = [c.removesuffix("_camera") for c in pong["cameras"]]
    videos = {
        c: ((info.get("embodiment") or {}).get("cameras") or {}).get(c, {}).get("video", f"observation.images.{c}")
        for c in cams
    }
    return fields, state_fields, cams, videos


def _gripper_starts(fields: list, starts: dict, pong: dict) -> dict:
    """The 1-D action fields that are grippers, and their dim."""
    return {
        n: int(starts[n])
        for n, d in fields
        if d == 1 and int(starts[n]) in set(pong["layout"].get("gripper_dims") or [])
    }


def _requests(
    client, args, root: Path, ep: dict, videos: dict, instruction: str, every: int, size
) -> tuple[dict, dict]:
    """One request every ``every`` frames from a reset: ``({frame: chunk}, {frame: {camera: image}})``."""
    from apexio.wire.policy import fit_image

    client.send({"type": "reset"})
    chunks, heads = {}, {}
    for t in range(0, len(ep["action"]), every):
        images = {c: decode(root, ep, videos[c], t) for c in videos}
        heads[t] = images
        sent = {f"{c}_camera": fit_image(im, *size) if args.client_resize and size else im for c, im in images.items()}
        reply = client.send(
            {
                "type": "obs",
                "instruction": instruction,
                "state": ep["state"][t].tolist(),
                "count": args.count,
                "images": sent,
            }
        )
        chunks[t] = np.asarray(reply["actions"], np.float64)
    return chunks, heads


def _row(r: dict) -> str:
    """One table line; a field that does not move has no meaningful ratio (its hold error is ~0)."""
    if not r["moves"]:
        return f"{r['field']:24s} {r['error']:9.4f} {r['hold']:9.4f} {'-':>6}  (still)"
    flag = "  ok" if r["ratio"] < 0.8 else "  <- not below 1"
    return f"{r['field']:24s} {r['error']:9.4f} {r['hold']:9.4f} {r['ratio']:6.2f}{flag}"


def _print_table(table: list, timing: dict) -> None:
    print(f"\n{'field':24s} {'error':>9} {'hold':>9} {'ratio':>6}")
    for r in table:
        print(_row(r))
    for name, events in timing.items():
        for e in events:
            print(
                f"{name}: recorded crosses to {e['to']} at frame {e['frame']}, predicted at {e['predicted']} "
                f"({e['steps_off']} steps off)"
            )


def _write_overlays(out: Path, args, info: dict, ep: dict, layout: tuple, chunks: dict, heads: dict, table: list,
                    step: int) -> str:  # fmt: skip
    """``overlay_<frame>.png``: each chunk's ``--field`` poses against the recorded ones, on its request's image.
    Returns how much of the paths fell inside the images (``render_action_overlay.view_summary``)."""
    import cv2
    from render_action_overlay import (
        NOW,
        draw_chunk,
        draw_ties,
        gripper_opening,
        in_view,
        legend,
        load_camera,
        palette,
        render,
        view_summary,
    )

    fields, state_fields, starts, cams = layout
    cam, name = load_camera(args.camera), args.camera_name or cams[0]
    sstart = dict(zip([n for n, _ in state_fields], np.cumsum([0] + [d for _, d in state_fields])))
    sdim, adim = dict(state_fields), dict(fields)
    grip = dict(s.split("=", 1) for s in args.gripper)
    inverted = set((info.get("embodiment") or {}).get("invert") or [])
    ratio = {r["field"]: r["ratio"] for r in table}
    shares = []

    for t, c in chunks.items():
        ks = np.minimum(t + step * (1 + np.arange(len(c))) - 1, len(ep["action"]) - 1)

        def paint(img, view, t=t, c=c, ks=ks):
            for f in args.field:
                a, n = int(starts[f]), min(9, adim[f])
                pred, rec = c[:, a : a + n], ep["action"][ks, a : a + n]
                g = grip.get(f)
                ga = int(starts[g]) if g else None
                p_open = gripper_opening(c[:, ga], g in inverted) if g else None
                r_open = gripper_opening(ep["action"][ks, ga], g in inverted) if g else None
                draw_chunk(img, view, rec, r_open, palette("recorded"), alpha=0.8, tube_m=0.0035,
                           ghost_alpha=(0.25, 0.45), min_px=120, drops=False)  # fmt: skip
                draw_ties(img, view, pred, rec)
                now = ep["state"][t, int(sstart[f]) : int(sstart[f]) + min(9, sdim[f])] if f in sstart else None
                draw_chunk(img, view, pred, p_open, palette("predicted"), now=now,
                           now_open=1.0 if p_open is None else float(p_open[0]))  # fmt: skip
            legend(
                img,
                view,
                [("predicted", palette("predicted")), ("recorded", palette("recorded")), ("hand now", NOW)],
                [f"frame {t}: " + ", ".join(f"{f} ratio {ratio[f]:.2f}" for f in args.field)],
            )

        frame = heads[t][name]
        cv2.imwrite(str(out / f"overlay_{t:06d}.png"), render(frame[:, :, ::-1], cam, paint))
        drawn = [r for f in args.field for r in c[:, int(starts[f]) : int(starts[f]) + 3]]
        drawn += [r for f in args.field for r in ep["action"][ks, int(starts[f]) : int(starts[f]) + 3]]
        shares.append(in_view(cam, frame.shape[1], frame.shape[0], drawn))
    return view_summary(shares)


if __name__ == "__main__":
    sys.exit(main())
