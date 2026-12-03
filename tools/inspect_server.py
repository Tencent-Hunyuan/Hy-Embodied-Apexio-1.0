"""What a running ``apexio-peraction serve core`` (or ``apexio control``'s ``health_port``) says it serves, ``GET /info``, in the
form the agent guides ask for (docs/protocols/policy.md, "Server info").

    python tools/inspect_server.py HOST:PORT                           the checkpoint, inference, embodiment, data
    python tools/inspect_server.py HOST:PORT --instructions             every training instruction: episodes, repr
    python tools/inspect_server.py HOST:PORT --grippers                 the data's grasps per gripper and instruction
    python tools/inspect_server.py HOST:PORT --frames DIR               save the demonstrations' first frames
    python tools/inspect_server.py HOST:PORT --check-instruction TEXT   byte for byte against the training ones
    python tools/inspect_server.py HOST:PORT --check-state STATE.json   {field: [values]} in the data's units
    python tools/inspect_server.py HOST:PORT --json                     the raw JSON

``--check-instruction`` names every non-ASCII character (a non-breaking hyphen U+2011, curly quotes, full-width
spaces) and the closest training text. ``--check-state``: per field, dims outside the data's range or the
demonstrations' start poses, and z-scores against the run's normalization (fields in ``invert`` turned first; those
in ``flip_rotation`` and ``masked_state`` are not scored).
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages" / "apexio")]


def summary(info: dict) -> str:
    lines = []
    if info.get("server") == "apexio control":
        pol = info.get("policy") or {}
        lines += [
            f"apexio control, embodiment {info.get('wire', {}).get('embodiment')}, ports {info.get('ports')}",
            f"policy server {pol.get('url')} (its /info: {pol.get('info')}), {pol.get('actions_per_chunk')} actions "
            "per chunk "
            f"at {pol.get('control_fps')} Hz",
        ]
        grip = info.get("layout") or {}
        lines.append(
            f"grippers: state {grip.get('gripper_state')} action {grip.get('gripper_action')}, robot units open "
            f"{grip.get('gripper_open')} closed {grip.get('gripper_closed')}"
        )
        return "\n".join(lines)
    ck, inf, emb, data = (info.get(k) or {} for k in ("checkpoint", "inference", "embodiment", "data"))
    hs = info.get("handshake") or {}
    lines.append(f"{info.get('server')}: run {ck.get('run')}, {ck.get('file')} (step {ck.get('step')})")
    lines.append(
        f"inference: num_denoise_steps {inf.get('num_denoise_steps')}, compile {inf.get('compile')}, chunk {inf.get('chunk')}, "
        f"control_fps {hs.get('control_fps')}, image_size {hs.get('image_size')}, cameras {hs.get('cameras')}"
    )
    if emb:
        lines.append(f"embodiment {emb.get('name')}: grippers {emb.get('grippers')}, invert {emb.get('invert')}, "
                     f"relative {emb.get('relative')}, flip_rotation {emb.get('flip_rotation')}")  # fmt: skip
        lines.append("  state:  " + ", ".join(f"{n}[{d}] {k}" for n, d, k in emb.get("state") or []))
        lines.append("  action: " + ", ".join(f"{n}[{d}] {k}" for n, d, k in emb.get("action") or []))
    if not data:
        lines.append(
            "data: none (a run trained before deploy_info: `apexio-peraction data export-deploy-info` on the training host)"
        )
        return "\n".join(lines)
    ins = data.get("instructions") or []
    lines.append(
        f"data: {data.get('dataset')}, {data.get('episodes')} episodes, {data.get('fps')} fps, step {data.get('step')} "
        f"({data.get('target_fps')} Hz), {len(ins)} instructions, {len(data.get('frames') or [])} frames"
    )
    lines.append(f"  video sizes (H, W): {data.get('video_size')}")
    leads = data.get("action_lead_s")
    if leads is None:
        lines.append(
            "  action lead: not reported (deploy_info before it: `apexio-peraction data export-deploy-info` on the training host)"
        )
    else:
        lines.append(f"  action lead over the measured state, s (0: the next state; > 0: a command): {leads}")
    if data.get("gripper_grasps") is None:
        lines.append("  gripper grasps: not reported (deploy_info before it; --grippers)")
    for name, q in (data.get("action_step_q999") or {}).items():
        lines.append(f"  per-step q99.9 {name}: {np.round(q, 4).tolist()}")
    for d in ins[:5]:
        lines.append(f"  {d['episodes']:5d} episodes  {d['text']!r}")
    if len(ins) > 5:
        lines.append(f"  ... {len(ins) - 5} more (--instructions)")
    return "\n".join(lines)


def grippers(info: dict) -> str:
    """The data's grasps per gripper and instruction (``data.gripper_grasps``), in closedness: 0 open, 1 closed."""
    table = (info.get("data") or {}).get("gripper_grasps")
    if table is None:
        return ("gripper grasps: not reported: a deploy_info.json from before them; `apexio-peraction data export-deploy-info` on the "
                "training host, then restart the server")  # fmt: skip
    lines = ["gripper grasps, closedness 0 open .. 1 closed: hold (min / median / max) and its std, closing and "
             "opening 10-90 %, each hand's mm/s meanwhile"]  # fmt: skip
    for gripper, per in table.items():
        lines.append(f"{gripper}:")
        for text, g in per.items():
            if not g.get("grasps"):
                lines.append(f"  {text!r}: {g['episodes']} episodes, no grasp")
                continue
            h, sp = g["hold"], g["hand_mm_s"]
            lines.append(
                f"  {text!r}: {g['episodes']} episodes, {g['grasps']} grasps; hold {h['min']} / {h['median']} / "
                f"{h['max']} (std {g['hold_std']}); close {g['close_s']} s, hand {sp['close']}; open {g['open_s']} s, "
                f"hand {sp['open']}"
            )
    return "\n".join(lines)


def check_instruction(text: str, info: dict) -> list:
    """Problems of ``text`` as a prompt: not a training text byte for byte, non-ASCII characters; [] when it is one."""
    known = [d["text"] for d in ((info.get("data") or {}).get("instructions") or [])]
    if text in known:
        return []
    out = [f"{text!r} is not one of the {len(known)} training instructions byte for byte"]
    for i, ch in enumerate(text):
        if ord(ch) > 127:
            out.append(f"  position {i}: {ch!r} U+{ord(ch):04X} {unicodedata.name(ch, '?')}")
    close = difflib.get_close_matches(text, known, n=1, cutoff=0.5)
    if close:
        diff = "".join(f"[{op[0]}{op[2:]}]" if op[0] in "+-" else op[2:] for op in difflib.ndiff(close[0], text))
        out.append(f"  closest: {close[0]!r}; characters [-removed +added]: {diff}")
    return out


def check_state(state: dict, info: dict) -> list:
    """Per field: dims outside the data's range / start poses, and |z| > 3 against the run's normalization."""
    data, emb, norm = (info.get(k) or {} for k in ("data", "embodiment", "normalization"))
    out = []
    for name, values in state.items():
        v = np.asarray(values, np.float64).reshape(-1)
        for key, what in (("state_range", "the data's range"), ("start_state", "the demonstrations' start poses")):
            rng = (data.get(key) or {}).get(name)
            if not rng or len(rng["min"]) != len(v):
                continue
            lo, hi = np.asarray(rng["min"]), np.asarray(rng["max"])
            pad = 0.1 * (hi - lo) + 1e-6
            bad = np.flatnonzero((v < lo - pad) | (v > hi + pad))
            if len(bad):
                out.append(f"{name} dims {bad.tolist()} = {np.round(v[bad], 4).tolist()} outside {what} "
                           f"[{np.round(lo[bad], 4).tolist()}, {np.round(hi[bad], 4).tolist()}]")  # fmt: skip
        stats = (norm.get("state") or {}).get(name)
        if stats and name not in (emb.get("flip_rotation") or []) and name not in (emb.get("masked_state") or []):
            x = 1.0 - v if name in (emb.get("invert") or []) else v
            z = (x - np.asarray(stats["mean"])) / np.asarray(stats["std"])
            big = np.flatnonzero(np.abs(z) > 3)
            if len(big):
                out.append(f"{name} dims {big.tolist()}: z = {np.round(z[big], 1).tolist()} (|z| > 3)")
    return out


def main(argv=None) -> int:
    from apexio.wire.policy import fetch_info

    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n", maxsplit=1)[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("server", help="host:port of apexio-peraction serve core, or of control's health_port")
    p.add_argument("--instructions", action="store_true")
    p.add_argument("--grippers", action="store_true", help="the data's grasps per gripper and instruction")
    p.add_argument("--frames", help="a directory to save the demonstrations' first frames into")
    p.add_argument("--check-instruction")
    p.add_argument("--check-state", help="a JSON file {field: [values]} in the data's units")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    info = fetch_info(args.server)
    if info is None:
        print(f"{args.server} has no GET /info (another policy server, or an older apexio-peraction serve core)")
        return 1
    status = 0
    if args.json:
        print(json.dumps(info, indent=1, ensure_ascii=False))
    elif args.instructions:
        for d in (info.get("data") or {}).get("instructions") or []:
            print(f"{d['episodes']:5d}  {d['text']!r}")
    elif args.grippers:
        print(grippers(info))
    elif args.check_instruction is not None:
        problems = check_instruction(args.check_instruction, info)
        print("\n".join(problems) or f"{args.check_instruction!r}: a training instruction, byte for byte")
        status = 1 if problems else 0
    elif args.check_state:
        problems = check_state(json.loads(Path(args.check_state).read_text(encoding="utf-8")), info)
        print("\n".join(problems) or "every field inside the data's range and start poses, |z| <= 3")
        status = 1 if problems else 0
    else:
        print(summary(info))
    if args.frames:
        out = Path(args.frames)
        out.mkdir(parents=True, exist_ok=True)
        host = args.server.removeprefix("http://").removeprefix("ws://")
        for f in (info.get("data") or {}).get("frames") or []:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://{host}{f['url']}", timeout=10) as reply:
                (out / f["file"]).write_bytes(reply.read())
            print(f"{out / f['file']}: episode {f['episode']}, {f['camera']}, {f['instruction']!r}")
    return status


if __name__ == "__main__":
    sys.exit(main())
