"""G2: PerAction numerics on a fixed input, against a reference recorded earlier (GPU, not part of the CPU suite).

    python scripts/benchmarks/verify_parity.py CKPT_DIR OUT.npz [--reference REF.npz] [--client-resize]

Three requests (steps 0 / 15 / 30) on seeded random frames and states, prompt "move to sink", 15 actions each with
aux and the deferred Stage 2 consequence prediction. Two runs of one implementation are bit-identical on one GPU, so
the check is exact equality. ``--client-resize`` sends the frames already fitted to the handshake's ``image_size``, as
``apexio control`` does: the outputs must not change.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "packages" / "apexio-peraction"), str(ROOT / "packages" / "apexio")]
CAMS = {"head": "head_camera", "left_wrist": "left_wrist_camera", "right_wrist": "right_wrist_camera"}
SHAPES = {"head": (400, 640, 3), "left_wrist": (528, 640, 3), "right_wrist": (528, 640, 3)}


def run(checkpoint_dir: str, client_resize: bool = False) -> dict:
    import torch

    from apexio.wire.policy import fit_image
    from apexio_peraction.cli.main import build_parser
    from apexio_peraction.serve.core import build_server_from_config, resolve_serve_config

    name = next(p.name for p in sorted(Path(checkpoint_dir).glob("checkpoint_step_*.safetensors")))
    args = build_parser().parse_args(
        [
            "serve",
            "core",
            "--checkpoint-dir",
            checkpoint_dir,
            "--checkpoint-file",
            name,
            "--compile-enabled=false",
            "--num-denoise-steps=4",
        ]
    )
    cfg, checkpoint_dir = resolve_serve_config(args)
    t0 = time.time()
    server = build_server_from_config(
        cfg=cfg, checkpoint_dir=checkpoint_dir, device="cuda:0", checkpoint_file=args.checkpoint_file
    )
    print(f"loaded in {time.time() - t0:.1f} s", flush=True)
    size = server.handshake()["image_size"]
    rng, out = np.random.default_rng(0), {}
    for k, tag in enumerate((0, 15, 30)):
        images = {CAMS[c]: rng.integers(0, 255, s, dtype=np.uint8) for c, s in SHAPES.items()}
        if client_resize:
            images = {c: fit_image(im, *size) for c, im in images.items()}
        state = rng.uniform(-1, 1, 56).astype(np.float32)
        state[[39, 40]] = rng.uniform(0, 1, 2)
        if k == 0:
            server.reset()
        torch.manual_seed(1234 + k)
        np.random.seed(1234 + k)
        reply = server.predict(
            {
                "type": "obs",
                "images": images,
                "instruction": "move to sink",
                "state": state.tolist(),
                "count": 15,
                "aux": {"tag": tag, "prediction": True},
            }
        )
        out[f"r{k}_actions"] = np.asarray(reply["actions"], np.float32)
        aux = reply.get("aux") or {}
        for name in ("state", "vision_realized", "vision_intent"):
            if name in aux:
                out[f"r{k}_aux_{name}"] = np.asarray(aux[name])
        if aux.get("progress") is not None:
            out[f"r{k}_aux_progress"] = np.asarray(aux["progress"], np.float32)
        for name in ("state", "vision"):
            if name in (reply.get("aux_prediction") or {}):
                out[f"r{k}_prediction_{name}"] = np.asarray(reply["aux_prediction"][name])
        torch.manual_seed(999 + k)
        server.run_deferred_prediction()
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    p.add_argument("checkpoint_dir")
    p.add_argument("out")
    p.add_argument("--reference", default=None)
    p.add_argument("--client-resize", action="store_true")
    a = p.parse_args(argv)
    out = run(a.checkpoint_dir, a.client_resize)
    np.savez(a.out, **out)
    if not a.reference:
        return 0
    ref = np.load(a.reference)
    if sorted(ref.files) != sorted(out):
        print("G2 FAIL: different outputs", sorted(set(ref.files) ^ set(out)))
        return 1
    worst = max(float(np.abs(ref[k].astype(np.float64) - v.astype(np.float64)).max()) for k, v in out.items())
    print("G2", "bit-exact" if worst == 0 else f"FAIL max|diff| = {worst:.3g}", f"({len(out)} arrays)")
    return 0 if worst == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
