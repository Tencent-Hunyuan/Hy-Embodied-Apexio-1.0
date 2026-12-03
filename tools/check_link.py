"""What the network between two machines carries, and what one policy request costs end to end (docs/agent/deploy.md,
phases 1 and 5; "Which layer runs on which machine").

    python tools/check_link.py rtt HOST [--port 22] [--count 20]               TCP round trips (no root, no ICMP)
    python tools/check_link.py sink [--port 5201]                              on one machine: receive and discard
    python tools/check_link.py throughput HOST [--port 5201] [--seconds 5]     on the other: send as fast as it goes
    python tools/check_link.py bandwidth --cameras 3 --size 480x640 [--fit 192x256] [--rate 15]
    python tools/check_link.py policy HOST:PORT [--requests 20] [--size HxW] [--client-resize] [--count 15]
                                     [--replan 7] [--instruction TEXT]

``rtt`` times TCP connects (a closed port answers too: the refusal is one round trip). ``sink`` / ``throughput``:
the bytes one TCP stream moves per second, without iperf3. ``bandwidth``: what each hop needs at that rate, raw
(robot client -> control, Robot Protocol v2) and fitted (control -> apexio-peraction serve core, or a client that calls ``fit_image``).
``policy``: zero frames of ``--size`` (default: the handshake's ``image_size``) for every camera and a zero state,
``reset``, then timed requests; the first, with the server's warm-up, is not counted. Reported against the chunk's
duration (``count / control_fps``) and against ``replan / control_fps`` (parallel mode's budget). It also splits the
time: outside the server (network, the client's encode and decode), then the server's unpack, preprocess (decode,
resize per camera), policy (prefix, denoise, ...) and pack, when the server runs with ``APEXIO_PERACTION_TIMING=1`` (each
of its stages then synchronizes the GPU, so the total runs slightly above an untimed one). The server serves one
client: stop the robot client first.
"""

from __future__ import annotations

import argparse
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages" / "apexio")]


def _stats(ms: list) -> str:
    a = np.asarray(ms, np.float64)
    if len(a) == 0:
        return "no samples"
    return f"min {a.min():.1f}  median {np.median(a):.1f}  p90 {np.quantile(a, 0.9):.1f}  max {a.max():.1f} ms"


def rtt(host: str, port: int = 22, count: int = 20, timeout: float = 2.0) -> tuple[list, int]:
    """TCP connect times in ms, and how many timed out (lost or filtered)."""
    out, lost = [], 0
    for _ in range(count):
        t0 = time.perf_counter()
        try:
            socket.create_connection((host, port), timeout=timeout).close()
        except ConnectionRefusedError:
            pass  # the refusal came back: one round trip all the same
        except OSError:
            lost += 1
            continue
        out.append((time.perf_counter() - t0) * 1e3)
        time.sleep(0.05)
    return out, lost


def sink(port: int = 5201, host: str = "0.0.0.0", once: bool = False, ready=None) -> None:
    """Receive and discard; after each stream, send its byte count back (8 bytes) and print the rate."""
    with socket.create_server((host, port)) as srv:
        if ready is not None:
            ready.set()
        while True:
            conn, peer = srv.accept()
            with conn:
                n, t0 = 0, time.perf_counter()
                while chunk := conn.recv(1 << 20):
                    n += len(chunk)
                dt = time.perf_counter() - t0
                conn.sendall(struct.pack("!Q", n))
                print(
                    f"{peer[0]}: {n / 1e6:.1f} MB in {dt:.2f} s = {n / dt / 1e6:.1f} MB/s ({8 * n / dt / 1e6:.0f} Mbps)"
                )
            if once:
                return


def throughput(host: str, port: int = 5201, seconds: float = 5.0) -> float:
    """MB/s one TCP stream carried to a ``sink``, by the bytes the sink says it received."""
    buf = b"\0" * (1 << 20)
    with socket.create_connection((host, port), timeout=10) as conn:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            conn.sendall(buf)
        conn.shutdown(socket.SHUT_WR)
        got = struct.unpack("!Q", conn.recv(8))[0]
        return got / (time.perf_counter() - t0) / 1e6


def bandwidth(cameras: int, size: tuple, rate: float, fit: tuple | None = None) -> list:
    """``[(hop, MB per request, MB/s, Mbps)]`` for raw RGB frames of ``size`` (H, W) and, with ``fit``, fitted ones."""
    rows = []
    for label, (h, w) in [("raw frames (robot client -> control, or a client without fit_image)", size)] + (
        [("fitted frames (control -> apexio-peraction serve core, or a client with fit_image)", fit)] if fit else []
    ):
        mb = cameras * h * w * 3 / 1e6
        rows.append((label, mb, mb * rate, mb * rate * 8))
    return rows


def time_policy(
    url: str, requests: int = 20, size=None, client_resize: bool = False, count: int = 15, instruction: str = "test"
) -> dict:
    """Timed requests to a policy server: wall times, the server's own ``latency_ms`` and the payload size."""
    from apexio.wire.array_codec import packb
    from apexio.wire.policy import PolicyClient, fit_image

    client = PolicyClient(url)
    pong = client.handshake()
    image_size = pong.get("image_size")
    h, w = size or image_size or (480, 640)
    state_dim = int(pong["layout"]["state_dim"])
    frame = np.zeros((h, w, 3), np.uint8)
    if client_resize and image_size:
        frame = fit_image(frame, *image_size)
    obs = {
        "type": "obs",
        "instruction": instruction,
        "state": [0.0] * state_dim,
        "count": count,
        "images": {c: frame for c in pong.get("cameras") or ["head_camera"]},
    }
    client.send({"type": "reset"})
    wall, server, stages, timed, outside = [], [], {}, [], []
    for i in range(requests + 1):
        t0 = time.perf_counter()
        reply = client.send(obs)
        if i:  # the first request pays the warm-up
            wall.append((time.perf_counter() - t0) * 1e3)
            if reply.get("latency_ms") is not None:
                server.append(float(reply["latency_ms"]))
            timing = reply.get("timing")  # present when the server runs with APEXIO_PERACTION_TIMING=1
            if timing:
                for path, ms in timing["stages_ms"].items():
                    stages.setdefault(path, []).append(float(ms))
                timed.append(float(timing["server_ms"]))
                outside.append(wall[-1] - timed[-1])
    client.close()
    return {
        "wall_ms": wall,
        "server_ms": server,
        "stages_ms": stages,  # stage path -> ms per request; empty without APEXIO_PERACTION_TIMING=1 on the server
        "timed_server_ms": timed,  # the server's total, from the frame arriving to the reply packed
        "outside_ms": outside,  # wall time minus that: network and the client's own encode and decode
        "payload_mb": len(packb(obs)) / 1e6,
        "frame": (int(frame.shape[0]), int(frame.shape[1])),
        "control_fps": float(pong.get("control_fps") or 15.0),
        "cameras": len(obs["images"]),
    }


PIPELINE = ("unpack", "preprocess", "policy", "pack")  # the server's top-level stages, in the order they run


def breakdown(res: dict, depth: int = 3) -> list[str]:
    """Where one request's time goes, as printed lines: outside the server (network, the client's encode and decode),
    the server's total, its stages in running order down to ``depth`` levels, and the largest share. Without the
    server's stage timing only ``latency_ms`` (preprocess + policy) can be told from the rest."""
    wall = np.asarray(res["wall_ms"], np.float64)
    stages = res["stages_ms"]
    if not stages:
        lines = [
            "no per-stage timing in the replies: start `apexio-peraction serve core` with APEXIO_PERACTION_TIMING=1 to split the server"
        ]
        if len(res["server_ms"]) == len(wall):
            lines.append(
                f"  {'outside latency_ms (network, unpack, pack)':<50} {_stats((wall - res['server_ms']).tolist())}"
            )
        return [*lines, f"  {'latency_ms (preprocess + policy)':<50} {_stats(res['server_ms'])}"]

    def order(path: str) -> tuple:
        head = path.split("/")[0]
        return (PIPELINE.index(head) if head in PIPELINE else len(PIPELINE), path)

    lines = [
        f"  {'network + client encode / decode (wall - server)':<50} {_stats(res['outside_ms'])}",
        f"  {'server, from frame in to reply packed':<50} {_stats(res['timed_server_ms'])}",
    ]
    for path in sorted(stages, key=order):
        level = path.count("/")
        if level < depth:
            lines.append(f"  {'  ' * (level + 1) + path.rsplit('/', 1)[-1]:<50} {_stats(stages[path])}")
    share = {k: float(np.median(v)) for k, v in stages.items() if "/" not in k}
    share["network + client"] = float(np.median(res["outside_ms"]))
    biggest = max(share, key=lambda k: share[k])
    lines.append(f"largest share: {biggest}, {share[biggest]:.1f} ms of a median {np.median(wall):.1f} ms")
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n", maxsplit=1)[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rtt")
    r.add_argument("host")
    r.add_argument("--port", type=int, default=22)
    r.add_argument("--count", type=int, default=20)
    s = sub.add_parser("sink")
    s.add_argument("--port", type=int, default=5201)
    s.add_argument("--host", default="0.0.0.0", help="the interface to listen on (it is open while this runs)")
    t = sub.add_parser("throughput")
    t.add_argument("host")
    t.add_argument("--port", type=int, default=5201)
    t.add_argument("--seconds", type=float, default=5.0)
    n = sub.add_parser("bandwidth")
    n.add_argument("--cameras", type=int, required=True)
    n.add_argument("--size", required=True, help="HxW as streamed, e.g. 480x640")
    n.add_argument("--fit", help="HxW the model reads (the handshake's image_size), e.g. 192x256")
    n.add_argument("--rate", type=float, default=15.0)
    q = sub.add_parser("policy")
    q.add_argument("url", help="apexio-peraction serve core's host:port")
    q.add_argument("--requests", type=int, default=20)
    q.add_argument("--size", help="HxW of the frames sent (default: the handshake's image_size)")
    q.add_argument("--client-resize", action="store_true", help="fit the frames to image_size before sending")
    q.add_argument("--count", type=int, default=15)
    q.add_argument("--replan", type=int, help="actions run before the next request in parallel mode")
    q.add_argument("--instruction", default="test")
    args = p.parse_args(argv)

    def hw(v):
        return tuple(int(x) for x in v.lower().split("x"))

    if args.cmd == "rtt":
        ms, lost = rtt(args.host, args.port, args.count)
        print(f"{args.host}:{args.port} TCP round trip: {_stats(ms)}; {lost} of {args.count} lost")
    elif args.cmd == "sink":
        print(f"sink on :{args.port}; run `check_link.py throughput THIS_HOST --port {args.port}` on the other machine")
        sink(args.port, args.host)
    elif args.cmd == "throughput":
        mbs = throughput(args.host, args.port, args.seconds)
        print(f"to {args.host}: {mbs:.1f} MB/s ({8 * mbs:.0f} Mbps) over {args.seconds:.0f} s, one TCP stream")
    elif args.cmd == "bandwidth":
        fit = hw(args.fit) if args.fit else None
        for label, mb, mbs, mbps in bandwidth(args.cameras, hw(args.size), args.rate, fit):
            print(f"{label}: {mb:.2f} MB a request, {mbs:.1f} MB/s = {mbps:.0f} Mbps at {args.rate:g} Hz")
    else:
        res = time_policy(
            args.url,
            args.requests,
            hw(args.size) if args.size else None,
            args.client_resize,
            args.count,
            args.instruction,
        )
        chunk_ms = 1e3 * args.count / res["control_fps"]
        h, w = res["frame"]
        print(f"{res['cameras']} cameras at {w}x{h}, {res['payload_mb']:.2f} MB a request, {args.requests} requests")
        print(f"end to end: {_stats(res['wall_ms'])}")
        print(f"server:     {_stats(res['server_ms'])}")
        print("\n".join(breakdown(res)))
        print(
            f"a chunk of {args.count} lasts {chunk_ms:.0f} ms: the worst request "
            f"{'fits' if max(res['wall_ms']) < chunk_ms else 'does NOT fit'}"
        )
        if args.replan:
            budget = 1e3 * args.replan / res["control_fps"]
            print(
                f"replan {args.replan} leaves {budget:.0f} ms: p90 "
                f"{'fits' if np.quantile(res['wall_ms'], 0.9) < budget else 'does NOT fit'}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
