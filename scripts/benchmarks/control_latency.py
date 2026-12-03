"""Latency and memory load test of the control path (client -> control.infer -> policy -> client).

Measures the time of the ControlPipeline-wrapped call (synthetic 480x640x3 frames of two cameras + JPEG on the side
path) under different apexio.stream loads, against a baseline. The policy is a zero-time fake, so everything measured
is apexio's own overhead.
python scripts/benchmarks/control_latency.py [seconds_per_case=20] [hz=30] [case_prefix]
"""

import argparse
import gc
import os
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [ROOT + "/packages/apexio"]
import cv2

from apexio.control.pipeline import ControlPipeline
from apexio.stream import Stream
from apexio.stream.record import StreamRecorder
from apexio.stream.serialization import packb
from apexio.stream.transport import RemoteStream, StreamServer
from apexio.stream.types import ObsImage

SEC, HZ = 20.0, 30.0  # seconds per case, control rate; the command line sets them
H, W = 480, 640
CAMS, STATE_DIM, HORIZON = ("head", "wrist"), 4, 5


def rss_mb():
    with open("/proc/self/statm", encoding="utf-8") as f:
        return int(f.read().split()[1]) * 4096 / 1e6


def pct(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(len(a) * p))]


class NoopPolicy:
    """A zero-time fake policy: it only returns a chunk."""

    def __call__(self, op, payload):
        if op == "predict":
            last = payload["history"][-1]
            base = np.asarray(last["state"], np.float32)
            return {
                "chunk": {
                    "actions": [{"raw_action": (base + i).tolist()} for i in range(HORIZON)],
                    "start_step": int(last["step"]),
                    "diagnostics": {},
                    "metadata": {},
                }
            }
        return {"ok": True}


rng = np.random.default_rng(0)
FRAMES = [rng.integers(0, 255, (H, W, 3), dtype=np.uint8) for _ in range(6)]
# a smooth image keeps the JPEG size realistic (~60 KB)
for i, f in enumerate(FRAMES):
    FRAMES[i] = cv2.GaussianBlur(f, (0, 0), 8) + (i * 7)
STATES = [rng.normal(size=STATE_DIM).astype(np.float32).tolist() for _ in range(12)]


def images(i):
    return {c: FRAMES[(i + k) % 6] for k, c in enumerate(CAMS)}


def request(i, n=3):
    """The predict request whose head is control step i: history carries n frames (steps strictly increasing, as a real
    client sends them), only the head frame has images."""
    steps = range(i - n + 1, i + 1)
    return {
        "request_id": "b",
        "history": [
            {
                "step": s,
                "state": STATES[i % 12],
                "timestamp_ns": 10**18 + s * int(1e9 / 15),
                "images": images(i) if s == i else {},
            }
            for s in steps
        ],
    }


def build(stream):
    # this script's tap (inline / thread) writes the images; the service's own ImageTap must be off, otherwise
    # obs.image.* has two writers, the interleaved steps look like session resets and the window keeps being cleared
    # (Recorder / ws readers see many gaps)
    return ControlPipeline(stream, image_tap=False).wrap_transport_handler(NoopPolicy())


def control_loop(handler, stream, seconds, hz, tap=None, paced=True):
    """tap: 'inline' JPEG-encodes and puts on the control thread; 'thread' hands it to a side thread; None writes no
    images."""
    lat, late = [], []
    q = []
    stop = threading.Event()
    if tap == "thread":

        def worker():
            while not stop.is_set() or q:
                if not q:
                    time.sleep(0.001)
                    continue
                i, imgs = q.pop(0)
                for c, im in imgs.items():
                    stream.put(f"obs.image.{c}", i, ObsImage(c, cv2.imencode(".jpg", im)[1].tobytes()))

        th = threading.Thread(target=worker, daemon=True)
        th.start()
    # Warmup and soak chunks belong to one session: never reset their step.
    period = 1 / hz
    t_next = time.perf_counter()
    i = getattr(handler, "next_step", 2)
    end = t_next + seconds
    while time.perf_counter() < end:
        now = time.perf_counter()
        if paced:
            if now < t_next:
                time.sleep(t_next - now)
            late.append(time.perf_counter() - t_next)
        a = time.perf_counter()
        handler("predict", request(i))
        if tap == "inline":
            for c, im in images(i).items():
                stream.put(f"obs.image.{c}", i, ObsImage(c, cv2.imencode(".jpg", im)[1].tobytes()))
        elif tap == "thread":
            q.append((i, images(i)))
            if len(q) > 8:
                q.pop(0)
        lat.append(time.perf_counter() - a)
        t_next += period
        i += 1
    handler.next_step = i
    stop.set()
    if tap == "thread":
        th.join(2.0)  # without the join it may still be inside cv2 when the interpreter exits -> C++ terminate
    return lat, late


def report(name, lat, late, extra=""):
    ms = [x * 1e3 for x in lat]
    print(
        f"{name:34s} n={len(ms):5d} p50={pct(ms, 0.5):6.2f} p99={pct(ms, 0.99):6.2f} p99.9={pct(ms, 0.999):6.2f} "
        f"max={max(ms):6.2f} ms"
        f" | wake-late p99={pct(late, 0.99) * 1e3:5.2f}ms {extra}",
        flush=True,
    )


# ---------------------------------------------------------------- interfering load
def load_cognition_sys2_readers(stream, stop, n=2):
    """Simulates trigger / cognition_sys2: pulls the latest frames + JPEG decode (cv2 releases the GIL)."""

    def run():
        cur = stream.channel("obs.image.head").cursor("start")
        while not stop.is_set():
            items = cur.wait(0.02)
            if items:
                cv2.imdecode(np.frombuffer(items[-1].value.jpeg, np.uint8), 1)
                stream.channel("obs.state").slice_steps(0, 10**9)

    return [threading.Thread(target=run, daemon=True) for _ in range(n)]


def cases():
    yield "A baseline (obs.state only)", {"tap": None}
    yield "B +images inline JPEG", {"tap": "inline"}
    yield "C +images thread JPEG", {"tap": "thread"}
    yield "D C+Recorder", {"tap": "thread", "rec": True}
    yield "E D+ws server + 2 remote(1 slow)", {"tap": "thread", "rec": True, "ws": True}
    yield "F E+cognition_sys2 readers(decode)", {"tap": "thread", "rec": True, "ws": True, "cognition_sys2": True}
    yield "G C+relay hub process(rec + 2 remote)", {"tap": "thread", "relay": True}


def _hub_process(upstream_port, ready, rec_dir):
    """apexio hub in its own process: mirrors control's stream, records, serves the remotes."""
    from apexio.hub.config import HubConfig, RecordingConfig
    from apexio.hub.server import StreamHub

    hub = StreamHub(
        f"ws://127.0.0.1:{upstream_port}",
        HubConfig(port=0, recording=RecordingConfig(dir=rec_dir, image_long_side=0)),
    ).start()
    ready.put(hub.port)
    threading.Event().wait()


def run_case(name, cfg):
    gc.collect()
    stream = Stream(realtime_window_s=15.0)
    handler = build(stream)
    stop = threading.Event()
    extras = []
    tmp = tempfile.mkdtemp()
    rec = StreamRecorder(stream, tmp + "/s").start() if cfg.get("rec") else None
    srv = remotes = hub = None
    if cfg.get("ws") or cfg.get("relay"):
        srv = StreamServer(stream).start()
        port = srv.port
        if cfg.get("relay"):
            import multiprocessing

            ctx = multiprocessing.get_context("spawn")
            ready = ctx.Queue()
            hub = ctx.Process(target=_hub_process, args=(srv.port, ready, tmp + "/s"), daemon=True)
            hub.start()
            port = ready.get(timeout=60)
        from apexio.wire._websocket import open_connection

        fast = RemoteStream(f"ws://127.0.0.1:{port}", subscribe=["obs.*"])
        # An actual non-reading socket exercises backpressure without touching
        # RemoteStream's private lifecycle fields.
        dead = open_connection(f"ws://127.0.0.1:{port}", max_size=None)
        dead.send(packb({"op": "sub", "id": 1, "patterns": ["obs.*"], "since": "start"}))
        remotes = [fast, dead]
    if cfg.get("cognition_sys2"):
        ths = load_cognition_sys2_readers(stream, stop)
        for t in ths:
            t.start()
        extras += ths
    # warm-up
    control_loop(handler, stream, 1.0, HZ, cfg.get("tap"))
    r0 = rss_mb()
    lat, late = control_loop(handler, stream, SEC, HZ, cfg.get("tap"))
    r1 = rss_mb()
    stop.set()
    for t in extras:
        t.join(2.0)
    gaps = ""
    if rec:
        rec.stop()
        gaps = f"rec_gaps={rec.gaps}"
    if remotes:
        gaps += f" ws_gaps={remotes[0].gaps}"
        for r in remotes:
            try:
                r.close()
            except Exception:
                pass
        if hub is not None:
            hub.terminate()
            hub.join(5)
        srv.stop()
    report(name, lat, late, f"rssΔ={r1 - r0:+.1f}MB {gaps}")
    return lat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("seconds", nargs="?", type=float, default=SEC, help="seconds per case (default %(default)s)")
    parser.add_argument("hz", nargs="?", type=float, default=HZ, help="control rate in Hz (default %(default)s)")
    parser.add_argument("case_prefix", nargs="?", help="run only the cases whose name starts with this")
    args = parser.parse_args()
    SEC, HZ = args.seconds, args.hz
    print(f"cores={os.cpu_count()} {W}x{H} x{len(CAMS)} cams, {HZ}Hz, {SEC}s/case")
    for name, cfg in cases():
        if args.case_prefix and not name.startswith(args.case_prefix):
            continue
        run_case(name, cfg)
