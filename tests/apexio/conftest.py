import contextlib
import io
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apexio.control.applier import CommandApplier
from apexio.control.config import ControlConfig
from apexio.control.pipeline import ControlPipeline
from apexio.stream import (
    Event,
    GoalRecord,
    LaneRecord,
    ObsImage,
    ObsState,
    PolicyOutput,
    StateSequence,
    Stream,
    VisionFeature,
)

PACKAGE = Path(__file__).resolve().parents[2] / "packages" / "apexio"
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(PACKAGE), os.environ.get("PYTHONPATH")])
)  # subprocess tests
G2_PROFILE = Path(__file__).resolve().parents[2] / "examples" / "robots" / "agibot_g2" / "profile.yaml"


G2_LAYOUT = ControlConfig.from_profile(str(G2_PROFILE)).layout
G2_STATE_DIM = G2_LAYOUT.state_dim
G2_BODY = {
    "gripper_dims": G2_LAYOUT.gripper_action,
    "state_gripper_dims": G2_LAYOUT.gripper_state,
    "state_fields": [f[:2] for f in G2_LAYOUT.state_fields],
    "action_fields": [f[:2] for f in G2_LAYOUT.model_action_fields],
    "cameras": [c.policy_name for c in G2_LAYOUT.cameras],
}  # what a G2 checkpoint reports


def g2_codec(horizon):
    """ActionCodec of the G2 layout in the demo profile (56-D state, 35-D wire action)."""
    from apexio.control.action_codec import ActionCodec

    return ActionCodec.from_schemas(G2_LAYOUT.state_fields, G2_LAYOUT.action_schema(), horizon=horizon)


def pack_f16(a):
    return np.asarray(a, dtype=np.float16)


def fake_policy_server(port):
    """A scripted PerAction server for the G2 layout on ``port``: handshake, ``reset_ack``, zero actions with aux."""
    import threading

    import websockets.sync.server

    from apexio.wire.array_codec import packb, unpackb
    from apexio.wire.policy import handshake_payload

    def handler(conn):
        for raw in conn:
            msg = unpackb(raw)
            if msg["type"] == "ping":
                conn.send(
                    packb(
                        {
                            "type": "pong",
                            **handshake_payload(
                                capabilities=["progress", "state", "vision_realized", "vision_intent"],
                                action_dim=32,
                                state_dim=G2_STATE_DIM,
                                **G2_BODY,
                                image_size=(192, 256),
                            ),
                        }
                    )
                )
                continue
            if msg["type"] != "obs":
                conn.send(packb({"type": "reset_ack"}))
                continue
            assert all(im.shape == (192, 256, 3) for im in msg["images"].values())
            conn.send(
                packb(
                    {
                        "type": "action",
                        "actions": [[0.0] * 32] * msg["count"],
                        "aux": {
                            "tag": msg["aux"]["tag"],
                            "progress": 0.5,
                            "state": pack_f16(np.zeros(G2_STATE_DIM)),
                            "field_ids": [0, 1],
                            "vision_realized": pack_f16(np.ones((2, 4))),
                            "vision_intent": pack_f16(np.ones((2, 4))),
                        },
                    }
                )
            )

    server = websockets.sync.server.serve(handler, "127.0.0.1", port, compression=None, max_size=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def make_jpeg(tag: int, size=(32, 24)) -> bytes:
    from PIL import Image

    arr = np.full((size[1], size[0], 3), tag % 256, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def fill_stream(
    n=300, *, cams=("head", "wrist"), dim=4, dt_ns=66_666_667, t0=1_000_000_000_000, stream=None, with_cb=True
):
    """Synthetic observations for step=0..n-1 at 15 Hz: state[j] = step * (j + 1); the image changes with the step."""
    s = stream or Stream(realtime_window_s=None)
    for step in range(n):
        t = t0 + step * dt_ns
        s.put(
            "obs.state",
            step,
            ObsState(state=np.array([step * (j + 1) for j in range(dim)], dtype=np.float32)),
            timestamp_ns=t,
        )
        for cam in cams:
            s.put(
                f"obs.image.{cam}", step, ObsImage(camera=cam, jpeg=make_jpeg(step), shape=(24, 32, 3)), timestamp_ns=t
            )
        if with_cb and step % 20 == 0:
            s.put(
                "policy.output",
                step,
                PolicyOutput(request_step=step, goal_id="g", goal_epoch=1, progress=step / n),
                timestamp_ns=t,
            )
    return s


@pytest.fixture
def stream():
    return fill_stream()


@pytest.fixture
def env():
    """control (a fake PerAction + 3-D arm hold / prepare lanes) + applier."""
    stream = Stream(realtime_window_s=None)
    pipeline = ControlPipeline(stream, image_tap=False)
    calls = []

    def handler(op, payload):
        calls.append((op, payload))
        return {"ok": True}

    pipeline.wrap_transport_handler(handler)
    pipeline.configure(
        SimpleNamespace(action_schema=[{"name": "arm", "start": 0, "end": 3}], policy_action_horizon=2),
        state_fields=[{"name": "arm", "dim": 3, "kind": "eef_pose"}],
    )
    applier = CommandApplier(pipeline)
    yield SimpleNamespace(s=stream, pipeline=pipeline, service=pipeline, applier=applier, calls=calls)
    applier.stop()
    pipeline.close()


def input_event(s, text="clean", **payload):
    s.put("system.event", 0, Event(str(time.monotonic_ns()), "user_input", 0, text=text, payload=payload))


def goal(s, epoch=1):
    s.put("control.goal", 0, GoalRecord(epoch, "g", "clean"))
    s.put("control.lane", 0, LaneRecord("policy"))


def surprise(s, epoch=1, step=1):
    s.put(
        "policy.output",
        step,
        PolicyOutput(step, "g", epoch, predicted_state=StateSequence((step + 1,), np.zeros((1, 2)))),
    )
    s.put(
        "policy.output",
        step + 1,
        PolicyOutput(step + 1, "g", epoch, realized_state=StateSequence((step + 1,), np.full((1, 2), 10.0))),
    )


def vision(s, step, delta):
    """A predicted / realized head feature pair whose worst patch gives vision_error = delta (1 - cos)."""
    c = 1 - delta
    s.put(
        "policy.vision",
        step,
        VisionFeature("pred", "all", step - 9, step - 9, np.array([[1.0, 0], [1, 0]]), np.arange(2)),
    )
    s.put(
        "policy.vision",
        step,
        VisionFeature("realized", "all", step, step, np.array([[1.0, 0], [c, np.sqrt(1 - c * c)]]), np.arange(2)),
    )


def quiet(s, engine):
    """Quiet observation (vision_error 0) until the trigger has its baseline."""
    from apexio.trigger.engine import BASELINE_MIN

    for step in range(1, BASELINE_MIN + 1):
        vision(s, step, 0.0)
    engine.step()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def control_and_hub(policy_port, tmp_path, *overrides, ready_s=30):
    ports = SimpleNamespace(
        wire=free_port(), health=free_port(), upstream=free_port(), hub=free_port(), record_dir=tmp_path / "rec"
    )
    shared = [f"control.stream_port={ports.upstream}", f"hub.port={ports.hub}"]
    procs = []

    def run(component, *args, **env):
        out = open(tmp_path / f"{component}.log", "wb")
        procs.append(
            subprocess.Popen(
                [sys.executable, "-m", "apexio.cli", component, "--profile", str(G2_PROFILE), *shared, *args],
                cwd=PACKAGE.parents[1],
                stdout=out,
                stderr=subprocess.STDOUT,
                env={**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", **env},
            )
        )
        out.close()
        return procs[-1]

    ports.run = run
    run("hub", f"hub.recording.dir={ports.record_dir}")
    control = run(
        "control",
        f"control.policy.url=127.0.0.1:{policy_port}",
        "control.host=127.0.0.1",
        f"control.port={ports.wire}",
        f"control.health_port={ports.health}",
        f"control.log_dir={tmp_path / 'log'}",
        *overrides,
    )
    try:
        deadline = time.monotonic() + ready_s
        while True:
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{ports.health}/readyz", timeout=1).status == 200:
                    break
            except OSError:
                pass
            assert control.poll() is None, (tmp_path / "control.log").read_text()
            assert time.monotonic() < deadline, "control did not become ready"
            time.sleep(0.2)
        yield ports
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(10)


def hub_stream(port, subscribe, hub=None):
    from apexio.stream.transport import RemoteStream

    deadline = time.monotonic() + 10
    while True:
        try:
            return RemoteStream(f"ws://127.0.0.1:{port}", subscribe=subscribe, since="start", reconnect=False)
        except OSError:
            assert time.monotonic() < deadline, "the hub did not come up"
            time.sleep(0.2)
