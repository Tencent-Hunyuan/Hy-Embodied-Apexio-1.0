"""A mock body without a robot, for trying an external Cognition-Sys2 on the Cognition-Sys2 gateway.

    python tools/run_mock_body.py [--port 9300] [--auto] [--image FILE]

Reads ``APEXIO_COGNITION_SYS2_GATEWAY_TOKEN`` if set.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import threading
import time
import uuid
from types import SimpleNamespace

import numpy as np

from apexio.cognition_sys2.gateway import DecisionAuditLedger, GatewayDecider, build_gateway_prompt
from apexio.cognition_sys2.supervisor import CognitionSys2Supervisor
from apexio.control.applier import CommandApplier
from apexio.control.pipeline import ControlPipeline
from apexio.stream import Command, Event, ObsImage, ObsState, Stream

SKILLS = {
    "wipe_stains": "wipe the stains next to the sink",
    "navigate_to_home_position": "go back to the home position",
}
DESCRIPTIONS = {
    "wipe_stains": "The counter next to the sink has stains: wipe them with the cloth. Skip if it is clean.",
    "navigate_to_home_position": "When the counter is done, go back to the home position, then idle.",
}


def jpeg(shade):
    try:
        from PIL import Image
    except ImportError:
        return None
    buf = io.BytesIO()
    Image.fromarray(np.full((48, 64, 3), shade % 256, dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def scene(path):
    """``(jpeg, (h, w, 3))`` of the picture at ``path``, the head camera's frame."""
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    return buf.getvalue(), (rgb.height, rgb.width, 3)


def _echo(name: str, v, started: dict) -> None:
    if name == "system.event" and v.kind == "say":
        print("say:", v.text, flush=True)
    elif name == "control.command":
        print(f"command: {v.issuer} {v.kind} {dict(v.args)}", flush=True)
    elif name == "control.report":
        print(f"report: {v.status} {v.detail}", flush=True)
    elif name == "control.goal":
        print(f"goal: epoch={v.epoch} text={v.text!r}", flush=True)
        if v.text:
            started[v.epoch] = time.monotonic()


def _candidate_due(stream, started: dict, offered: set):
    goal, lane = stream.latest("control.goal"), stream.latest("control.lane")
    epoch = goal.value.epoch if goal and goal.value.text else None
    if (
        epoch in started
        and epoch not in offered
        and lane
        and lane.value.source == "policy"
        and time.monotonic() - started[epoch] > 3
    ):
        return epoch
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9300)
    p.add_argument("--token-env", default="APEXIO_COGNITION_SYS2_GATEWAY_TOKEN")
    p.add_argument("--decision-timeout-s", type=float, default=120.0)
    p.add_argument("--ledger-dir", default="")
    p.add_argument("--auto", action="store_true", help="instruct once, raise a completion candidate in every sub-task")
    p.add_argument("--instruction", default="wipe the counter next to the sink, then go back to the home position")
    p.add_argument("--image", default="", help="a picture of the scene as the head camera (default: flat grey)")
    args = p.parse_args(argv)
    head = scene(args.image) if args.image else None
    token = os.environ.get(args.token_env)

    stream = Stream(realtime_window_s=60)
    pipeline = ControlPipeline(stream, image_tap=False)
    pipeline.wrap_transport_handler(lambda op, payload: {"ok": True})
    pipeline.configure(
        SimpleNamespace(action_schema=[{"name": "arm", "start": 0, "end": 3}], policy_action_horizon=2),
        state_fields=[{"name": "arm", "dim": 3, "kind": "eef_pose"}],
    )
    applier = CommandApplier(pipeline).start()
    stream.put("meta.session", 0, {"id": "demo-" + uuid.uuid4().hex[:6]})
    stream.put("meta.skills.instructions", 0, SKILLS)
    stream.put("meta.skills.descriptions", 0, DESCRIPTIONS)
    gateway = GatewayDecider(
        stream,
        token=token,
        host=args.host,
        port=args.port,
        decision_timeout_s=args.decision_timeout_s,
        prompt_text=build_gateway_prompt("Demo body: no robot moves; a policy stub accepts every goal."),
        ledger=DecisionAuditLedger(args.ledger_dir) if args.ledger_dir else None,
    )
    session = CognitionSys2Supervisor(stream, gateway, SKILLS)
    gateway.bind(session).start()
    session.start()
    stop = threading.Event()
    print(
        f"demo body: Cognition-Sys2 gateway on ws://{args.host}:{gateway.port}; type a line to speak as the operator",
        flush=True,
    )

    def body():
        step = 0
        cursors = {
            c: stream.channel(c).cursor("now")
            for c in ("system.event", "control.command", "control.report", "control.goal")
        }
        started, offered = {}, set()
        while not stop.is_set():
            step += 1
            stream.put("obs.state", step, ObsState(state=np.zeros(3, dtype=np.float32)))
            frame, shape = head or (jpeg(step), (48, 64, 3))
            if step % 5 == 0 and frame is not None:
                stream.put("obs.image.head", step, ObsImage("head", frame, shape))
            for name, cursor in cursors.items():
                for item in cursor.poll():
                    _echo(name, item.value, started)
            if args.auto and (epoch := _candidate_due(stream, started, offered)) is not None:
                offered.add(epoch)
                raise_event("progress")
            stop.wait(1 / 15)

    def raise_event(kind):
        step = stream.head_step() or 0
        if kind == "progress":
            stream.put(
                "system.event",
                step,
                Event(uuid.uuid4().hex, "review", step, payload={"reason": "progress", "progress": 0.93}),
            )
        elif kind == "surprise":
            stream.put(
                "system.event",
                step,
                Event(
                    uuid.uuid4().hex,
                    "review",
                    step,
                    payload={"reason": "surprise", "signal": "state", "phase": "onset", "state_error": 12.0},
                ),
            )
        else:
            stream.put("control.command", step, Command(uuid.uuid4().hex, "operator", kind))

    threading.Thread(target=body, daemon=True).start()
    if args.auto:
        time.sleep(1)
        gateway.instruct(args.instruction)
    try:
        for line in sys.stdin:
            line = line.strip()
            if line in ("/progress", "/surprise", "/hold", "/release"):
                raise_event(line[1:])
            elif line:
                gateway.instruct(line)
        stop.wait()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        gateway.close()
        session.close()
        applier.stop()
        pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
