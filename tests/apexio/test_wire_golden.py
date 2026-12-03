"""G1: Robot Protocol v2 bytes are frozen. The robot client in the field speaks exactly these frames.

Regenerate ``fixtures/robot_protocol_v2/golden.msgpack`` only for an intentional protocol bump:
``python tests/apexio/test_wire_golden.py --regenerate``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import msgpack
import numpy as np

from apexio.wire.robot import codec
from apexio.wire.robot.schema import (
    ActionChunk,
    ControlRequest,
    ControlResponse,
    EventAck,
    EventSpec,
    GoalSpec,
    ObservationFrame,
    ServerMetadata,
    event_ack_to_wire,
    event_to_wire,
    goal_to_wire,
    metadata_to_wire,
    request_to_wire,
    response_to_wire,
)

GOLDEN = Path(__file__).parent / "fixtures" / "robot_protocol_v2" / "golden.msgpack"


def messages() -> dict:
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    frames = tuple(
        ObservationFrame(
            step=s,
            state=tuple(float(s + j) for j in range(5)),
            images={"head": image},
            timestamp_ns=1_000 + s,
            executed_action=(0.5, -0.5) if s else None,
        )
        for s in (10, 11)
    )
    request = ControlRequest(request_id="r1", history=frames, deadline_ms=80)
    chunk = ActionChunk(
        actions=[{"raw_action": np.array([0.1, 0.2], np.float32)}, {"raw_action": [0.3, 0.4]}],
        start_step=11,
        diagnostics={"progress": 0.25},
        metadata={"k": 1},
    )
    response = ControlResponse(
        request_id="r1",
        chunk=chunk,
        server_timing={"infer_s": 0.01},
        diagnostics={"aux": {"v": np.ones((2, 2), np.float16)}},
        partial=False,
    )
    metadata = ServerMetadata(
        capabilities=("predict", "set_goal"),
        model_kind="m",
        embodiment="e",
        cameras=("head",),
        state_schema=("a", "b"),
        action_dim=2,
        action_schema=({"name": "arm", "start": 0, "end": 2, "action_use_kind": ""},),
        control_mode="abs",
        obs_stride=2,
        num_history_groups=2,
        history_length=4,
        policy_action_horizon=15,
        expected_control_fps=15.0,
        camera_image_sizes={"head": 224},
    )
    return {
        "predict": {"op": "predict", "request_id": "r1", "payload": request_to_wire(request)},
        "set_goal": {
            "op": "set_goal",
            "request_id": "g1",
            "payload": {"goal_id": "g1", "goal": goal_to_wire(GoalSpec(language="wipe the table"))},
        },
        "set_goal_pose": {
            "op": "set_goal",
            "request_id": "g2",
            "payload": {"goal_id": "g2", "goal": goal_to_wire(GoalSpec(target_state=(1.0, 2.0)))},
        },
        "clear_goal": {"op": "clear_goal", "request_id": "g1", "payload": {"goal_id": "g1", "reason": "manual"}},
        "inject_event": {
            "op": "inject_event",
            "request_id": "event-1",
            "payload": event_to_wire(EventSpec(utterance="hi", internal_state={"b": 1})),
        },
        "ping": {"op": "ping", "request_id": "p", "status": "ok", "data": {}},
        "metadata": metadata_to_wire(metadata),
        "reply_predict": {"op": "predict", "request_id": "r1", "status": "ok", "data": response_to_wire(response)},
        "reply_event": {
            "op": "inject_event",
            "request_id": "event-1",
            "status": "ok",
            "data": event_ack_to_wire(EventAck(has_action=True, response_text="ok", goal_latched=True)),
        },
        "reply_error": {"op": "predict", "request_id": "r1", "status": "error", "error": {"message": "boom"}},
    }


def encoded() -> dict:
    return {name: codec.packb(msg) for name, msg in messages().items()}


def test_robot_protocol_v2_bytes_frozen():
    golden = msgpack.unpackb(GOLDEN.read_bytes())
    now = encoded()
    assert sorted(now) == sorted(golden)
    for name, data in now.items():
        assert data == golden[name], f"Robot Protocol v2 bytes changed for {name!r}"
        assert isinstance(codec.unpackb(data), dict)


if __name__ == "__main__" and "--regenerate" in sys.argv:
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_bytes(msgpack.packb(encoded()))
    print(f"wrote {GOLDEN}")
