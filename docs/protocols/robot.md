# Robot Protocol v2 (robot client <-> apexio control)

Frozen: the bytes are pinned by `tests/apexio/test_wire_golden.py`. Implementation: `apexio/wire/robot`
(`schema`, `protocol`, `server`, `client`, `image_compression`, `codec`); a robot-side client only needs
`apexio.wire.robot.client` (numpy, msgpack, websockets, pillow).

## Connection

On connect the server sends `ServerMetadata` (msgpack): `protocol_version` `"v2"`, `capabilities`, `embodiment`,
`cameras`, `state_schema`, `action_dim`, `action_schema` (`[{name, start, end, action_use_kind}]`),
`policy_action_horizon`, `expected_control_fps`, `wire_image_format` (`raw` or `jpeg`), ...

Then every request is `{"op", "request_id", "payload"}` and every reply `{"op", "request_id", "status": "ok" |
"error", "data" | "error": {"message"}}`.

| `op` | `payload` | `data` |
|---|---|---|
| `predict` | `{"request_id", "history": [frame, ...], "deadline_ms"}`, frame = `{"step", "state", "images": {cam: uint8 HWC}, "timestamp_ns", "executed_action"}` | `{"request_id", "chunk": {"actions": [{"raw_action": [...], "fields": {...}}], "start_step", "diagnostics", "metadata"}, "server_timing", "diagnostics", "partial"}` |
| `set_goal` | `{"goal_id", "goal": {"language", "target_state"}}` | `{"goal_set": true, ...}` or, in `event` task mode, `{"ok": true, "routed": "evt", "event_id"}` |
| `clear_goal` | `{"goal_id", "reason"}` | `{"goal_cleared": true, ...}` |
| `inject_event` | `{"utterance", "images", "internal_state", "direct_goal"}` | `{"has_action", "response_text", "goal_latched"}` |
| `ping` | — | `{}` |

Rules control enforces before anything reaches the stream or the policy:

* `step` strictly increasing and `timestamp_ns` positive and non-decreasing within a request's history;
* the state vector has the layout's `state_dim`;
* the reply's actions follow `action_schema`: the policy chunk in `control.layout.model_action_fields` order, grippers
  back in robot units, then the base pose integrated from the commanded body velocity.

## What a robot loop does

The transport only carries requests. Around it, at the robot's control rate, a client (a minimal one:
`examples/clients/minimal_loop.py`; a complete one, ROS 1 / 2: `examples/clients/ros/client.py`, `RosClientRunner`):

* numbers its control steps itself and sends every step since its last request as `history`, each with the
  `executed_action` it applied;
* executes `chunk.actions[step - chunk.start_step]` and skips the actions whose step already passed while the reply
  was on the way;
* asks for the next chunk before the current one runs out (by the measured request latency), and drops a chunk
  planned on an observation older than it may act on;
* sends nothing while it has no fresh observation, and commands zero velocity on its twist fields then.

`control.task_mode: event` routes a client `set_goal` to Cognition-Sys2 as a `system.event` (`user_input`); with skill
start poses configured this is forced. `"routed": "evt"` is the wire value, part of the frozen v2 protocol.
