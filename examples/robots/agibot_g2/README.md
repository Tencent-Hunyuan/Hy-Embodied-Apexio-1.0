# AgiBot G2 tea room

A G2 tidies a tea-room counter (cup, stains, wooden boxes) and
watches the room in between.

A G2 robot client that speaks Robot Protocol v2 (not in this repository; `apexio.wire.robot.client` is the protocol's client
side) connects to `apexio control`; this folder is the apexio side it connects to. Without one, the G2 runs through the
example ROS client instead ([below](#the-policy-alone-over-ros-2)).

This is the recommended action space for a real robot: **end-effector poses** (`configs/embodiment/agibot_g2_eef.yaml`, and the
`eef_pose` fields of `profile.yaml`'s `control.layout`) — 9-D hand-pose actions relative to the current hand frame,
plus apertures, torso and base. A simulator benchmark keeps its own space instead; RoboTwin stays in joints
([robotwin](../../benchmarks/robotwin/README.md)).

Everything site-specific is in this folder:

| File | What |
|---|---|
| `profile.yaml` | one section per component; the skill start / end poses and map coordinates are this site's calibration |
| `skills/*.jpg` | the head-camera frame of each finished skill, shown to the cognition_sys2 as "done looks like this" |
| `notes.md` | site experience appended to the cognition_sys2's system prompt |

## Run

On the robot-side GPU machine (one GPU for PerAction; the cognition_sys1 can move to a second one with
`apexio-peraction serve cognition-sys1` and `--cognition-sys1-url`):

```bash
apexio-peraction serve core --checkpoint-dir CKPT --host 127.0.0.1 --port 8848
apexio control --profile examples/robots/agibot_g2/profile.yaml      # waits for the policy handshake, then Robot Protocol v2 on :9000
apexio hub --profile examples/robots/agibot_g2/profile.yaml          # stream hub on :9100; waits for control's stream, records
apexio trigger --profile examples/robots/agibot_g2/profile.yaml
```

`control` refuses to start when the checkpoint's body (its embodiment: field names and dims, gripper dims, camera keys) is not this profile's `control.layout`. Its log
lists the trigger signals the server supports (`meta.policy_capabilities`). One `apexio-peraction serve core` serves one `control`:
a second connection is refused (`busy`). The checkpoint directory must be in the current format (`format_version` 4,
`normalization_stats.safetensors`), as every run of this code is.

Every profile key, with its default: [docs/reference/profile.md](../../../docs/reference/profile.md).

The G2 client connects to `ROBOT_SIDE_IP:9000` with Robot Protocol v2 (`apexio.wire.robot.client` speaks it). It must run with `--no-hold-torso`: skills lock the torso themselves, and a client torso lock overrides the start / end poses.

The cognition_sys2 and the console can run anywhere that reaches the hub. To reach it from another machine, bind the
hub to the LAN:

```bash
apexio hub --profile examples/robots/agibot_g2/profile.yaml hub.host=0.0.0.0
apexio trigger --profile examples/robots/agibot_g2/profile.yaml
export APEXIO_COGNITION_SYS2_API_KEY=...        # APEXIO_TRIGGER_GATE_API_KEY for the trigger's gate model
apexio cognition-sys2 --profile examples/robots/agibot_g2/profile.yaml --stream ws://ROBOT_SIDE_IP:9100 \
    cognition_sys2.model=MODEL cognition_sys2.base_url=URL   # an OpenAI-compatible endpoint
apexio console --profile examples/robots/agibot_g2/profile.yaml --stream ws://ROBOT_SIDE_IP:9100
```

On a network you do not trust, add `'hub.tokens={"OPERATOR_TOKEN": ["operator"], "SYS2_TOKEN": ["cognition_sys2"],
"ROBOT_TOKEN": []}'`: every stream client then sends its token in `APEXIO_STREAM_TOKEN`, and the hub serves no
connection without one ([stream protocol](../../../docs/protocols/stream.md)).

The gate model is off in this profile (every vision surprise wakes the cognition_sys2). To turn it on:
`trigger.gate.enabled=true trigger.gate.base_url=http://HOST:PORT/v1` with its key in `APEXIO_TRIGGER_GATE_API_KEY`. To also look every N s
on top of prediction-triggered wakes, set `cognition_sys2.period_s=N`.

## The policy alone over ROS 2

No control, no cognition_sys2: the example ROS client ([examples/clients/ros](../../clients/ros/README.md))
reads the G2 topics and talks to `apexio-peraction serve core` itself. [`g2.yaml`](../../clients/ros/configs/g2.yaml) has the topics, joint names, gripper units, the client's grasp
snap and `profile.yaml`'s `arms_ready` as the start pose (the base and the torso stay where they are). Stop any other
client driving the robot first (the G2's own Robot Protocol v2 client included): only one may drive it.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=packages/apexio:packages/apexio-peraction python -m apexio_peraction.cli serve core \
    --checkpoint-dir CKPT --host 127.0.0.1 --port 8850 --num-denoise-steps 10
PY=python3                # the ROS 2 Humble Python (rclpy, ROS sourced) with numpy, cv2, websockets, msgpack
PYTHONPATH=packages/apexio:$PYTHONPATH $PY examples/clients/ros/ros2_node.py --config examples/clients/ros/configs/g2.yaml --probe 6
PYTHONPATH=packages/apexio:$PYTHONPATH $PY examples/clients/ros/ros2_node.py --config examples/clients/ros/configs/g2.yaml --interact
```

Type a task's number + Enter: the arms go to `arms_ready`, then the policy runs; the same number again restarts the
task from the start pose. `g2.yaml` starts with `dry_run: true` (computed, logged to `/tmp/apexio_g2_ros.jsonl`,
nothing published); set it to `false` once that record looks right. E-stop:
`ros2 topic pub --once /apexio/estop std_msgs/msg/Bool "{data: true}"`, or Ctrl+C (the base gets a zero twist).

## Moving to another site

Re-measure every `start_pose` / `end_pose` target and the `arrival` tolerances, retake `skills/*.jpg` and rewrite
`notes.md` and the `description` / `watch_region` texts. `free`, `arrival` and
`hold_without_goal` are set for this checkpoint's behaviour; the comments in `profile.yaml` say when a checkpoint does
not need them.
