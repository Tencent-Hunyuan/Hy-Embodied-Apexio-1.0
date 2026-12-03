# ROS 1 / ROS 2 robot client

A robot client for robots driven over ROS topics, for users who have no client of their own. It subscribes to the
camera and state topics, sends synced observations to apexio, and publishes the returned actions as command topics.
One ROS-free core and two thin adapters; both ROS versions run the same code.

| File | What |
|---|---|
| `configs/robotwin.yaml` | the client config: backend, topics per field and camera, sync, units, optional limits / snap / tasks |
| `configs/g2.yaml` | the same for an AgiBot G2, straight to `apexio-peraction serve core` |
| [`../../profiles/robotwin/profile.yaml`](../../robots/robotwin/profile.yaml) | an `apexio control` profile for the `robotwin.yaml` robot (`backend: control`) |
| `client.py` | config checks, observation sync, chunk scheduling, snap, limits, the backends, `--probe` / `--hold` / `--interact` |
| `messages.py` | ROS message <-> vector conversions (images to RGB, poses to xyz + rot6d) |
| `ros2_node.py` / `ros1_node.py` | rclpy / rospy: subscriptions, publishers, the e-stop topic, the control loop |
| `replay.py` | no ROS, no robot: a recorded LeRobot v3 episode as the topics, the client as it is, nothing published |
| `tests/examples/test_ros_client.py`, `test_replay.py` | the core without ROS: `python -m pytest tests/examples` |

```bash
python examples/clients/ros/ros2_node.py --config CONFIG.yaml --probe 10   # the topics and their sync; no server, no publishing
python examples/clients/ros/ros2_node.py --config CONFIG.yaml --hold       # publish the measured state as the command; no server
python examples/clients/ros/ros2_node.py --config CONFIG.yaml              # run (ros1_node.py takes the same arguments)
python examples/clients/ros/ros2_node.py --config CONFIG.yaml --interact   # run; number / instruction + Enter switches the task
```

Before there is a robot, `replay.py` plays one episode of the training data in place of the topics (it loops) and
runs the same client on it: `--probe`, serial or parallel, limits, grasp, `record` and `record_frames`, the 5 s line.
It starts no ROS node and its publish goes nowhere. The state is cut by the policy server's handshake
(`policy_info`) and each camera's video key comes from its embodiment in `/info` (`--video CAMERA=KEY` overrides it);
with backend control give each gripper's robot units, as `control.layout.gripper` has them:

```bash
python examples/clients/ros/replay.py --config CONFIG.yaml --data-root DATASET --episode 2 \
    --gripper l_aperture=0,-0.9 --gripper r_aperture=0,-0.9 [--probe 10 | --seconds 60]
```

The replayed state does not follow the actions, so a replay checks everything up to the actuators and nothing after
them ([Without the robot](../../../docs/agent/deploy.md#without-the-robot-a-recorded-body)).

`--interact` reads the terminal: a number picks that entry of the config's `tasks`, any other text is the instruction
itself, and the same task again restarts it (a new episode: the policy re-reads the first frame), as every new trial
needs. The switch waits for the request in flight, drops the current chunk and asks for the new task at once. LeRobot
has no such switch (`--task` / `--dataset.single_task` are fixed per run; `lerobot-record` only reads arrow keys
through `pynput`, which needs a display); this follows the G2's own client's `--interact`.

Two backends (`backend:`):

* `policy`: `apexio-peraction serve core` directly. The client owns the instruction, the gripper units (`units:`) and the
  recording (`record:`).
* `control`: `apexio control` over Robot Protocol v2 (`examples/robots/robotwin/profile.yaml` is a starting point). Control converts the grippers
  (`control.layout.gripper`), holds, takes e-stops and goals from the console and records every step (the hub's
  `record_dir`), including what the client executed. Set `server: HOST:9000` and drop `units:`.

## From an unknown robot to a running client

The steps below are written for a coding agent setting this up for a user. Each step lists commands for ROS 2 and
ROS 1, what to read in their output, what to write down, and when the step is done. Do them in order; every step only
assumes the ones before it.

### 0. Ground rules

* **Stops.** A step marked **STOP (name)** is one of AGENT_README's [stops](../../../docs/agent/README.md#the-stops): show
  its evidence, ask, end your turn, and run the step's commands only after the user's answer. The user's first
  request answers none of them.
* **Phases.** The [deploy guide](../../../docs/agent/deploy.md#phases) groups these steps into phases, each ending in
  a phase report with the checks it lists, measured; the user confirms each report before the next phase.
* **Read only until step 6.** `list`, `info`, `echo`, `hz`, `delay` and `--probe` never move the robot. Nothing is
  published to a command topic before step 6, and then only with the user's go-ahead and someone at the robot's own
  e-stop.
* **Know which robot you see.** Another robot on the same network shows up on the same `ROS_DOMAIN_ID` (ROS 2) or
  master (ROS 1). Confirm with the user that the topics belong to their robot. Test publishers of your own (a fake
  robot, a bag) go on a domain or master nothing else uses.
* **Ask the user only for**: which robot and which machine the client runs on, the policy server or checkpoint, the
  training dataset (for its conventions), which of its instructions to run first, and where the e-stop is. Everything
  else is found below.

### 1. Environment

```bash
# ROS 2
source /opt/ros/$ROS_DISTRO/setup.bash
printenv | grep -E '^(ROS_|RMW_|CYCLONEDDS|FASTRTPS)'    # ROS_DOMAIN_ID, RMW_IMPLEMENTATION, ROS_LOCALHOST_ONLY, DDS config
ros2 topic list
# ROS 1
printenv | grep -E '^ROS_'                               # ROS_MASTER_URI, ROS_IP / ROS_HOSTNAME
rostopic list
# both: the Python that runs the client must import ROS and apexio (Python >= 3.10)
pip install -e packages/apexio
python -c "import rclpy, apexio.wire.policy"             # ROS 1: import rospy
```

ROS 1 Noetic's system Python is 3.8, below apexio's floor: use a Python >= 3.10 rospy (RoboStack:
`conda create -n ros1 -c conda-forge -c robostack-noetic python=3.12 ros-noetic-ros-comm ros-noetic-common-msgs`), or
bridge the topics to ROS 2 with `ros1_bridge` and use `ros2_node.py`.

**Done when** the topic list, run on the machine the client will run on, shows the robot's topics.

### 2. Discover the robot's topics

| What | ROS 2 | ROS 1 |
|---|---|---|
| topics and their types | `ros2 topic list -t` | `rostopic list -v` |
| nodes | `ros2 node list` | `rosnode list` |
| what a driver publishes and subscribes | `ros2 node info /driver` | `rosnode info /driver` |
| a topic's publishers, subscribers, QoS | `ros2 topic info -v /t` | `rostopic info /t` |
| one message | `ros2 topic echo --once /t` (`--no-arr` for images) | `rostopic echo -n 1 /t` (`--noarr`) |
| rate | `ros2 topic hz /t` | `rostopic hz /t` |
| now minus `header.stamp` | `ros2 topic delay /t` | `rostopic delay /t` |
| a message definition | `ros2 interface show sensor_msgs/msg/JointState` | `rosmsg show sensor_msgs/JointState` |
| controllers (ros2_control) | `ros2 control list_controllers` | `rosservice call /controller_manager/list_controllers` |
| a frame's pose | `ros2 run tf2_ros tf2_echo base_link tool0` | `rosrun tf tf_echo base_link tool0` |

Node names are not always available: with some DDS setups `ros2 node list` is empty and `ros2 topic info -v` shows
`_NODE_NAME_UNKNOWN_`, while topics work. Work from topics and their publisher / subscription counts; add
`--no-daemon` when the ros2 daemon's cache looks stale.

Sort the topics by type:

| Type | Usually |
|---|---|
| `sensor_msgs/Image`, `CompressedImage` | cameras. Take the color stream of each camera the data was recorded with, not depth |
| `sensor_msgs/JointState` | arm and gripper state; on some robots also the command |
| `geometry_msgs/PoseStamped` | an end-effector pose (state), or a pose target (command) |
| `nav_msgs/Odometry` | a mobile base's pose and velocity |
| `geometry_msgs/Twist` / `TwistStamped` | a base's velocity command |
| `std_msgs/Float64MultiArray`, `Float64` | forwarding controllers (joint or gripper commands) |

A **command topic** is one the driver subscribes to: it appears under the driver's subscriptions, and
`topic info` shows a subscriber and (until something drives it) no publisher.

For every command topic, find out whether what consumes it interpolates on its own. It decides `publish_hz` (step 4):

* **It interpolates** (a trajectory controller such as `joint_trajectory_controller`, MoveIt Servo, a vendor driver
  that smooths or plans between targets): leave `publish_hz` unset. A second interpolation on top of its own adds
  about one step of lag and can fight its smoothing.
* **It applies each command as is** at its own update rate (`forward_command_controller`,
  `position_controllers/JointGroupPositionController`, a raw position or impedance interface, often 100 Hz or more):
  set `publish_hz` to that rate (ROS 2: `ros2 param get /controller_manager update_rate`). One target per 15 Hz step
  on such a controller moves the arm in steps.
* **Not sure**: the controller's type in the controller list, or the vendor's documentation. Ask the user rather than
  guess.

For every candidate, read one message and its rate, and write the inventory down:

| Topic | Type | Rate | `header.stamp` set? | Contents | Role |
|---|---|---|---|---|---|
| `/joint_states` | JointState | 100 Hz | yes | names `[j1 .. j6, gripper]`, rad | state: arm, gripper |
| `/cam_high/image_raw` | Image | 30 Hz | yes | 640x480 `bgr8` | camera `head` |
| `/arm/command` | Float64MultiArray | — | — | subscribed by a 500 Hz forward controller: no interpolation | command: arm |

**Done when** every camera, state and command topic the robot offers is in the inventory with its type, rate, stamp,
units, for joints the exact names, and for command topics whether their controller interpolates. Show it to the user
with the role you think each topic has and one saved frame per camera, and ask what it cannot tell (which camera is
which, whether a controller interpolates).

### 3. The server's fields and the data's conventions

The client maps topics to the server's fields by name. Get them:

```python
from apexio.wire.policy import PolicyClient  # backend: policy; a server serves one client at a time, close this one

c = PolicyClient("HOST:8848")
pong = c.handshake()
c.close()
print(
    pong["layout"]["state_fields"],
    pong["layout"]["action_fields"],
    pong["cameras"],
    pong["image_size"],
    pong.get("control_fps"),
)
```

With `backend: control` the fields are `control.layout` in its profile (the client also prints them at start-up).

The conventions come from the training data (LeRobot v3), not from the robot. The policy server reports them, so the
dataset need not be on this machine:

```bash
python tools/inspect_server.py SERVER_HOST:8848                 # apexio-peraction serve core's port; plain HTTP, no client slot
python tools/inspect_server.py SERVER_HOST:8848 --instructions --frames demos/
curl -s http://SERVER_HOST:8848/info | python -m json.tool   # all of it
```

`data` holds what the training data says in its own units: `instructions` (byte for byte, with episode counts),
`fps` / `step` / `target_fps`, `state_range` and `start_state` per state field, `action_step_q999` per action field
(the motion of one learned step), `action_lead_s` per action field (what the model's actions are: 0 when they are
the next state, the collecting controller's delay when they are the commands it was sent; step 8 compensates the
rest), `gripper_grasps` per gripper and instruction (how the demonstrations grasp: hold level, closing and opening,
the hands' speed meanwhile; `tools/inspect_server.py --grippers`), `video_size` per camera, and a few demonstration first
frames (`frames[].url`); `embodiment` has the field
kinds, `grippers`, `invert`, `relative`. With `data: null` or without `action_lead_s` (a run trained before they were
written), write it on the training host and restart the server, or read the dataset itself there:

```bash
apexio-peraction data export-deploy-info --embodiment E --data-root DATASET_ROOT --out RUN_DIR   # then /info has `data`
python tools/check_data.py inventory DATASET_ROOT                           # or: rate, dims, ranges, instructions
```

A dataset with validity columns (`action_valid`, ...) holds placeholder values in its invalid rows: drop those rows
first, or the ranges and per-step motion come out wrong.

The field order and meaning are in the embodiment yaml the checkpoint was trained with
(`apexio_peraction/configs/embodiment/<name>.yaml`, also in the run directory's `config.yaml`). Compare with the
inventory:

* **joint order**: the data's order is what `names:` must list, whatever order the driver publishes;
* **units**: radians or degrees, metres or millimetres; the gripper's range in the data against its live values
  (that gives `units:` for the policy backend, `control.layout.gripper` for control);
* **cameras**: the live resolution and aspect against the data's video size; a different aspect crops another view;
* **poses**: the reference frame (`header.frame_id`, TF) and the rotation convention (here rot6d is the first two
  columns of the rotation matrix, ROS quaternions are xyzw);
* **rate**: `rate_hz` is `fps / round(fps / 15)` (15 for 30 fps data).

**Done when** every server state field has a state topic (or is a `constant`, below), every action field a command
topic (or a place in `unactuated`), the units of each are known, and every topic's message type is one the client
reads or writes (next section).

### 3b. Message types the client does not know yet

For every row of the inventory, look its type up in the `type` table of step 4. Then:

1. **It is there**: use that `type`.
2. **The same data in another message** (a `PoseStamped` where the table has `Odometry`, a `TwistStamped` where it
   has `Twist`, a vendor message with a pose inside): add a kind to `messages.py`, not a relay node. That is
   `READ_TYPES` (state) or `WRITE_TYPES` + `WRITE_DIMS` (actions), one branch in `read` / `write` that fills the
   server field's values in the data's order and units, its name in `STATE_KINDS` (`client.py`) for a state
   kind, and a test in `tests/examples/test_ros_client.py` with a stand-in message (`types.SimpleNamespace` with the same fields,
   see `test_stamped_base_and_wrench_kinds`). Read the message definition (`ros2 interface show`) for the field
   names; ROS 1 and ROS 2 share them, except `header.stamp` (`stamp_s` handles both).
3. **A server field no topic carries**: padding the server zeroes (an embodiment's `masked_state`) or a value that is
   constant in the data: `type: constant` with `value:`, no topic. Never invent a constant for a field the model
   reads (check `masked_state` in the checkpoint's embodiment yaml).
4. **A field split over several topics, or a command the driver only takes with a second message** (a names topic
   published first, a mode switch, a service call): neither fits one kind per field. Adapt `messages.write` / the
   adapter for that robot and say so in the report, or ask the user.
5. **Not sure what a topic holds** (frame, order, units): `echo` it while moving the robot by hand, compare with the
   data (step 3) before writing anything.

The kinds added for the AgiBot G2 are an example: `/map/pose` (`PoseStamped`) is `pose_se2`, `/base_link/twist`
(`TwistStamped`) is `twist_stamped`, `/left_wrist/ft` (`WrenchStamped`) is `wrench`, its base command
(`TwistStamped`) is `twist_stamped` with `frame_id: base_link`, and `head_pose_root_pad` is a `constant`. Its gripper
command (`JointState`) is sent by the G2's own client together with a names topic: check with `--hold` (step 6)
that the gripper moves without it.

### 4. Write the config

**STOP (mapping)** and **STOP (task)** before writing it: the table of server field, topic, type, joint names and
units, each gripper's logic designed from the data's grasps (`tools/inspect_server.py --grippers`; the deploy guide's
[gripper logic](../../../docs/agent/deploy.md#the-gripper-logic): `grasp`, `snap` or none, each value with its
source), and the instruction the user picked, as its `repr`. Start from `configs/robotwin.yaml`. One entry per server field and
camera; the key is the server's name.

| Key | From |
|---|---|
| `backend`, `server` | the user's setup |
| `policy_info` | the policy server's `host:port` whose `GET /info` the start-up checks read; default `server` with the policy backend, none with control (set it to the server behind control) |
| `instruction` | `meta/tasks.parquet`, byte for byte (policy backend; optional with control) |
| `rate_hz` | step 3 |
| `publish_hz` | step 2. Unset (one command per step) when the controller interpolates on its own, e.g. `JointTrajectoryController`. Its update rate (e.g. 100) when it applies each command as is: each step's target is then reached linearly over one step, then repeated until the next |
| `inference_mode` | `serial` until step 8 works, then `parallel` (step 9) |
| `replan_steps` | serial: the whole chunk (default). Parallel: about half the chunk (default); fewer reacts faster, needs the request latency below `replan_steps / rate_hz` (the client asks earlier when the measured latency needs it) |
| `request_timeout_s`, `max_chunk_age_s` | a request with no reply this long stops the client (default 5); a chunk whose observation is older than this is dropped (default twice the chunk's duration) |
| `cameras.<name>` | `topic`, `type: image` or `compressed` |
| `sync.trigger` | the camera each observation is built on (the head camera) |
| `sync.tolerance_s` | 0.04 suits sources at 15 Hz or more with header stamps; per source `tolerance_s:` for a slower one or one without a header |
| `state.<field>` | `topic`, `type` by the inventory's message type, `names` for joints in the data's order |
| `action.<field>` | `topic` of the command, `type` by what the driver subscribes to, `names` / `frame_id` as it expects |
| `unactuated` | server action fields nothing should publish (control's integrated base pose); the profile's `control.layout.unactuated` names the same |
| `limits.<field>` | off by default (commented out in `configs/robotwin.yaml`). Per-step max of `|action - state|`, over it the client stops; start near 1.5 x the data's per-step q99.9, halve when `rate_hz` doubles. A led field is allowed `1 + lead` times it |
| `tracking_delay_s.<field>` | unset until step 8 measured it: seconds from a command to the measured state reaching it (`examples/clients/ros/report.py`, `tracking_delay_ms`). The client leads the field by it minus the model's `action_lead_s` from `/info`, and refuses to start without the latter |
| `action_lead_s.<field>` | only for a server whose `/info` does not report it: how far the model's actions lead the measured state (0 for actions that are the next state) |
| `units.<field>` | `[robot value at data 0, robot value at data 1]`, policy backend only; the state is clipped to [0, 1], the data's range (control clips the same way) |
| `grasp.<field>` | optional, a 1-D gripper action as close and open events, every value designed from the tasks' grasps (the deploy guide's gripper logic). `closed`, `opened`: robot units. `close_above`: closes once the command reaches this share of opened -> closed, below every task's hold level. `open_below` (x the hold level) and `open_floor`: opens once it falls there. `confirm` (3): the planned steps that must agree. `hand` and `still_mm_s`: opens only while that pose field moves slower. `lockout_s` (0.5): no new grasp that soon after a release. `open_on_plan` (0, off): opens once that many chunks in a row planned it, the hand still. Not with `snap` on the same field |
| `snap.<field>` | optional, a 1-D gripper action: `{threshold, to, release}` in robot units. Past `threshold` towards `to` the command becomes `to` (a firm grasp); it follows the model again once it opens by `release` from its most closed value (the G2 client's hysteresis; G2: `-0.6`, `-0.9099`, `0.1`). It fires only for a task whose hold level passes `threshold` (the client warns at start otherwise) |
| `tasks` | instructions for `--interact`, byte for byte as in `meta/tasks.parquet`. With `tasks`, the policy backend may start without `instruction`: nothing moves until one is picked |
| `start_pose` | optional, robot units as measured: `min_duration_s`, `timeout_s` and `fields.<field>`: `target`, `tolerance`, `max_velocity`, `max_acceleration` (+ `rotation_tolerance`, `max_angular_velocity`, `max_angular_acceleration` for a `pose`), the format of a control skill's `start_pose`. Before the first task and every task picked with `--interact`, those fields go there on control's minimum-jerk trajectory (twists at zero, the other fields not commanded), then the policy starts. Leave the base out to keep it where it is |
| `action.<field>.names_topic` | a `joint_state` command whose driver also wants the joint names on their own topic (the G2 grippers): a names-only `JointState` goes there before each command |
| `estop_topic`, `record` | `std_msgs/Bool` topic the user can publish to; a JSONL path |
| `record_frames` | a directory: the images of every request, as sent (`<step>_<camera>.jpg`, written off the control loop); each chunk row of `record` names its request's step (`requested`), so `tools/render_action_overlay.py record` draws each chunk on its frame |
| `dry_run` | `true` until step 8 |

| `type` | State: read from | Action: published as |
|---|---|---|
| `joint_state` | `sensor_msgs/JointState`, by `names` | `sensor_msgs/JointState` with `names` |
| `pose` | `geometry_msgs/PoseStamped` -> xyz + rot6d (9) | `geometry_msgs/PoseStamped` (`frame_id`) |
| `odom_se2` / `odom_twist` | `nav_msgs/Odometry` -> x, y, yaw / vx, vy, wz | — |
| `pose_se2` | `geometry_msgs/PoseStamped` -> x, y, yaw | — |
| `twist_stamped` | `geometry_msgs/TwistStamped` -> vx, vy, wz | `geometry_msgs/TwistStamped` (`frame_id`) |
| `wrench` | `geometry_msgs/WrenchStamped` -> fx, fy, fz, tx, ty, tz | — |
| `twist` | — | `geometry_msgs/Twist` (vx, vy, wz) |
| `float_array` / `float` | `std_msgs/Float64MultiArray` / `Float64` | the same |
| `constant` | no topic: `value: [...]` (padding the server zeroes) | — |
| `image` / `compressed` (cameras) | `sensor_msgs/Image` (rgb8, bgr8, rgba8, bgra8, mono8) / `CompressedImage` | — |

**Done when**
`python -c "import sys; sys.path.insert(0, 'examples/clients/ros'); import client; client.load_config('CONFIG.yaml')"`
passes (it rejects unknown types, missing joint names, two message types on one topic, `units` with control).

### 5. Check the topics: `--probe`

```bash
python examples/clients/ros/ros2_node.py --config CONFIG.yaml --probe 10
```

No server, nothing published, no command topic even advertised (safe while another client drives the robot). Every
2 s it prints one line per source and whether an observation syncs:

```text
head        /cam_high/image_raw       30.0 Hz  header  age +0.022 s  off +0.000 s  480x640 RGB
l_joints    /puppet_left/joint_states 30.0 Hz  header  age +0.022 s  off -0.003 s  [0.012, -0.96, 1.16, 0.0, -0.3, 0.0]
-> an observation syncs
```

* `rate`: each source near its `hz` from step 2;
* `header` / `arrival`: whether the stamp comes from the message; `arrival` sources need their own `tolerance_s`;
* `age` (now minus the newest stamp): small and similar across sources. Large or negative ages mean the robot's and
  this machine's clocks differ (sync them, chrony or PTP) or the driver stamps with another clock;
* `off` (nearest stamp minus the trigger frame's): inside the tolerance;
* the value: joints as in `echo`, the gripper in its expected range, images at the data's size.

**Done when** it exits 0 (the last check synced) and every line reads as expected.

### 6. Check the command path: `--hold`

The first step that publishes: **STOP (publish)**, with someone at the e-stop and the robot in a safe pose; then
`dry_run: false`.

```bash
python examples/clients/ros/ros2_node.py --config CONFIG.yaml --hold       # a few seconds, then Ctrl+C
ros2 topic echo /arm/command                                       # another terminal: commands arrive
ros2 topic info -v /arm/command                                    # the driver subscribes (subscription count >= 1)
```

Every action field takes its same-named state field and twists are zero, so the robot must not move. A slow drift is
the arm's steady tracking error under gravity: stop. No motion at all and no subscriber: wrong topic, wrong type or an
inactive controller. Then drive the gripper by hand through the same topic and units the config uses, open then
closed, and confirm the direction:

```bash
ros2 topic pub --once /gripper/command std_msgs/msg/Float64 "{data: 0.08}"   # ROS 1: rostopic pub -1 /gripper/command std_msgs/Float64 "data: 0.08"
```

**Done when** commands reach the driver, the robot holds still, and the gripper opens and closes as the data's units
say.

### 7. Connect to the server, dry run

`dry_run: true`, `inference_mode: serial`, the server running:

```bash
python examples/clients/ros/ros2_node.py --config CONFIG.yaml
```

* The start-up line lists the server's fields and cameras. `config does not fit the server` names each difference:
  change the config to the server's names, not the other way round.
* The checks against the server's `GET /info` (`policy_info`): at start-up, an `instruction` or `tasks` entry that is
  not a training instruction byte for byte (with the closest one), `limits` below the data's per-step motion or over
  3 x it, and, with no `limits`, the suggested ones (1.5 x per-step q99.9), `tracking_delay_s` unset (with what the
  model's actions are, `action_lead_s`, or that the server's `deploy_info` is too old to say); at step 1, a state
  dim outside the data's range or the demonstrations' start poses, and a camera whose aspect differs from the
  recording's. They warn and run on; each warning is a failed check until it is explained (the `tracking_delay_s`
  one until step 8).
* The start-up line `lead on: {field: steps}` or `lead off` (a warning): whether the tracking delay is compensated.
* The 5 s line: `0 published` (dry run), no starved or stale steps, the last latency (each request is a hold of
  that long in serial).
* The record: every action close to the measured state, moving in a plausible direction. With `record:` and
  `record_frames:` set:

```bash
python examples/clients/ros/report.py /tmp/apexio_ros_client.jsonl --config CONFIG.yaml --info SERVER_HOST:8848 --out report/
python tools/render_action_overlay.py record --camera cam.yaml --record /tmp/apexio_ros_client.jsonl --frames frames/ \
    --info SERVER_HOST:8848 --field l_hand_pose_root --gripper l_hand_pose_root=l_aperture --out overlays/
```

`report/` has `report.json` (per field the largest `|action - state|` against `limits` and the data's per-step
q99.9, the latency, the skipped actions) and the three curves per field and dim; `overlays/` one image per chunk on
the frame it was planned on (the camera file: the deploy guide's
[projection](../../../docs/agent/deploy.md#projecting-the-predicted-path-onto-an-image)).

**Done when** the run shows no stale or starved steps, every field's `|action - state|` is plausible (inside its
limit, when `limits` is set), the live checks of the
[deploy guide](../../../docs/agent/deploy.md#4-live-observations-nothing-published) pass, the overlay of the predicted
path included. Then [**STOP (first motion)**](../../../docs/agent/deploy.md#5-the-first-motion): the instruction, the
scene and the overlays, in one message.

### 8. Go live

Only after the answer to that stop: `dry_run: false`, the user at the e-stop, the confirmed instruction, a short
first run (`limits` off by default: set them for a hard stop on a jump). Test the e-stop topic first:

```bash
ros2 topic pub --once /apexio/estop std_msgs/msg/Bool "{data: true}"    # the 5 s line shows [e-stop]; false resumes
```

A limit stops the client with the field, the distance and the action; fix the cause (units, order, frame) before
raising the limit. When it runs but works badly, work through
[the troubleshooting guide](../../../docs/agent/troubleshoot.md) in order.

Still `inference_mode: serial`: the robot pauses for every request, and the policy sees each chunk's observation
before it moves on, like an offline evaluation. **Done when** the task succeeds in serial: this run is the reference.

**The tracking delay.** A controller reaches each command some time later, and every chunk is planned from the
measured state, which lags by that time. With actions that are the next state (`action_lead_s` 0 in `/info`), the
command then steps back by the delay at every chunk boundary and the arm runs slow (one G2: 300 ms, 4.5 steps, half
the model's speed). From the serial run's record:

```bash
python examples/clients/ros/report.py /tmp/apexio_ros_client.jsonl --config CONFIG.yaml --info SERVER_HOST:8848
```

per field `tracking_delay_ms` (`null` for a field that did not move enough to tell) and `boundary_step` (1 when the
command went on across a boundary; below 0: it went back). Set `tracking_delay_s` to the delay of each moving field,
the median over a few runs, without a margin: a longer lead runs the arm faster than the model and pushes forward at
every boundary, a shorter one only slower. Then dry run (step 7), **STOP (publish)**, and the same run again:
`boundary_step` near 1 and `missing_lead_steps` near 0 (positive: the lead is short by that many steps). Measure
again whenever the controller, its gains or the payload change.

### 9. Switch to parallel

`inference_mode: parallel`, nothing else changed: dry run first (step 7), then **STOP (publish)** with the serial
result, then live. The next chunk is computed while
the current one runs, so the pauses go away; the chunk boundaries now replace a plan in motion.

* The 5 s line: no starved steps, the last latency below `replan_steps / rate_hz` seconds, `replan` at `replan_steps`
  (lower: the latency or the lead forces earlier requests), few stale actions skipped per chunk, `lead 100%`.
* `examples/clients/ros/report.py`: `boundary_step` near 1 and `missing_lead_steps` near 0 on the moving fields.
* Compare with the serial reference on the same task. Worse only in parallel: the cause is the overlap (latency,
  `replan_steps`, a boundary jump), not the config of steps 1 to 8. Tune `replan_steps` one value at a time; back to
  serial if in doubt.

**Done when** the task succeeds as in serial, without stops.

### 10. Report back

The inventory (step 2), the config, the last `--probe` output, the `--hold` result, the dry-run statistics and record
check, the serial and parallel results, and what is still open.

## Troubleshooting

| Symptom | Likely cause | Check / fix |
|---|---|---|
| `--probe`: `no message` on a topic that `topic list` shows | ROS 2: another `ROS_DOMAIN_ID`, RMW or DDS config on this machine; ROS 1: `ROS_IP` / hostname not resolvable both ways | `ros2 topic echo --once` from the same shell; set the env like the robot's |
| `no <trigger> frame yet` | wrong camera topic or type, camera not streaming | `topic hz` the trigger topic |
| `frame is N s old` | clocks differ, or the camera stalls | `age` column, `topic delay`; sync clocks |
| `<key> is +0.1 s off the trigger frame` | an `arrival` source, a slow source, or another clock | per-source `tolerance_s`; sync clocks |
| `JointState has no [...]` | `names` differ from the driver's | `topic echo --once`, copy the exact names |
| `image encoding '16UC1' is not ...` | a depth or mono16 topic | take the color topic |
| `config does not fit the server` | names or dims differ from the server's | follow the listed differences |
| `... is not one of the N training instructions byte for byte` | a paraphrase, a typo, a look-alike character | copy the text from `/info` (`data.instructions`) |
| `step 1: state.<field> dims [...] are outside the data's range` | units, joint order or frame; or a start pose the data never had | step 3; the field's `start_state` in `/info` |
| `no GET /info from ...` / `has no /info` | another policy server, an older `apexio-peraction serve core`, or `policy_info` unset with control | the checks are skipped: do them by hand (step 3) |
| `a joint_state carries N values, the server's field has M` | `names` count | the data's joint list |
| halted: `<field> is X from the measured state` | units, joint order or frame wrong, or the limit too tight | the record; step 3 |
| halted: `no reply N s after the request` | the server hangs or is overloaded; a first request slower than the server's warm-up | the server's log; raise `request_timeout_s` only for a known slow start |
| published but the robot does not move | no subscriber, inactive controller, a type the driver ignores | `topic info -v`, controller list; `JointTrajectory` is not supported here |
| wrong direction, gripper inverted | units or `invert` | step 6 by hand; [Grippers](../../../docs/agent/troubleshoot.md#6-grippers) |
| stutter at chunk boundaries, slow motion | latency against `replan_steps`, the driver's interpolation | the 5 s line; [Timing](../../../docs/agent/troubleshoot.md#4-timing-and-chunk-execution) |
| the arm backs up at every chunk boundary, in serial too | the controller's tracking delay, not led | `report_recording.py`: `boundary_step` below 0; step 8, `tracking_delay_s` |
| halted: `tracking_delay_s.<field>: neither the server ... nor action_lead_s` | a `deploy_info.json` from before `action_lead_s` | `apexio-peraction data export-deploy-info` on the training host, restart the server (step 3) |

## What one step does

At `rate_hz` (one action per learned step):

0. **Start pose.** With `start_pose`, before a task's first request: its fields follow a trajectory from the
   measured state to the targets, no request is made; once the trajectory ran and every field is within its
   tolerance, the policy takes over (not reached within `timeout_s`: stop and exit). An e-stop plans it again from
   where the robot is.
1. **Observation.** The newest frame of `sync.trigger`, and for every other source the message nearest to it in time,
   within its tolerance. A trigger frame older than `stale_s`, or a source out of tolerance: no observation, nothing
   published, the robot holds its last target. Images are converted to RGB whatever their encoding.
2. **Request.** Once `replan_steps` actions of the current chunk ran (or the chunk ran out), the next chunk is
   requested. Serial: the robot holds until it arrives and runs it from its action 0. Parallel: in the background,
   while the current chunk runs on; earlier when the worst latency of the last 20 requests (the first one, with the
   server's warm-up, not counted), plus one step, would not fit in what is left of the chunk.
3. **Action.** Action `step - chunk start` of the newest chunk: actions that went stale while the request was in
   flight are skipped. The new chunk replaces the old one from its own step on, unblended (blending would replace the
   model's timing). A `tracking_delay_s` field is taken its lead further along the chunk (`tracking_delay_s` minus the
   model's `action_lead_s`, in steps, linear between two actions), so that the measured arm, not the command, keeps
   the model's timing; the lead builds up by half a step per published step and falls by one per step with nothing
   published, so it never makes the command jump, and the requests come early enough to leave it room. A chunk
   planned on an observation older than `max_chunk_age_s` (after a camera stall) is dropped and a new one requested.
   Nothing to execute: wait for the request in flight; the robot holds meanwhile. A request with no reply after
   `request_timeout_s`: stop publishing and exit.
4. **Snap or grasp, limits, then publish.** The `snap` grippers go through their hysteresis, the `grasp` ones through
   their events (on this step's command and the chunk's next planned ones, and the measured hand's speed). Every
   field in `limits` (none by default) is checked against the measured state (or against zero when the state has no
   such field); over a limit, or a non-finite value: stop publishing and exit. Then publish, unless `dry_run` or the
   e-stop topic says true.

A base keeps its last velocity, it does not hold: whenever no action goes out (no observation, e-stop, a wait longer
than one step, exit), every `twist` / `twist_stamped` field is published as zero.

With `publish_hz`, a separate thread publishes at that rate: from the command in effect to each new target, linearly
over one step, then that target again until the next one. A hold (no observation, e-stop, a wait) repeats the last
target; the zero twist ramps down over one step; on exit the stream stops and one zero twist goes out directly.

The client refuses to run when the config's fields or cameras are not the server's. Every 5 s it logs steps,
published, starved, stale, chunks, the last request latency, the replan in effect, how many actions arrived already
stale and the lead in effect (`lead off` without `tracking_delay_s`).

* ROS 2 subscriptions are best effort (`qos_profile_sensor_data`), so they receive from best-effort cameras and from
  reliable publishers alike.
* `estop_topic` sits next to the actuators; the console's e-stop (control backend) reaches control only.
* With `backend: control` the client refuses `units:`: control converts the grippers, and a second conversion would
  flip or rescale them.

## Limits of this example

* One message type per field and topic; `JointTrajectory` and `ros2_control` action interfaces are not covered:
  publish to a forwarding controller (`Float64MultiArray` via `float_array`) or add a kind (step 3b).
* One command per step at `rate_hz`, or linear interpolation at `publish_hz` (rot6d blended, then re-orthonormalised;
  no slerp, no spline). A controller with its own interpolation is best left at one command per step.
* Images are decoded in the subscription callbacks; very high camera rates cost CPU there.
