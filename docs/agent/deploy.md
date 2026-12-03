# Deploy on a robot

[中文](deploy_zh.md)

The agent guide for running a policy on the user's robot: route E (PerAction only, from the robot's own loop) or
route F (the full Apexio loop). Read [AGENT_README](README.md) first: its operating rules and stops hold
here, and every **STOP (name)** below is one of them. A robot with no checkpoint of its own starts with
[post-training](post_train.md); a policy that runs but works badly goes to [troubleshooting](troubleshoot.md).

## Phases

Nine phases, each ending in a [phase report](README.md#phases-and-their-reports) that the user confirms
before the next one starts. The tools named in a phase print what its report needs; run them, do not rewrite them. "ROS
step N" is a step of the [ROS client README](../../examples/clients/ros/README.md); a robot with its own client
does the same through its `read` / `apply` (`examples/clients/minimal_loop.py`).

1. **Plan.** [Clarify the goal](#clarify-the-goal), steps 1 to 4 and 7. Measure the link between every two machines
   that talk over the network: `tools/check_link.py rtt HOST` (round trips, losses), `sink` on one machine and
   `throughput HOST` on the other, and `need --cameras N --size HxW --fit HxW` for what each hop carries; wired or
   Wi-Fi (all on one machine: no link to measure, say so). Look for a robot that is live already
   ([A live robot nearby](#a-live-robot-nearby)). Report: route E or F, the client, which process runs on which
   machine with each `host:port`, the link numbers next to the bandwidth each hop needs
   ([Which layer runs on which machine](#which-layer-runs-on-which-machine)), any live robot driver found and how
   this run stays off it, who is at the e-stop. Ends at **STOP (plan)**, and **STOP (destructive)** for a port bound
   off loopback.
2. **The checkpoint, offline.** [Stages 1 and 2](#before-the-robot-moves): `tools/inspect_server.py HOST:PORT`, then
   `tools/evaluate_open_loop.py`. Report: the checkpoint by name and why that one (`rel_hold` of the kept steps), the server's
   `/info` (`checkpoint`, `inference`, whether `data` is there, what the actions are: `data.action_lead_s` per field,
   0 for the next state, the collecting controller's delay for a command), the handshake's layout and cameras, the
   open-loop table (error, hold, ratio per field), the gripper timing against the recording, the overlay of predicted
   and recorded paths (path).
3. **Discovery.** Step 5 of the clarify list (`tools/inspect_server.py HOST:PORT --instructions --frames demos/`), and
   ROS steps 1 to 3 (another client: its read and send lines, shown).
   Report: the inventory (topic, type, rate, stamp, units, role), one saved frame per camera, the data's
   conventions (units, ranges, fps, per-step q99.9: from `/info`'s `data`, the dataset only when it is null), the
   instructions with their episode counts and first frames. Ends at **STOP (task)**, with the user confirming each
   topic's role.
4. **Mapping.** Step 6 of the clarify list, ROS steps 3b and 4. Report: the mapping table (server field, topic, type,
   joint names, units, conversion), any message kind added to `messages.py` with its test, and per gripper the logic
   designed from the data's grasps ([The gripper logic](#the-gripper-logic): the grasps table, the logic, each value's
   source). Ends at
   **STOP (mapping)**; the config is written after it.
5. **Bring-up, nothing moves.** The config written and loaded, ROS step 5 (`--probe`), the server started with
   `APEXIO_PERACTION_TIMING=1` (for the split below; say so in the report); route F:
   control and the hub with a zero client first (its step 3). Report: the `--probe` lines (rate, stamp source, age
   and offset per source; the clock offset between machines), the server's start-up line and handshake, requests
   timed end to end before the client connects (`tools/check_link.py policy HOST:PORT --size HxW --replan R`: wall
   time and the server's `latency_ms` against the chunk and `replan_steps / rate_hz`) **and split by stage**
   ([Where the time goes](#where-the-time-goes): outside the server, unpack, preprocess, policy, pack, the largest
   one named, each against its budget),
   the client's start-up checks against `/info` (instructions, limits) with every warning, every listening socket
   with the address it is bound to (`ss -ltnp`: the address, not the profile, says what the network can reach);
   route F: `/readyz`, control's `/info` on `health_port`, `meta.policy_capabilities`. A check that failed and was
   fixed (a NaN from the zero client, a wrong unit) is reported with the failure and the fix, not only as passed.
   Ends at **STOP (publish)** for the first `--hold`.
6. **Command path.** [Stage 3](#3-the-command-path-without-the-policy), ROS step 6. Report: the driver subscribes,
   the drift while holding (over how many seconds), the gripper opened and closed by hand in the data's units, the
   e-stop topic tested; route F: the console's e-stop, hold and release each answered with `status: ok`.
7. **Dry run.** [Stage 4](#4-live-observations-nothing-published), ROS step 7: serial, `dry_run: true`, `record` and
   `record_frames` set, a minute of requests; `examples/clients/ros/report.py` and `tools/render_action_overlay.py record` on it. Report:
   every item of stage 4 with its value (frames as sent, z-scores, the first action's jump per field against q99.9,
   repeatability, the overlays, the prompt's `repr`), the client's step-1 checks against `/info` (state ranges, start
   pose, camera aspect), the 5 s line (0 published, stale, starved), the request latency's median and maximum against
   the chunk's duration, **split by stage** as the robot's own client sees it ([Where the time
   goes](#where-the-time-goes), from the record), and whether it agrees with phase 5's. Route F also brings up the
   rest of the loop here, still publishing nothing ([F. Connect a robot to the full Apexio
   loop](#f-connect-a-robot-to-the-full-apexio-loop), step 4): the trigger, the cognition_sys2 and the console, each
   listening socket checked as in phase 5; `trigger.signal` over a quiet minute and over a disturbed one (someone
   walks into view) against the thresholds; one wake with its decision in the journal (`APEXIO_CALL_RECORD_DIR`); the
   recording in `hub.recording.dir`. Ends at **STOP (first motion)**.
8. **First motion, serial.** [Stage 5](#5-the-first-motion), ROS step 8: a few chunks, the three curves
   (`examples/clients/ros/report.py --out`), then the whole task. Report: what ran and how it ended (success, or stopped by whom
   and why), the three curves (path), the interval between applied actions (median, jitter) against the learned step,
   any limit hit, the request latency split by stage again (a moving robot, other processes and heat change it: say which
   stage grew since phase 7), and per moving field the tracking delay (`tracking_delay_ms`, over a few runs) with the lead it
   gives (it minus `action_lead_s`) and the `boundary_step` without it
   ([Timing](troubleshoot.md#4-timing-and-chunk-execution)). Ends at **STOP (publish)** for parallel, with the
   proposed `tracking_delay_s`.
9. **Parallel.** ROS step 9. Report: the 5 s line (latency against `replan_steps / rate_hz`, the replan in effect,
   stale actions per chunk, the lead in effect), the latency split by stage against that budget, `boundary_step` and `missing_lead_steps` per moving field, success
   against the serial reference; then
   [Reporting back](README.md#reporting-back).

With no robot connected yet, phases 1 to 5 and 7 run against a recorded body
([Without the robot: a recorded body](#without-the-robot-a-recorded-body)); phases 6, 8 and 9 wait for the robot, and
the first-motion stop then guards the switch from the recorded body to the robot.

## Where the time goes

A latency number alone says a request is too slow, not what to change. Phases 5, 7, 8 and 9 report it stage by stage, so
a problem shows up in bring-up, not on the robot. Each stage with its median, p90 and maximum, the one that takes most
named, and the budget the whole must fit: the chunk's duration `count / control_fps` in serial, `replan_steps /
rate_hz` in parallel.

| Stage | Where it is measured |
|---|---|
| Camera: how old the frame is when it is sampled | `--probe`'s `age` and `off` per source (phase 5) |
| Client: resizing to `image_size`, encoding | route E: `latency_split_ms.fit` of `examples/clients/ros/report.py`; route F: control does it inside `policy.infer`, not split out |
| Network and both codecs | `tools/check_link.py rtt` (the link alone); the `network + client encode / decode` line of `check_link.py policy` (wall time minus the server's total); route E record: `latency_split_ms.network` |
| Server: `unpack`, `preprocess` (`decode`, `resize` per camera), `policy` (`prefix`, `denoise`, ...), `pack` | `tools/check_link.py policy` against a server run with `APEXIO_PERACTION_TIMING=1`; route E record: `latency_split_ms.stages` |
| Wait: the request thread starting, the control loop noticing the reply (up to a step) | the record's `latency_split_ms.wait` (route F's record splits `send` / `wait` only: control's side is `apexio inspect ... timeline`) |
| Chunk alignment: actions already past when the chunk arrives | the 5 s line (`skipped`), `skipped_per_chunk` |
| Controller tracking | `tracking_delay_ms` (phase 8) |

* The server's split is measured once, before the client connects (phase 5): it serves one client, so run
  `check_link.py policy` while nothing else is connected. On route F control's own view is `policy.infer` in
  `apexio inspect ... timeline` (and `wire.parse`, `obs.put`, `lock.wait`, `policy.write`, `lane.sample` around it): it
  holds control's resize, the network and the server's whole share, so phase 5's split of the server is what
  divides it.
* `APEXIO_PERACTION_TIMING=1` synchronizes the GPU at every stage, so the total runs slightly above an untimed server. Report
  whether it was on; for a final untimed number, restart without it.
* In the record, `latency_ms` = `fit` + `send` + `wait`, and `send` = `network` + `server` (route E, with the
  server's timing on). Without `APEXIO_PERACTION_TIMING=1` the split stops at `fit` / `send` / `wait`.
* A request that misses its budget, or one stage that takes most of it, is a finding of the phase that measured it:
  name the stage and ask, do not carry it on to the first motion.

## Clarify the goal

Ask in rounds until the route, every input it needs and its stops are settled; clarifying ends at **STOP (plan)**.
A step marked **STOP** is asked when it is reached, with its evidence, not up front.

1. **The policy.** Which robot, and what should drive it?
   * a PerAction run directory trained on this robot's data: its path. Read its `config.yaml` (the embodiment's fields
     and cameras, `data.data_root`) and confirm with the user that it describes the robot. With the server
     already running on another machine, `curl http://HOST:PORT/info` reports the same without the files
     ([Server info](../protocols/policy.md#server-info)): the checkpoint served, the embodiment, the training data;
   * only demonstrations: [post-train](post_train.md#post-train-on-the-users-data) first, then come back. The pretrained
     checkpoint does not drive a new robot as it is: post-training gives it the robot's fields and cameras;
   * no demonstrations: collecting them is not covered here; say so and stop;
   * another policy (pi0, OpenVLA, their own): [route H](extend.md#h-put-another-policy-behind-apexio).

   An AgiBot G2 has a complete setup: `examples/robots/agibot_g2` and `examples/clients/ros/configs/g2.yaml`.
2. **How much of Apexio.** Actions only (route E: the robot gets action chunks), or the full loop (route F: the
   trigger, the cognition_sys2, the console, recordings; it needs an OpenAI-compatible multimodal endpoint and the
   name of the env var with its key). Recommended: actions first; with the ROS client the full loop later reuses the
   same config (`backend: control` and a profile).
3. **The robot client.** Is there already a program that reads the robot's sensors and sends its commands in a loop
   (the vendor's demo, the script another policy runs in)?
   * yes: its path. Read it, find where it reads observations and where it sends commands, show the user those lines
     and confirm. The adapter is `examples/clients/minimal_loop.py` with `Robot.read` / `Robot.apply` filled in;
   * no, ROS 2 or ROS 1: `examples/clients/ros`. Check `ROS_DISTRO` and the topic list yourself on the machine
     the client will run on; on Noetic, ask which of the ROS README's two ways to Python >= 3.10 the user wants;
   * no, a vendor SDK: its path or docs; a client on the ROS-free core of `client.py` (`ObservationSynchronizer`, `RosClientRunner`).
4. **Machines: settle which layer lands on which one**
   ([Which layer runs on which machine](#which-layer-runs-on-which-machine)). Where the robot client runs (the
   robot's computer, a workstation on its network), where `apexio-peraction serve core` runs (check its GPU and driver there),
   and for route F where `apexio control` runs. The common case is a GPU machine elsewhere on the LAN: `server:` /
   `policy.url` point at it and the serve binds the interface address. Ask whether the link is ethernet or Wi-Fi
   (what that costs depends on which hop crosses it, see that section), and confirm the segment those ports sit on
   (they have no auth).
5. **STOP (task): the data's conventions, and the first task.** The server's `/info` has them under `data` (units
   and ranges, fps, per-step motion, the instructions with their episode counts, a demonstration's first head frame
   for each at `frames[].url`; `tools/inspect_server.py HOST:PORT --instructions --frames demos/`); ask for the training
   dataset (`data.data_root`) only when `data` is null, and read it as in the ROS README's step 3. List the
   instructions with their episode counts and first frames, and ask which to run first (recommended: the one with the
   most episodes). `data` describes the dataset `apexio-peraction data export-deploy-info` read; when that is not the run's
   `data.data_root` (a subset, another copy), its counts and ranges are that dataset's: say so, and give no
   training count you did not read from the training data. Write the chosen text back as its Python `repr`, so a trailing space or a look-alike character shows:
   that string, byte for byte, is what the client sends (`instruction` / `tasks`). A paraphrase, a translation or a new
   task is off distribution: say so before using one. The scene is set like that frame; text and scene come back at
   [the first-motion stop](#5-the-first-motion). On route F the texts sent are the profile's `skills.<id>.text`
   (what a `set_goal` of the cognition_sys2 or the console starts) and, with `task_mode: passthrough`, what the
   operator types: show every skill text the run can send next to the training text it matches, byte for byte.
6. **Discovery, then the mapping.** For a ROS robot, run the ROS README's steps 1 and 2 yourself (read-only). Show
   the inventory with the role you think each topic has, save one frame per camera for the user to look at, and ask
   what you cannot tell (which camera is which, whether a command topic's controller interpolates). Then
   **STOP (mapping)**: the mapping table (server field: topic, type, joint names, units) and each gripper's logic
   ([The gripper logic](#the-gripper-logic)), and only after the answer the config.
7. **Safety.** Who is at the e-stop, the robot's own speed and joint limits on, a start pose like the
   demonstrations' first frames. Then [Before the robot moves](#before-the-robot-moves), stage by stage, through
   **STOP (publish)** and **STOP (first motion)**: never start the robot directly.

Ends in route E or F: for the ROS client, its README's steps 4 to 9.

## Which layer runs on which machine

Settle this before writing any config: it decides every `host:port` in it, whether the images have to be shrunk
first, and which ports end up on the network.

| Process | Usually on | Connects to | Listens on |
|---|---|---|---|
| robot client (the ROS client, `minimal_loop.py`, a vendor client) | the robot's own machine | `apexio-peraction serve core` (E) or `apexio control` (F) | nothing |
| `apexio-peraction serve core` | a machine with a GPU | -- | `127.0.0.1:8848` (`--host` / `--port` override), no auth |
| `apexio control` | robot side | `policy.url`, the serve | `127.0.0.1:9000` (Robot Protocol v2) and `health_port`, both on `control.host`, no auth |
| `apexio hub` | **the same machine as control** | control's `stream_port` (bound to loopback in code) | `127.0.0.1:9100`; `0.0.0.0` to reach it from elsewhere, with `hub.tokens` |
| `apexio trigger` | next to the hub | the hub | nothing |
| `apexio cognition-sys2`, `apexio console` | anywhere that reaches the hub | the hub (`--stream ws://HOST:9100`) | console `127.0.0.1:8800`: it can send e-stops and has no login |

* **One hard constraint**: `apexio hub` runs on the same machine as `apexio control`, whose own stream port is bound
  to loopback in code. Every other hop is one `host:port` in a config; splitting them needs no code change.
* **The GPU machine on the LAN** (the common case): route E points the client's `server:` at it and serves on the
  interface address instead of `127.0.0.1`; route F points `policy.url` at it and keeps control and the hub on the
  robot side. Either way the images cross the network once.
* **Bandwidth, per hop.** One request carries one frame per checkpoint camera (G2: head and both wrists) plus the
  state, 15 times a second. What that costs depends on which hop crosses the network:
  * robot client -> `apexio control` (Robot Protocol v2): full resolution, about 2.8 MB a frame on G2, so about 41 MB/s
    (330 Mbps) at 15 Hz -- tight on gigabit ethernet, impossible over Wi-Fi. Across machines, set
    `image_format: jpeg`, at the cost of JPEG artefacts
    ([Observations must look like the data](troubleshoot.md#5-observations-must-look-like-the-data)).
  * `apexio control` -> `apexio-peraction serve core`: control already applies `fit_image` to the handshake's `image_size`, about
    0.4 MB a frame on G2 and 6 MB/s ([docs/protocols/policy.md](../protocols/policy.md)). This hop needs nothing.
  * robot client -> `apexio-peraction serve core` (route E, no control in between): shrinking is the client's call, so across
    machines it has to call `fit_image` itself or pay the 41 MB/s above.
  * hub -> a console or cognition_sys2 elsewhere: `obs.image.<cam>` is JPEG (quality 85, the live stream is not
    shrunk; `recording.image_long_side` only governs the recording). That path drops the oldest frame when its queue
    fills, so it never puts back-pressure on the control loop.
* **The policy protocol and Robot Protocol v2 check nothing**; both default to loopback. Off loopback, on a network other
  people use, that hands over the robot: bind the interface address, and keep them on the robot's own segment. The hub has
  `hub.tokens`; the Cognition-Sys2 gateway goes through `ssh -L`.
* **Keep the robot client on the robot's own machine** where you can: it syncs observations on the sensor messages'
  own stamps and fills `timestamp_ns` from them. On a workstation instead, the two clocks have to be in sync (chrony
  or PTP) or the ROS client's `--probe` `age` column drifts (ROS README step 5).
* **One serve serves one client**; a second connection gets `busy`. One per robot, one per parallel episode.

## A live robot nearby

"The robot is not connected" is a statement about this run, not about the machine. Before anything here publishes,
look for a robot that is live already on the machines the client and the tools run on: a vendor driver or runner
process (`ps`), its connections to the robot's network (`ss -tnp`) and, for ROS 2, its `ROS_DOMAIN_ID` and
`ROS_LOCALHOST_ONLY` (`/proc/<pid>/environ`; ROS 1: `ROS_MASTER_URI`). A shell opened on that machine often has the
same domain set. Anything published on that domain reaches the robot: `ros2 bag play` of a recording (it replays the
command topics too), a test publisher, the ROS client before **STOP (publish)**. Report what you found at
**STOP (plan)** with how this run stays off it (another `ROS_DOMAIN_ID` with `ROS_LOCALHOST_ONLY=1`, or no ROS at
all), and who is near that robot; with nobody there, use no ROS.

## Without the robot: a recorded body

With no robot connected yet, a recorded episode can stand in for it: its frames and states go in as the robot's,
the actions come back and are only logged. That exercises everything up to the robot's actuators (the client's
sync, units and limits, control, the hub, the trigger, the cognition_sys2, the console, recordings) and nothing
after them: the replayed state does not follow the actions, so it says nothing about tracking, timing on the robot or
whether the task succeeds.

* **The body.** `examples/clients/ros/replay.py` with the ROS client's config: one LeRobot v3 episode in place
  of the topics, looping, and the client as it is (`--probe`, serial or parallel, limits, grasp, `record` and
  `record_frames`, the 5 s line); no ROS node starts and its publish goes nowhere
  ([its README](../../examples/clients/ros/README.md)). With your own client, a `minimal_loop.py` `Robot`
  whose `read` returns the episode's next frame and whose `apply` only logs; it has no `--probe`, 5 s line or
  `record`, which phases 5 and 7 report.
* **Units.** The dataset is in the data's units; route F's client sends robot units (`control.layout.gripper`
  converts them, G2: data 0 .. 1 is robot 0 .. -0.9: `replay.py --gripper r_aperture=0,-0.9`), route E's sends the
  data's (`replay.py` reads the config's `units:` backwards).
* **The zero client** of route F step 3: pose fields need a valid rotation (`rot6d` `[1, 0, 0, 0, 1, 0]`); all zeros
  make the server's relative pose NaN and control answers `policy actions must be finite`.
* **Skills.** A skill's `start_pose` makes control wait until the measured state reaches it, which a replay never
  does: leave start and end poses out while the body is a recording.
* **Its seams.** A replay that loops jumps at the episode's end; until the first goal control holds the pose it
  latched last (the zero client's, when that ran before): leave both out of the per-step numbers.
* **What it is not.** The episode is from the dataset: unless it was held out of training (compare the run's
  `data.data_root` with the dataset's own metadata), the numbers are optimistic. Phases 6, 8 and 9 need the
  robot.

## A robot client and an adapter

E, F and G connect a robot in two layers ([examples/README.md](../../examples/README.md)): a **robot client** (the
robot's own, the tool's environment loop, or `examples/clients/ros` when a ROS robot has none) and an **adapter**
from it to a protocol: the policy protocol to `apexio-peraction serve core` (E, G) or Robot Protocol v2 to `apexio control` (F). Find out first
whether the user has a client; it decides most of the work.

## The gripper logic

What the client sends a gripper is a decision for this robot and its tasks: designed from the training data, shown
at **STOP (mapping)** and written only after the answer. It is not a default carried over from an example or another
robot's client. Two facts make it necessary:

* A gripper's action that is the next state is where the fingers stopped on the object, not how hard to close: a wide
  object holds at a low level, a thin one at a high level, and sending that level back squeezes nothing. A recorded
  command (the trigger of a teleop, [What `action` is](troubleshoot.md#9-data)) carries the squeeze itself.
* The model's command around a grasp wavers more than the demonstrations did: short dips while carrying, a close
  that creeps up, a release it plans a few steps ahead and then postpones chunk after chunk.

Work through it per gripper:

1. **The data's grasps.** `tools/inspect_server.py HOST:PORT --grippers` (from `/info`'s `data.gripper_grasps`;
   `apexio-peraction data export-deploy-info` writes it for an older run): per instruction, the level each grasp holds at (closedness, 0
   open .. 1 closed), how steady it is, how long closing and opening take, and each hand's speed meanwhile. A gripper
   that never moves in the data, or whose tasks hold nothing, needs no logic.
2. **What the model makes of it.** In the dry run's record: the command's level while it holds, its dips (how deep,
   for how many steps) and whether its chunks plan a release ahead of executing it (the gripper field's three curves,
   `examples/clients/ros/report.py`; in a dry run its `gripper` counts the commands the client would have sent, `dry_run`).
3. **The logic, a reason for every value.**
   * None, the model's command as it is, when the actions carry the squeeze (a recorded command) or the gripper's own
     controller grips by force.
   * Otherwise events (the ROS client's `grasp`). Close when the command crosses up through a level below every
     task's hold level and above an open gripper's noise, confirmed by the chunk's next planned steps
     (`close_above`, `confirm`), to the closed limit: the object stops the fingers (less grips more weakly; check a
     fragile object). Hold through everything above the open threshold. Open when the command crosses down through a
     share of the hold level (`open_below`, at least `open_floor`: a wide and a thin object hold far apart, so one
     fixed level suits only one of them), confirmed the same way, and only while the hand moves no faster than the
     demonstrations' did at their releases (`hand`, `still_mm_s`). No new grasp for a moment after a release
     (`lockout_s`).
   * `open_on_plan` (release once that many chunks in a row planned it, the hand still) only when a record shows the
     model postponing a release it plans, and with the user's yes: it decides for the model, and a pause mid-transport
     would drop the object.
   * The ROS client's `snap` (the G2 client's one-sided hysteresis) closes only past its threshold, which a wide
     object's hold may never reach.
4. **Show it at STOP (mapping):** the grasps table, the model's levels, and the logic with each value next to the
   number it came from. At start the client warns where a threshold misses a task's hold level, and where the data
   grasps with a gripper that has no logic decided. A value taken from an example (the commented `grasp` of
   `examples/clients/ros/configs/g2.yaml` is the G2 demo tasks') names that example as its source and the number of this
   data that still supports it; one this data does not support is redesigned.
   The `grasp` and `snap` logic lives in the ROS client; another client implements its own, or sends the model's
   command as it is.
5. **Check it on the robot.** After each run, `examples/clients/ros/report.py`'s `gripper`: the closes and opens the task needs,
   no grasp again within a second of a release, the measured level while closed. A release that never comes is the
   model's; the record shows whether its chunks planned one.

On one G2 a cup held at 0.54 and a cloth at 0.86 of the way: a snap at 0.67 never fired on the cup, and on the cloth
the model kept planning its release nine steps ahead without ever reaching it.

## E. Drive a robot with PerAction only

Source of truth: [docs/protocols/policy.md](../protocols/policy.md). Use this when the user wants actions, without
Apexio's control, trigger or Cognition-Sys2.

**Layers**: the robot client is the user's own, with `examples/clients/minimal_loop.py policy` as the adapter (the
loop around the calls below: chunk alignment, stale actions skipped); a ROS robot without one uses
[examples/clients/ros](../../examples/clients/ros/README.md) with `backend: policy`, both layers in one (sync,
chunk alignment, limits, units, dry run).

```bash
apexio-peraction serve core --checkpoint-dir RUN_DIR --host 127.0.0.1 --port 8848    # binds once the model is loaded and warmed up
```

With the client on another machine ([Which layer runs on which machine](#which-layer-runs-on-which-machine)):
`--host` is this machine's address on the interface facing the robot (not `0.0.0.0`, which offers the port -- which
has no auth -- on every interface), and the client's `server:` points here. Binding off loopback is a
**STOP (destructive)**: name the address and the network it opens the port to.

```python
from apexio.wire.policy import PolicyClient, fit_image
client = PolicyClient("127.0.0.1:8848")
pong = client.handshake()                 # layout (dims, fields), cameras, image_size, control_fps of the checkpoint
h, w = pong["image_size"]
client.send({"type": "reset"})            # at every new episode / instruction
reply = client.send({"type": "obs", "instruction": instruction, "state": state, "count": 15,
                     "images": {cam: fit_image(rgb, h, w) for cam, rgb in frames.items()}})   # keys: pong["cameras"]
actions = reply["actions"]                # count x action_dim, then query again
```

* `instruction` is the text the user confirmed (step 5 of [Deploy on a robot](#deploy-on-a-robot)), byte for byte
  from `meta/tasks.parquet`.
* `state` is in the training dataset's order and units; actions come back in the same units. Where the robot's
  native units differ from the dataset (G2's grippers are 0 .. -0.9 on the robot, 0 .. 1 in the data), convert on
  the robot side, as `control.layout.gripper` does in route F.
* Images are HxWx3 uint8 RGB (or JPEG / PNG bytes) keyed `<camera>_camera`. On one machine `fit_image` is optional;
  across machines the bandwidth makes it necessary
  ([Which layer runs on which machine](#which-layer-runs-on-which-machine)).
* One server serves one client: a second connection gets `busy`. Run one server per robot or per parallel episode.
* `--compile-enabled=false` skips the CUDA graphs (a shorter warm-up before the port opens); `--num-denoise-steps N` trades speed for quality;
  `apexio-peraction serve cognition-sys1` plus `--cognition-sys1-url` moves Cognition-Sys1 to another GPU.

**Done when** the handshake matches the robot, the replies have the right shape, and, after **STOP (first motion)**,
a slow, supervised run on the robot looks right.

### Review

Often wrong:

* BGR frames: OpenCV and many camera SDKs deliver BGR. The policy still runs on them and silently does worse.
* Camera keys swapped (left / right wrist), or a camera key the checkpoint does not have.
* State in the robot's native units or order instead of the dataset's
  ([route D](post_train.md#d-post-train-on-a-new-robot)'s conventions).
* No `reset` at a new episode or instruction: the cognition_sys1 keeps the previous episode's first frame and prompt.
* A prompt that is not the confirmed training text: a paraphrase, a translation, a placeholder left in.
* A `count` larger than the checkpoint's chunk (15 in the packaged recipes).
* Inference plus transport slower than executing a chunk, so the robot stalls between chunks.
* A gripper logic copied from an example or another robot's client instead of designed from the tasks' grasps: a
  threshold above a wide object's hold never fires, one decided on a single step chatters, a release while the hand
  still moves drops the object ([The gripper logic](#the-gripper-logic)).

Must check:

- [ ] [Before the robot moves](#before-the-robot-moves), stages 1 to 5 in order, each with its evidence shown.
- [ ] Save one frame exactly as sent and look at it: right camera, right colours.
- [ ] The first returned action is close to the current state on joint and pose fields. A large jump means a units,
  order or frame mismatch: do not send it to the robot.
- [ ] A dry run with the robot's actuation disabled: log state and actions for a minute and compare.
- [ ] `reply["latency_ms"]` plus the round trip is below `count / control_fps` seconds; `APEXIO_PERACTION_TIMING=1` breaks it
  down per stage (`tools/check_link.py policy` prints the split: [Where the time goes](#where-the-time-goes)).
- [ ] The first motion on the robot is slow, short and supervised, with the e-stop in reach.
- [ ] The chunk is aligned to the inference latency (actions already in the past are skipped) and led by the
  controller's measured tracking delay, and actions are applied at the learned rate; see
  [When it runs but works badly](troubleshoot.md#when-it-runs-but-works-badly), sections 3 and 4.
- [ ] The gripper path is checked by hand (open, closed, units converted once) before the policy drives it (section 6
  there).
- [ ] Each gripper's logic was designed from the data's grasps (`tools/inspect_server.py --grippers`) and confirmed at
  STOP (mapping); after the first runs, `examples/clients/ros/report.py`'s `gripper` shows the closes and opens the task
  needs and no grasp again within a second of a release.
- [ ] If it runs but performs badly, work through that section in order before touching the model.

## F. Connect a robot to the full Apexio loop

Source of truth: [examples/robots/agibot_g2/](../../examples/robots/agibot_g2/README.md#run), [docs/reference/profile.md](../reference/profile.md),
[docs/protocols/robot.md](../protocols/robot.md).

**Layers**: the robot client is the robot's own, with `examples/clients/minimal_loop.py control` as the Robot Protocol v2
adapter, or [examples/clients/ros](../../examples/clients/ros/README.md) with `backend: control` when a ROS
robot has none (step 2).

**Needs**: a checkpoint for the robot's embodiment ([route D](post_train.md#d-post-train-on-a-new-robot)), a process on
the robot that can send state and camera frames at the control rate and apply actions, and an OpenAI-compatible
reasoning model endpoint.

1. **Profile**: copy `examples/robots/agibot_g2/profile.yaml` and, after **STOP (mapping)**, rewrite `control.layout` for
   the robot. `state_fields` and `model_action_fields` use the embodiment's field names and dims in the same order;
   each camera has `policy_name: <camera>_camera`; `gripper` gives the state / action indices and the robot units of
   open (model 0) and closed (model 1); `base` only for a mobile base. Start with `skills: {}` and
   `task_mode: passthrough`; add skills (start / end poses are site calibration) once the loop runs.
2. **Robot client.** A robot driven over ROS topics:
   [examples/clients/ros](../../examples/clients/ros/README.md) with `backend: control` (and its
   `profile.yaml` as the profile's starting point) is this client. A robot with a client of its own gets an adapter on
   `apexio.wire.robot.client.WebSocketClientTransport` (numpy, msgpack, websockets, pillow only): start from
   `examples/clients/minimal_loop.py control` (the loop, with `Robot.read` / `Robot.apply` to fill in); `Runner` in
   `examples/clients/ros/client.py` adds sync, limits and e-stop. Per request:
   `client.predict(ControlRequest(request_id, history=(ObservationFrame(step, state, images, timestamp_ns, executed_action),)))`.
   `step` must strictly increase and `timestamp_ns` must be positive and non-decreasing. Each `predict` runs one
   inference and returns `chunk.actions` (each `{"raw_action", "fields"}`, in wire `action_schema` order) starting at
   `chunk.start_step`; the client chooses how many to execute before the next request. `set_goal` sends an instruction
   (or an operator sends it from the console).
3. **Bring-up without the robot**: run the client with zero images and states of the right shape against control,
   as `tests/apexio/test_control_cli.py` does; with `minimal_loop.py`, a `Robot` whose `read` returns them and
   whose `apply` only logs. Against a real checkpoint the pose fields need a valid rotation, and a recorded episode
   is a better body than zeros ([Without the robot: a recorded body](#without-the-robot-a-recorded-body)).
4. **Start**, on the machines settled in step 4 of the intake
   ([Which layer runs on which machine](#which-layer-runs-on-which-machine)): robot side `apexio control`,
   `apexio hub`, `apexio trigger` -- the hub belongs on control's machine; `apexio-peraction serve core` on the GPU machine,
   whether that is the same one or another on the LAN, which is only the value of `policy.url`; anywhere that
   reaches the hub: `apexio cognition-sys2` and `apexio console` (the G2 README's "Run"). The hub listens once
   control's stream is up, after the policy's warm-up (`/readyz` 200); the trigger, the cognition_sys2 and the
   console wait 5 s for it and then exit, so start them after the hub's port is listening. The cognition_sys2's key
   goes into the env var its `api_key_env` names, in that process's environment only. Plugins on the hub come after
   this ([route J](extend.md#j-add-a-plugin-or-a-wake-rule)); an external Cognition-Sys2 instead of the cognition_sys2's model
   is [route I](extend.md#i-change-the-reasoning-models).

**Done when** `GET /readyz` on `control.health_port` returns 200, the console (`http://127.0.0.1:8800` in the G2
profile) shows the live stream, `apexio inspect --url ws://127.0.0.1:9100 timeline` shows `policy.infer` per
request, a goal from the console moves the robot (after **STOP (first motion)**), and an unexpected change in the
scene raises an `event`.

### Review

Often wrong:

* Control refuses to start because the checkpoint's field names, dims, gripper dims or cameras differ from
  `control.layout`: read the error and fix the profile, not the checkpoint.
* `gripper.open` / `closed` in the wrong robot units or sign (G2: 0 open, -0.9 closed).
* `timestamp_ns` in seconds or milliseconds; `step` not strictly increasing within a request.
* The client's camera keys are not in `cameras.<cam>.aliases`; BGR frames (route E).
* The hub, the console (e-stops, no login) and the wire port (no authentication) on a network other people share:
  they are meant for the robot's development network; `hub.tokens` is there if you need it.
* No camera named `head` and `trigger.keyframe_cams` not set.
* The trigger thresholds (`state_threshold`, `vision_threshold`) are G2's: on another robot they wake too often or
  never.

Must check:

- [ ] The loop runs with a zero client against control (step 3) before the robot connects.
- [ ] [Before the robot moves](#before-the-robot-moves), stages 1 to 5 in order, each with its evidence shown.
- [ ] `meta.policy_capabilities` in control's log lists the trigger signals expected (`progress`, `state`,
  `vision`); with none, the cognition_sys2 wakes only on its clock.
- [ ] With the robot powered in a safe pose, an e-stop, a hold and a release from the console each get a `report`
  with `status: ok`, and `estop_release` does not resume motion. From its page, or a script on its `/ws` (the ops,
  `input` / `control` / `trigger_config`, are in the docstring of `apexio/console/server.py`).
- [ ] `hub.recording.dir` is set and a recording appears: every later debugging session needs it.
- [ ] `apexio inspect --url ws://127.0.0.1:9100 timeline`: `policy.infer` fits in the control period.
- [ ] `trigger.signal` values over a quiet minute and over a disturbed minute (someone walks in) are on either side
  of the thresholds; retune them in the console before trusting the wakes.
- [ ] Stopping `apexio cognition-sys2` during a task leaves the robot executing its current skill or holding.
- [ ] With skills: every `start_pose` / `end_pose` is reached within its `timeout_s` on site (the `report` goes from
  `preparing` to `ok`).
- [ ] The client executes `chunk.actions[current_step - chunk.start_step]` at the learned rate, and the measured
  camera latency matches the data collection's
  ([When it runs but works badly](troubleshoot.md#when-it-runs-but-works-badly)).
- [ ] The client fills `executed_action` in every frame it published, so a recording holds the predicted, sent and
  measured curves of the three-curve diagnosis (a dry run sends nothing: there it stays empty).

## Before the robot moves

Every mistake in the "Often wrong" lists of [route D](post_train.md#d-post-train-on-a-new-robot) and route E (units,
order, a frame, the gripper direction, BGR, a swapped camera) trains and serves without an error; the robot is where it
shows. So a new checkpoint, client or config never goes straight to the robot. Go through the five stages in order: each
starts only when the one before passed and its evidence was shown to the user. Stages 1 and 2 do not touch the robot;
stage 3, behind **STOP (publish)**, only ever commands it to stay where it is; stage 4 reads it without publishing; the
policy drives it first in stage 5, behind **STOP (first motion)**.

### 1. The training run's output

Nothing here needs the robot. A run that stopped early, and the wrong checkpoint out of several, both look like a good
one on disk.

- [ ] The run reached its budget: the last step in `<run>/metrics.jsonl` is the one the budget implies (`min(max_steps, num_epochs x batches per epoch)`). A run killed
  by OOM or a dead node still leaves a directory that serves.
- [ ] **Choose the checkpoint on evidence.** `serve` loads the *highest-step* `checkpoint_step_<N>.safetensors`, and
  `training.keep_last_k_checkpoints` (1 by default) usually leaves no other. Read the `action_eval` lines of
  `metrics.jsonl`: when an earlier step has a clearly better `rel_hold@<k>`, those weights are already deleted. Report
  that, and let the user choose between the last step and a retrain with `training.save_steps` and
  `keep_last_k_checkpoints` set ([the budget question](post_train.md#post-train-on-the-users-data)).
- [ ] Serve it by name (`--checkpoint-file`) and write that name in the report: "latest" changes when the directory is
  trained into again or resumed.
- [ ] The directory holds `config.yaml`, the checkpoint, `normalization_stats.safetensors` and
  `cognition_sys1_processor/`, and `config.yaml`'s embodiment is the one written for this robot.
- [ ] It holds `deploy_info.json` too (training writes it; for an older run, `apexio-peraction data export-deploy-info` on the training
  host), so the server's `/info` reports `data` and the robot side needs no copy of the dataset.
- [ ] `apexio-peraction serve core --checkpoint-dir RUN_DIR --checkpoint-file ...` starts, and its handshake's `layout` and `cameras` match
  that embodiment.

### 2. Offline, on a recorded episode

Serve the checkpoint and replay a held-out episode (one the run did not train on: compare its `data.data_root`
and episodes with the replayed dataset's, and say so when it trained on it: the numbers are then optimistic) the way
the robot client will send it: frames at the video's own
size (fitted first with `--client-resize` when the client resizes), the raw state, the episode's instruction, a
`reset`, then one `obs` per chunk; action `k` of the chunk for frame `t` is compared with the recorded
`action[t + step * (k + 1) - 1]`. On the machine with the dataset, the robot client stopped (the server serves one):

```bash
python tools/evaluate_open_loop.py --server HOST:PORT --data-root DATASET --episode N --out open_loop/ \
    [--camera cam.yaml --field l_hand_pose_root]          # overlays: see "Projecting the predicted path" below
```

It prints, per action field, the chunks' error, that of holding the last recorded action and their ratio, and for
each gripper where the recording and the chunks cross 0.5; `open_loop/` keeps `report.json`, the chunks and the
overlays for the report.

For the overlays, pick an episode whose hand the fixed camera sees (on the G2 the head camera misses the hand at the
sink's front edge): `evaluate_open_loop.py` prints how many images show none of the path.

Pass: the ratio well below 1 on every field that moves in the episode; the grippers close and open within a few
steps of the recording; the [overlay](#projecting-the-predicted-path-onto-an-image) of the predicted and the
recorded hand paths goes to the same place. A ratio near 1 is a policy that holds still; a field that comes back
offset, scaled or mirrored is units, order, a frame or the gripper direction
([route D](post_train.md#d-post-train-on-a-new-robot)). What fails here is the model, the data or the deploy-side
preprocessing, and no robot run fixes it.

### 3. The command path, without the policy

Before the policy is in the loop at all: this stage needs no server, and an action recorded in stage 4 says nothing
while the path that would carry it is unverified. **STOP (publish)** first: stages 1 and 2 passed, the robot in a safe
pose, who is at the e-stop. Then: `--hold` (the robot stays still), the gripper opened and closed by hand through the
same topic and units, the e-stop topic tested (the ROS client's step 6). With another client, the same three through
its `apply`.

### 4. Live observations, nothing published

The robot client in dry run (the ROS client's `dry_run: true`, its step 7; `minimal_loop.py` with an `apply` that
only logs), the robot still in a start pose like the demonstrations' first frames, the scene set for the first task.
Over a minute of requests:

- [ ] The frames as sent, saved (the ROS client's `record_frames`) and shown to the user: the right camera under each
  key, RGB, current (someone waves a hand in view: the next saved frame shows it).
- [ ] The state in the data's units and inside its range: no |z| > 3 in the z-score check of
  [Normalization](troubleshoot.md#8-normalization) (`tools/inspect_server.py HOST:PORT --check-state state.json` from
  another machine), and no step-1 warning of the ROS client against `/info`.
- [ ] Every action finite, the grippers in [0, 1] in the data's units.
- [ ] The first action of every chunk within the data's per-step motion of the current state (its q99.9, ROS README
  step 3), on every field. A bigger jump is a units, order or frame error: stop.
- [ ] With the scene still, repeated requests give similar chunks.
- [ ] Every request carries the confirmed instruction: the prompt the client sends (its config, or a log line) is a
  training text byte for byte (`tools/inspect_server.py HOST:PORT --check-instruction "TEXT"` names any look-alike
  character).
- [ ] The [overlay](#projecting-the-predicted-path-onto-an-image) of the predicted hand path on the live head frame,
  for a few chunks with the scene still and again after someone moves the object, goes towards the task's object and
  follows it. A path that ignores the object means the policy does not see what it saw in training (camera, crop,
  colours, a start outside the data's spread).
- [ ] The latency fits the chunk ([Timing and chunk execution](troubleshoot.md#4-timing-and-chunk-execution)).

### 5. The first motion

**STOP (first motion).** Before the policy moves the robot, show the user in one message, and wait for the answer:

* the instruction that will be sent, as its `repr`, next to the training text it was copied from (`/info`'s
  `data.instructions`, or `meta/tasks.parquet`);
* the live head frame next to the first frame of a demonstration of that instruction (`/info`'s `data.frames`): the
  same scene, the robot in a similar start pose;
* stage 4's overlays (the chunk's path and grippers, the light-blue hand now on the real gripper), with the scene still
  and after the object was moved, and the question: is this where the hand should go, and how it should turn and
  close, for this task?
* stage 4's numbers: the first action's jump per field against the data's per-step q99.9, the state's z-scores, the
  latency.

An overlay that could not be made is reported as not run, with what it needs (intrinsics, extrinsics, forward
kinematics); the user decides on that gap explicitly. A path that misses the object ends the stop with a no: back to
stage 2 and [When it runs but works badly](troubleshoot.md#when-it-runs-but-works-badly), not to the robot.

After the yes, with the robot's own limits on and someone at the e-stop: serial mode, the client's per-step `limits`
set (about 1.5 x the data's per-step q99.9), the confirmed instruction, a run of a few chunks, then stop (the ROS
client has no step count: the person at the e-stop, or Ctrl+C, ends it). Before the next run, plot what was sent
against what was measured (the [three curves](troubleshoot.md#2-diagnose-with-three-curves):
`examples/clients/ros/report.py rec.jsonl --config CONFIG.yaml --out report/`): the arm followed the commands, and the
commands were the chunks. Then the whole task in serial, then **STOP (publish)** with the serial
result, then parallel (the ROS client's steps 8 and 9). Another instruction gets its own dry run, overlay and
**STOP (first motion)** before it drives the robot.

### Projecting the predicted path onto an image

One picture shows whether a chunk goes where the task needs, and checks the pose frame on the way. For a pose field,
the first three dims of every action are xyz, absolute, in the frame of the same-named state field (the server
composes `relative` fields with the state it was sent). It needs a fixed camera's intrinsics `K`, `dist` and the 4x4
transform `T_cam_base` from that frame to the camera's optical frame. Users rarely know either: do not ask for them,
find them. Take the first that works:

* **Intrinsics.**
  1. From the driver or the device: ROS `camera_info` (`k`, `d`; all zeros means uncalibrated), RealSense
     `rs-enumerate-devices -c`, the vendor SDK's camera parameters.
  2. From the camera's model and its datasheet field of view at the mode it streams (`render_action_overlay.py camera --fov`,
     `dist` zero). Find the model first (`lsusb`, `v4l2-ctl --list-devices`, the driver's node name); ask the user for
     it only then (a photo of the label will do). These are nominal values: say so in the report.

  `K` belongs to one resolution: for a `w x h` frame of the same aspect, scale `fx`, `cx` by `w / W` and `fy`, `cy` by
  `h / H`. Another aspect is a crop, which shifts `cx`, `cy` too.
* **Extrinsics.**
  1. From TF, when the robot's URDF has the camera: `tf2_echo <camera>_optical_frame base_link` (ROS 1: `tf_echo`).
  2. From the URDF or the vendor's mount drawing.
  3. Estimated from the robot's own frames (`render_action_overlay.py fit`). Pick 6 to 10 frames, from the dataset or live, with
     the hand at different places and depths. Mark the hand's tool point in each and show the user the marked frames
     to confirm the marks. The 3D points are the measured hand poses of the same frames (`points.json` takes the 9-D
     pose and moves it by `tcp`). A reprojection error of a few pixels, also on frames left out of the fit (the tool
     prints both), is enough for this check. The fit needs `K` first: marks bunched in one part of the image cannot
     tell a wider lens from a camera further back (on a G2 head camera, 12 marks within 30 cm fitted every field of
     view from 60 to 90 degrees within 2 px), so spread them over the image, and check the camera's position the fit
     prints against the URDF.

* **The scene and the gripper** (optional, in the same camera file): `table_z`, the table's height in the pose frame
  (the measured hand's z when it touches the table), for shadows and drop lines; the gripper's `approach` axis (the
  tool axis pointing at the object), `jaw` axis (the one the fingers open along), `max_open` (m) and `tcp` (m, how far
  along `approach` the point between the fingertips lies from the pose's origin: 0 when the pose is that point, about
  the gripper's length for a wrist or flange pose), read from the robot's URDF or tool frame, and confirmed by the
  check below.

`tools/render_action_overlay.py` does the rest (its docstring has the file formats):

```bash
python tools/render_action_overlay.py camera --size 640 480 --fov 87 58 --tf X Y Z QX QY QZ QW \
    --table-z 0.75 --approach z --jaw y --max-open 0.08 --tcp 0 --out cam.yaml      # or --intrinsics FX FY CX CY
python tools/render_action_overlay.py fit --camera cam.yaml --points points.json      # no TF: T_cam_base from marked frames
python tools/render_action_overlay.py draw --camera cam.yaml --image head.jpg --paths paths.json --out overlay.png
python tools/render_action_overlay.py record --camera cam.yaml --record rec.jsonl --frames frames/ --info SERVER_HOST:8848 \
    --field l_hand_pose_root --gripper l_hand_pose_root=l_aperture --out overlays/   # one image per chunk of a run
```

A chunk is drawn in 2.5D: a tube along the tool point, purple at its start to yellow at its end and narrower with
distance; a simplified gripper (stem, palm, two fingers) at points spaced along it, showing how it turns and opens,
fading in, the last one solid; the path's shadow on the table and dashed drops to it (height). The hand measured at
the request is a light-blue gripper. `record` draws the three chunks before it faded, a dot at each one's measured
hand: a faded tail bending away from where the next chunk starts is a jump at a chunk boundary.
`tools/evaluate_open_loop.py --camera` draws the recording in green beside the prediction, dashed ties between their same steps
in mm (stage 2).

Check the projection before trusting it: the light-blue gripper is drawn at the measured pose, so it must cover the
real gripper in the image, fingers on fingers and turned the same way. `evaluate_open_loop.py` and `render_action_overlay.py` print how many
images have no path point inside them; when none of them shows the path, the overlays check nothing (the extrinsics,
the pose frame or the field is wrong, or the hand is out of this camera's view): report the check as failed. A camera
file or marks reused from an earlier run name where they came from, and the marked frames are shown again. Off by a constant, the transform or the frame is
wrong; turned or mirrored, the `approach` / `jaw` axes or the rotation convention; fix that first. With nominal
intrinsics, a few pixels off towards the image edges is the lens, not the frame. For joints, the hand positions come
from forward kinematics of each predicted joint vector: the robot's URDF (ROS: the `robot_description` parameter) with a
kinematics library already installed, the vendor SDK's FK, or MoveIt's `compute_fk` service. With none of them, stages 2
and 4 keep their numeric checks; report the overlay as not run. Project into a fixed camera: a wrist camera moves with
the hand.

Draw each chunk on the frame its request was built on. Offline (stage 2) that is the episode's frame `t`. Live, run
the ROS client with `record:` and `record_frames:`: every chunk row of the record names the step it was requested at
(`requested`), and `record_frames` holds that step's images as sent (`<step>_<camera>.jpg`), which is what
`render_action_overlay.py record` pairs. With `backend: control`, the hub's recording holds both (`policy.output`,
`obs.image.<cam>` shrunk to `recording.image_long_side`: `camera_at` scales `K` to it).

