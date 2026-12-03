# When it runs but works badly

[中文](troubleshoot_zh.md)

Read [AGENT_README](README.md) first: every robot run made here goes through its stops like any other.

The simulator numbers reproduce and the real robot does badly: the cause is usually engineering, not the model. A
simulator pauses while the policy thinks, its cameras have no latency and its state is exactly what the data
recorded; a real robot has none of that. Work down this list in order: each step rules out a class of causes
before the next one costs robot time. Each numbered section is a phase: it ends in a
[phase report](README.md#phases-and-their-reports) of what was measured and which causes that rules out,
and the next robot run waits for the user's answer to it.

## 1. Rule out the model offline

- [ ] The in-training action eval on held-out episodes has `rel_hold@<k>` below 1, and the open-loop check of
  [route D](post_train.md#d-post-train-on-a-new-robot) follows the recorded actions. If not, the cause is normalization,
  data or training (sections 8 and 9): stop here.
- [ ] Recorded frames sent the way the robot client sends them (same resolution, same encoding, same `fit_image`) give
  the same chunk as the dataset's own frames. A difference is deploy-side preprocessing.

## 2. Diagnose with three curves

Most guesses about a bad motion (the model, a filter, the controller, the next chunk) can be told apart from one
recording. Over 10 to 20 consecutive chunks of the failing phase, log:

| Log | Tells |
|---|---|
| the model's raw chunk, every step, before any client processing | whether the motion was generated at all |
| what was sent to the robot, step by step, with timestamps | whether smoothing, filters, speed scaling or an early replacement removed it |
| the measured state at the same times | whether the robot followed what was sent |
| per chunk: the images and state sent, and how many steps ran before the next chunk replaced it | whether the rest of the plan ever had a chance to run |

Project all three onto the direction that matters (towards the grasp pose, say, taken at each chunk's start) and
plot the cumulative displacement against time with the chunk boundaries marked. Then:

* The prediction itself is short or reverses: a model or observation cause. Replay the same request offline several
  times first, since one flow sample can mislead, then swap one input at a time (the image from another moment, the
  state shifted) to see which input drives it.
* The prediction is fine and the sent command is smaller: client processing (section 4).
* The command is fine and the measured state lags: the controller or limits (section 11).
* The command steps back at every chunk boundary, by about the arm's speed times its tracking delay, in serial as in
  parallel: the controller's delay is not compensated (section 4).
* Each chunk only ever plays its first few steps: the later steps, where the model may make up an early shortfall,
  never run.

With the ROS client, `record:` holds all three and `examples/clients/ros/report.py rec.jsonl --config CONFIG.yaml --out
report/` draws them per field and dim, chunk arrivals marked, with the numbers beside (latency, skipped actions, the
interval between published steps, the tracking delay, the command's step at each chunk boundary). In [route F](deploy.md#f-connect-a-robot-to-the-full-apexio-loop) most of this is
already recorded: `policy.output`
holds the chunks and `obs.state` the measured state; the "sent" curve needs the client to fill `executed_action` in
every `ObservationFrame`. Not before this curve exists: training longer, retuning filters, reweighting data, or
overwriting the first predicted step with the current state (the first step means "the next step"; overwriting it
changes what the chunk means).

## 3. Observation sync

One observation is every camera plus the state, taken at nearly the same moment, and taken the way the training data
was aligned.

* **Pairing rule.** A common rule: trigger on one camera (the head camera), take for every other camera and the
  state the message nearest in time within a tolerance (around 40 ms at 15 to 30 Hz), and warn when anything is
  older than a stale limit (a few hundred ms). Use capture stamps from the driver or message header, not arrival
  time, and fill `timestamp_ns` with the capture time. Log the spread of stamps within each observation.
* **The same rule as the data.** The converter that built the training set aligned topics somehow (resampled to a
  fixed rate, nearest frame, interpolated state). Deploy reproduces that rule, not a different one.
* **Camera latency.** USB and GigE cameras deliver frames tens to hundreds of milliseconds old, while the state is
  read at once, so the model sees an image older than its state. What matters is that this offset at deploy equals
  the offset in the data-collection pipeline, not that it is zero. Check: command one sharp motion and compare the
  time the state starts to change with the first frame showing the motion, in a deploy log and in a dataset episode;
  check the cameras against each other the same way.
* **Stale buffered frames.** A driver queue returns its oldest frame, not the newest. Drain it or use a latest-frame
  mode.
* **Relative poses.** For `relative` fields the server composes the chunk with the state sent in the request. A state
  read at another moment than the images shifts the whole chunk.
* **No placeholder channels.** A state field filled with zeros because its topic is missing (a base velocity, a
  wrist wrench) tells the model the base is still or the hand unloaded: a distribution shift, not a neutral value.
  A channel that is really unavailable must have been masked in training (`masked_state`).

## 4. Timing and chunk execution

* **Control rate.** The model learns one action per `round(fps / target_fps)` source frames (`target_fps` 15). 30 fps
  data gives 15 Hz; 20 fps gives 20 Hz and 25 fps gives 12.5 Hz, since the ratio is rounded. The robot must apply one
  action per learned step, at that rate: faster or slower makes every motion too fast or too slow.
  Check: log the times at which actions are applied; the interval is the learned step, with little jitter.
* **Inference latency against the chunk.** Action `k` of a chunk is the command for step `k + 1` after the
  observation. With latency `L`, the first `ceil(L x rate)` actions are already in the past when the reply arrives;
  executing them pulls the robot back at every chunk boundary (stutter, back and forth).
  [Route F](deploy.md#f-connect-a-robot-to-the-full-apexio-loop): execute
  `chunk.actions[current_step - chunk.start_step]`. [Route E](deploy.md#e-drive-a-robot-with-peraction-only): skip those
  actions yourself, or request the next chunk early enough that it arrives as the current one runs out. Stopping to wait
  for every chunk is a state the demonstrations never showed. Check: plot commanded against measured joints across a few
  chunk boundaries.
* **Controller tracking delay.** A position controller reaches a command some delay `D` later (one G2: 300 ms, 4.5
  steps at 15 Hz), and every chunk is planned from the measured state, which lags by that much (exactly so for
  `relative` fields, which the server composes with the state sent). What the model learned decides what is left to
  do, in this order:
  1. **What the actions are.** `/info`'s `data.action_lead_s` per field (`tools/inspect_server.py`): 0 when they are the
     next state (`action[t] == state[t + 1]`, section 9), the collecting controller's delay when they are the
     commands it was sent. A chunk of next states says where the arm will be, not what to command.
  2. **This robot's delay.** `examples/clients/ros/report.py` on a serial run: `tracking_delay_ms`, the shift that best aligns
     each sent command (the target for the end of its step) with the measured state; per field that moved, the
     median over a few runs. Measured, not tuned by eye.
  3. **The lead.** Each field by `D` minus its `action_lead_s` (the ROS client's `tracking_delay_s`): execute the
     action that many steps beyond the one the latency alignment picks, linear between two actions, and replan early
     enough that those actions are still in the chunk. Without it, the command steps back by about the speed times
     the missing lead at every boundary, in serial as in parallel and whatever the inference latency, and the arm
     runs slow (half the model's speed on that G2) and backs up there. The lead is a later point of the model's own
     plan, re-anchored on the measured state at every request, so it stays bounded; it builds up from rest and falls
     back while nothing is published, so it never makes the command jump. A limit on `|action - state|` then has to
     allow `1 + lead` steps of motion.

  No margin on top: a lead one step too long runs the arm about 15 % faster than the model and pushes forward at every
  boundary (into the object, in a contact), one step too short about 15 % slower; neither backs up. The delay is
  steady but not exact: on that G2 it was 270 to 340 ms over a dozen runs, longer the faster the arm and starting
  from rest (serial: 390 ms), and it differs per axis; measure it again after changing the controller, its gains or
  the payload. Check: across boundaries `report_recording.py`'s `boundary_step` near 1 (the command went on) and
  `missing_lead_steps` near 0, not 1 minus the delay in steps.
* **Rate conversion.** When the robot's command loop runs faster than the model (a 15 Hz model, a 30 or 100 Hz loop),
  each action is held or interpolated. The conversion must keep the duration: 15 actions are 1 s, whether each is
  sent twice at 30 Hz or resampled to 100 points at 100 Hz.
* **Chunk transitions change the speed.** Blending a new chunk into the running one (a Bézier transition, a moving
  average) replaces the model's timing with the blender's. A transition that takes a fixed 1 s to reach the point the
  model reaches in 0.75 s runs the arm at about 0.75 times the model's speed, and with a new chunk every 100 ms the
  arm only ever plays transitions. Check: compare the commanded speed with the model chunk's own speed. Never add the
  command's lead over the measured arm into the next target, as an offset or by sending the last command as the
  state: the lead then grows chunk after chunk (one setup drove an arm into the table this way); keep it bounded, as
  the tracking-delay lead above is.
* **Per-step limits scale with the rate.** Jump filters and maximum per-step deltas tuned at 15 Hz must be halved at
  30 Hz; velocity limits stay as they are.
* **Latency spikes.** Other processes on the policy GPU (a gate model, a recorder), CPU power saving, Wi-Fi. Check
  `apexio inspect ... timeline` and `lag`, `APEXIO_PERACTION_TIMING=1`, and the control process's wake-up lag on
  `diagnostics.telemetry`.
* **The first requests.** `apexio-peraction serve core` runs its compiled passes once before it opens its port, so the
  first request is not the CUDA-graph capture; after every `reset` the first request still runs the Cognition-Sys1.
  Send a warm-up request before the robot moves (control's `/readyz` waits for its own).

## 5. Observations must look like the data

* **Image geometry.** Every frame is center-cropped to the model's aspect (`image_width:image_height`, 256:192 = 4:3),
  then resized. A camera running at another resolution or aspect than during recording gives another field of view.
  Deploy in the camera mode it recorded in. A dataset re-encoded smaller with the same aspect changes nothing here:
  its `video_size` in `/info` is the stored size, not the camera's.
* **The same camera, mount and settings.** Auto exposure, white balance and focus as during recording; a wrist camera
  remounted a few degrees off is enough to hurt. Check: a deploy frame next to a dataset frame of the same scene
  should be indistinguishable. And RGB, not BGR.
* **Encoding.** Training reads frames from the dataset's mp4 (its codec: `tools/check_data.py inventory`); deploy
  sends raw frames or JPEG. Usually minor; `image_format: jpeg` adds its own artefacts on top.
* **Episode start.** The Cognition-Sys1 reads the first frame after `reset`; training showed it a frame from the first
  2 s of each demonstration. Reset when robot and scene look like the start of a demonstration, not mid-motion or with
  a person in view.
* **Start pose.** The robot's start pose and the objects' placement fall inside the spread of the demonstrations'
  starts. Measure that spread from the data (the first frame of every episode) before choosing test positions.

## 6. Grippers

Grippers break more real-robot runs than any other channel, and every item here trains and runs without an error.

* **Converted exactly once.** The data holds grippers in [0, 1] (direction set by `invert`), the server returns
  actions in the data's units, and the robot side maps them to its driver's units (G2: 0 open .. -0.9 closed). Every
  extra layer that "normalizes" the gripper flips or rescales it again: one double conversion turned "open" into
  "closed". Check: drive open and closed by hand through the same client path before the policy runs.
* **The measured gripper goes back as state,** in the data's units, not the last command.
* **The gripper logic is designed per task.** A client's snap or grasp logic is a decision made from how the tasks'
  demonstrations grasp ([The gripper logic](deploy.md#the-gripper-logic); `tools/inspect_server.py --grippers`), not a
  default from another robot. A threshold beyond a task's hold level (the data closes to 0.6 of the range around an
  object, the threshold sits at 0.8) never fires, even when the model is right; one close to a hold level fires on
  noise; a decision on a single step chatters; a release while the hand still moves drops the object. Check each
  threshold against every task's hold level, and after a run `examples/clients/ros/report.py`'s `gripper`.
* **The closing onset must be in the data.** The label is the next step's aperture. When demonstrations close slowly,
  nearly every sample says "keep the current aperture", and the model learns to close only once the state already
  shows closing. Symptom: the arm reaches the object and the gripper never starts to close; push the object into the
  gripper and it closes. Thresholds and reweighting the closing frames do not fix it; demonstrations with a decisive
  close at the right pose do.
* **Chunk boundaries.** A sample can reopen a closed gripper at the first step of the next chunk. Check: replay one
  closed-gripper request several times; if some samples start open, compare another checkpoint on the same request
  before suspecting the decoding.
* **Site calibration.** Snap thresholds, hysteresis and an extra close offset are calibration of one site and one
  gripper; record them with the results.

## 7. Silent contract errors

Each of these runs without an error and quietly costs success.

* **Rotation representation.** rot6d here is the first two *columns* of the rotation matrix, `[R[:,0], R[:,1]]`;
  rows, or the six numbers interleaved, give a valid-looking but wrong rotation. Quaternions come as xyzw (ROS) or
  wxyz (many libraries). Check: send a known pose (the identity, 90 degrees about z) through the client path and
  compare.
* **Frames.** Each pose in the frame the data used (`base_link` or the map; which hand frame); `flip_rotation` where a
  hand frame is mirrored ([route D](post_train.md#d-post-train-on-a-new-robot)).
* **Units and field order** ([route D](post_train.md#d-post-train-on-a-new-robot)).
* **The instruction, byte for byte.** Use the training text from `meta/tasks.parquet`. Look-alike characters make
  another string: a non-breaking hyphen (U+2011) in "right-hand", curly quotes, full-width spaces. Check
  `instruction.isascii()` and compare with the dataset's text. A paraphrase is off distribution too, more so after a
  small post-training set. The `umt5` Cognition-Sys1 truncates at 256 tokens.
* **Mixed generations.** A checkpoint, its stats and its data come from one conversion. After a contract change (a
  rotation convention, a gripper direction, a field layout) old checkpoints must not meet new data or a new client.
* **Compensation on the wrong path.** Offsets that cancel the robot's steady tracking error belong on the real robot;
  left on during an offline replay they bias the comparison.
* **Image preprocessing in two places.** A client that resizes uses `fit_image` (center crop to the aspect, then
  `INTER_AREA`); a stretch or a letterbox is another picture.
* **Silent fallbacks.** Loaders that catch a shape mismatch and continue with a fresh head, config parsers that drop
  unknown fields, handshake items a server does not report (control logs them and skips the check). PerAction loads
  strictly; wrapper and adapter code may not. Read every start-up warning.

## 8. Normalization

* **Stats.** `data stats` on the same dataset and embodiment as the training run; the run directory keeps a copy and
  deploy reads that copy. Never swap the stats file of a trained run (a resume refuses different stats). A client or
  adapter that normalizes on its own uses the same run directory's stats.
* **Rate in the stats.** `data stats` computes the action stats at `--target-fps` (15) over `--horizon` (15) steps
  and records both in the file; a run whose `data.target_fps` / `num_frames - 1` cut other chunks refuses the
  file: rerun `data stats` with that run's values.
* **Grippers in [0, 1].** `invert` is `x -> 1 - x` and deploy clips gripper actions to [0, 1], so the data must hold
  grippers in [0, 1]. A gripper in metres or degrees trains without an error and then saturates; scale it in the
  converter.
* **The live state inside the training distribution.** Dims that barely move in the data get a std floor of 0.02
  (0.01 for positions). A joint that never moved in the data but sits elsewhere at deploy (another calibration,
  another home pose) lands many std away. Past |z| = 5 the soft tail compresses it, but it is still off distribution.
  Check the live state, `{field: [values]}` in the data's units, against the served run's stats (`invert` applied
  first) and the data's ranges and start poses:

  ```bash
  python tools/inspect_server.py HOST:PORT --check-state state.json
  ```

  Any |z| > 3 at the start pose: fix the robot's start pose or calibration, or collect data that covers it.
* **Outliers.** A few corrupt rows (a joint wrapping by 2 pi, a teleop glitch, a reset spike) inflate one dim's std
  and squash its useful range. Check per dim in the stats: a `max - min` many times `q99 - q01` means a few rows far
  out; find their episodes and fix or drop them. `data stats` prints the smallest std.
* **Degenerate dims.** A dim constant in almost every row that jumps in a few. PerAction's z-score with its std floor
  stays bounded on it; quantile or min-max normalizers elsewhere can blow such a dim up by orders of magnitude (a
  first-step loss of 1e12 in one stack). A dim constant in all the data goes into `masked_state`.
* **Rotations are not rescaled.** The relative-pose rot6d dims are pinned to identity stats; an external tool that
  normalizes them again breaks the rotation.

## 9. Data

* **Idle frames.** Long still segments at the start or end of demonstrations teach the robot to stand still: it
  "freezes" at the start. The RoboTwin converter keeps every frame. Check the share of near-motionless frames per
  episode, and trim.
* **What `action` is.** The command the robot was sent (a teleop target, a leader arm, a controller's setpoint
  topic) is the better action when it was recorded and is usable: it is what the policy has to send, it leads the
  state by the controller's delay so deploy has little left to lead, and a gripper command closes decisively where the
  measured gripper stops at the object. Otherwise the next state, `action[t] == state[t + 1]`, and deploy leads by
  the whole delay (section 4). `tools/check_data.py check` tells them apart per field: the next state, a command
  leading the state by a steady delay, or neither (another frame or units, a delta, an offset, a clipped command)
  ([route D](post_train.md#d-post-train-on-a-new-robot)).
* **Scene and instruction bound together.** When every source pairs one scene with one instruction, the model acts on
  what it sees and ignores the instruction (asked for the cup, it wipes). Include the same scene with different
  instructions and different actions, and check with `training.action_eval.instruction_swap=true`
  ([route C](post_train.md#c-post-train-on-robotwin)).
* **Recovery and interruption.** Reset or recovery data covers only the states it starts from. Stopping from a
  closed gripper or an outstretched arm needs demonstrations that start there.
* **No held-out episodes.** `val_every` (default 30) holds out the episode at rank 15 of every 30 within a task, so a
  task with 15 episodes or fewer has none and gets no `rel_hold`. Lower `data.val_every` for small sets.

## 10. Inference settings

* **`denoise_steps`.** `apexio-peraction serve core` defaults to 4 (`configs/serve.yaml`); the RoboTwin protocol uses 10. The
  in-training action eval reports both (`@10`, `@4`); choose from those numbers and report which one ran.
* **Actions executed per chunk.** Fewer before replanning reacts faster but adds chunk boundaries; it only helps with
  the latency handling of section 4 in place.

## 11. Execution on the robot

* **The low-level controller.** The same controller, gains and interpolation as during data collection. A controller
  running at 100 Hz or more fed 15 Hz targets needs the interpolation the collection setup used.
* **Silent limits.** Velocity or acceleration limits that clip commands make the robot fall behind the chunk; the next
  chunk then starts from a state the model did not plan from. Check the robot's limit logs.
* **Contact force.** A contact task (wiping, pushing) can stall at a high force. A wrist force or torque limit that
  stops the run and moves the arm back protects robot and scene; set it below the force a stall reaches.

## Why something refuses to start

| Symptom | Cause | Fix |
|---|---|---|
| control exits with a policy layout / fields / cameras mismatch | `control.layout` is not the checkpoint's embodiment | make the profile match the handshake (`client.handshake()` prints it) |
| a policy server replies `busy` | it already serves a client | one server per client |
| a checkpoint load fails on `format_version` | not a released checkpoint or a run of this code | use a released checkpoint, or retrain |
| training stops on missing / unexpected keys | strict weight loading | list fresh modules in `training.init_weights_new_prefixes`, or train the pretrained directory's model (`--config-dir $PRE model=$M`) |
| a profile key is rejected | unknown keys are errors | check the spelling against [docs/reference/profile.md](../reference/profile.md) |
| a command gets `rejected` | the issuer lacks authority, or the command is stale / superseded | [docs/protocols/stream.md](../protocols/stream.md#commands) |
| RoboTwin eval hangs waiting for the policy server | `localhost` resolves to the host IP | `POLICY_SERVER_HOST=127.0.0.1` (the default in `eval.sh`) |
| `apexio hub` exits with `Address already in use` on 9100 | another service holds the port (Prometheus node_exporter's default is 9100) | `hub.port=<free port>`, and the same port in `--stream ws://HOST:<port>` (`tools/launch_demo.py` moves off a taken port itself) |

