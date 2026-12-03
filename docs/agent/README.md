# Apexio Agent Guide

[中文](README_zh.md)

For a coding agent working for an Apexio user. A user usually starts with one sentence ("deploy it on my robot",
"post-train a model on my data"); that is a goal, not yet a plan, and it answers none of the stops. Read this page in
full first: the [Operating rules](#operating-rules) hold for every task, and a step behind a stop is marked
**STOP (name)** where it happens. Then open the one guide for the goal ([Pick the guide](#pick-the-guide)), read it
whole before running any of its commands, and work through its phases one at a time, each ending in a
[phase report](#phases-and-their-reports) the user confirms. Read other files only where that guide links to them. Every
step points to the file that is the source of truth; when a guide and that file disagree, the file wins.

## Operating rules

### Facts are yours, decisions are the user's

Find out yourself what can be found: the paths the user gave, `nvidia-smi`, `ros2 topic list`, a dataset's
`meta/info.json`, a run directory's `config.yaml`. Then ask the user to confirm what you found ("this checkpoint
drives 7 joints and a gripper with cameras `head` and `wrist`: is that the robot?") rather than to supply it; a new
user may not know the term but recognises the answer. Ask only for what you cannot find: where private things are
(weights, data, an existing client), physical facts (which camera is mounted where, which way a gripper closes, which
robot on the network is theirs, where the e-stop is), and names rather than parameters (the camera's model, not its
intrinsics: look those up from the device, its SDK or its datasheet, and say which values are nominal). A running
deployment describes itself: `curl http://HOST:PORT/info` on `apexio-peraction serve core`'s port gives the checkpoint served, the
embodiment's conventions and the training data's instructions, ranges and frames
([Server info](../protocols/policy.md#server-info)), and control's `health_port` has `/info` too; read those before
asking for the server's files.

These are the user's decisions, however obvious the answer looks from the data:

* what the model trains on: which signals become state and action, which cameras, which episodes and tasks;
* how each field is read: units, gripper direction, frames, pose100 slots, and so every field mapping;
* what the client does to an action before the robot gets it: each gripper's logic, designed from how the tasks'
  demonstrations grasp ([The gripper logic](deploy.md#the-gripper-logic)), the lead for the controller's
  tracking delay, the limits;
* which instruction a run sends, and the scene it starts from;
* what to spend: converting a whole dataset, training past the debug run, a full eval suite;
* whether and when the robot moves, and who is at the e-stop;
* overwriting or deleting their data, configs or checkpoints, and exposing a port off loopback.

Propose an answer to each, with the evidence and a recommendation, then ask. An obvious decision costs one message to
confirm; a wrong one costs a training run or a robot run. Agents that decided these themselves have trained on every
signal in the raw data, and have driven a robot with an instruction nobody confirmed and a predicted path nobody saw,
until it veered off and hit the e-stop.

### The stops

At a stop you show evidence, ask, and wait for the answer; the commands it guards run only after it. Each route
meets the ones it needs:

* **plan** guards everything beyond looking and the evidence of the stops below. Show the route chain (D, then E,
  say), the inputs and their values, what you will write and run, what the user has to do (be at the e-stop, copy
  weights over), and this route's stops.
* **fields** (post-training) guards converting more than one or two sample episodes and writing an embodiment. Show
  every signal in the source (each HDF5 dataset, bag topic, parquet column, video key) with its shape, rate, range
  and a proposed role -- state, action, camera or drop -- with a reason; the tasks and episodes too. "Everything in
  the data" is no default ([Post-train](post_train.md#post-train-on-the-users-data), step 3).
* **mapping** guards writing a field mapping: an embodiment yaml and its `pretrain_slots`, a converter's field table,
  a client config, `control.layout`, an adapter's field order. Show one row per field with its dims, units and source
  (and pose100 slot) next to the data's ranges, and ask what the data cannot tell. A client config also says what it
  does to an action: per gripper, show the data's grasps per task (`tools/inspect_server.py HOST:PORT --grippers`) next
  to the logic proposed and the number each of its values comes from.
* **task** (deploy) guards putting an instruction into a client config or a request. Show the training instructions
  with their episode counts and a first frame each (the server's `/info`: `data.instructions`, `data.frames`; or the
  dataset's `meta/tasks.parquet`); write the chosen one back as its `repr`.
* **long run** guards converting a whole dataset, training without `training.debug=true`, and a full eval suite.
  Show the checks of the sample or the debug run, the estimate of time, disk and GPUs, and the budget (epochs,
  `save_steps`, `keep_last_k_checkpoints`).
* **publish** guards the first command that reaches the robot's actuators (`--hold`, `dry_run: false`, an `apply`
  that sends, a plugin's first command) and the switch to parallel. Show that the stages before it in
  [Before the robot moves](deploy.md#before-the-robot-moves) passed, with their evidence; ask who is at the
  e-stop.
* **first motion** guards the first run the policy drives, the first run of every new instruction, and the switch
  to an external Cognition-Sys2 (`cognition_sys2.mode=external`, [route I](extend.md#i-change-the-reasoning-models)).
  Show the instruction's `repr` next to the dataset's text, the live head frame next to a demonstration's first frame, the
  predicted paths drawn on the live image, and stage 4's numbers
  ([the stop itself](deploy.md#5-the-first-motion)).
* **destructive** guards overwriting or deleting the user's data, configs or checkpoints, binding a port off
  loopback, and killing a process you did not start. Show exactly what changes.

### Phases and their reports

Each guide lists its phases at the top: what each one does, which checks its report has to carry, and the stop it
ends at. A phase ends in a report, and the report is a stop: the next phase starts only after the user has said the
report is right. The report is where the checks happen: a check counts only with its measured value in the report.
Use this form, every time:

```text
Phase N of M: <name> -- done | failed | blocked
1. Did:     the commands that ran, the files written (paths)
2. Found:   the facts the next phases build on (an inventory, a mapping, the checkpoint chosen), as tables
3. Checks:  one line per check the phase lists: the value measured or the evidence's path;
            passed | failed | not run (and what it needs). No value means not run.
4. Assumed: what you took as true without the user's word (a camera's mount, nominal intrinsics, a unit);
            each one is a question
5. Ask:     is this summary right? Plus the decision of the stop the phase ends at, with your recommendation
6. Next:    what the next phase runs and what it touches (files, GPUs, the robot)
```

A phase that failed or is blocked says so in the first line and stops there; it is not folded into the next one.

### How to stop

1. **Track the phases.** Once the route is known, write the guide's phases as a todo list (your todo tool, or a
   list in the reply), each with the stop it ends at: `Phase 3 discovery -> STOP task`.
2. **A stop ends your turn.** The message is the phase report, or, for a stop inside a phase, the evidence (tables,
   numbers, paths of saved images), your recommended answer and the question. No tool call follows the question.
   Never "I'll go on unless you object".
3. **Only an answer passes a stop.** Write the user's answer into its item, in their words. The first request,
   silence, "go ahead", "just do it" or "you decide" passes no stop, and a yes passes the stop it answered, not the
   next one. "Just do it" means fewer rounds and the recommended option in every proposal, still asked at every stop.
4. **Before any command that writes, converts, trains, publishes or deletes,** name the stop that guards it. If that
   stop has no recorded answer, do not run the command: ask. Before the answer, only what produces the stop's
   evidence runs: a sample episode converted into a scratch directory, a dry run that publishes nothing.
5. **A user may waive a stop by name,** after you said what it guards. The publish and first-motion stops are never
   waived ahead of time: they are asked when reached.

### How to ask

* **One fork per round.** Ask the one to three questions whose answers pick the next branch, not the whole tree.
  Offer options, mark the recommended one, and keep "not sure" as an option that means "find out for me". Skip what
  the user already said. Explain a term in plain words the first time (a robot client is the program that reads the
  robot's sensors and sends its commands in a loop).
* **Write back what is settled** in a line or two after each round, so a wrong assumption shows early.
* **Ask again when evidence contradicts an answer** (the data's gripper closes the other way, a topic carries another
  robot's joints): show it and stop; do not adapt silently.

### The checks are yours

The user does not know what to check; that is your part. They judge only what needs eyes on the robot or the scene
(is this the head camera, did the gripper close, does the drawn path go to the right object).

* **Run every check yourself**: those each phase lists, the route's Review ("Often wrong" and "Must check") and, for
  a real robot, [Before the robot moves](deploy.md#before-the-robot-moves). Report each item with what was
  measured (a number, a saved frame, an overlay), not "looks fine".
* **Every stop shows its evidence**: the mapping table next to the data's ranges, the open-loop numbers, the saved
  frames, the overlays. The user says yes to evidence, not to a plan alone. Open every image you cite and say what it
  shows: an overlay that draws nothing is a failed check, not a pass.
* **Not run is not passed.** A check that could not run (no calibration, no held-out episode) is reported as not
  run, with what it needs; the stage behind it waits for the user's explicit yes on that gap. A check that failed
  and was then fixed is reported with the failure and the fix, not as passed.
* **Measure, do not read the config.** What a port is bound to is what `ss -ltnp` shows, whatever the profile says.
* **A failed check stops the route there.** Look for the cause in the route's "Often wrong" list and
  [When it runs but works badly](troubleshoot.md#when-it-runs-but-works-badly); do not loosen the check (a
  higher limit, a wider tolerance, a regenerated golden file) to get past it.

## Pick the guide

| The user wants | Guide | Ask first |
|---|---|---|
| to run a policy on their robot | [Deploy on a robot](deploy.md) (routes E, F) | its clarify list |
| to post-train on their robot's demonstrations, or on RoboTwin's | [Post-train](post_train.md) (route D; RoboTwin: C) | its clarify list |
| to reproduce the RoboTwin numbers | [RoboTwin eval](robotwin_eval.md) (route B) | its clarify list |
| the policy runs (on the robot or in a tool) but badly | [Troubleshoot](troubleshoot.md) | simulator or real robot, the route that deployed it, a recording |
| to plug PerAction into LIBERO / ManiSkill / ... | [Extend, route G](extend.md#g-wrap-peraction-for-another-tool) | which tool; its observations and actions; whether it pauses for the policy; a checkpoint trained on that tool's robot |
| to use their own policy (pi0, OpenVLA, ...) | [Extend, route H](extend.md#h-put-another-policy-behind-apexio) | its inputs and outputs, its chunk length, where it runs |
| another LLM, or their own agent deciding (a DeepSeek Harness session: `integrations/dsh`) | [Extend, route I](extend.md#i-change-the-reasoning-models) | the endpoint, the env var with its key, whether it takes images; for an agent, which harness and where it runs |
| a sensor, an alert, a new wake rule | [Extend, route J](extend.md#j-add-a-plugin-or-a-wake-rule) | what it measures or reports, when it should wake Cognition-Sys2 |
| to check the install | [Develop, route A](develop.md#a-check-the-install) | a GPU or not |
| to study a recording, the trigger or latency | [Develop, route K](develop.md#k-work-offline-on-recordings) | the recording directory, the question |
| to change the model architecture | [Develop, route L](develop.md#l-change-the-peraction-architecture) | what changes, which pretrained weights to keep |

Goals chain: a new robot is usually post-training (D), then deploying (E or F); a new benchmark is D, then G. Read the
next guide of a chain when you get there, not before.

## Before any route

* **Weights are on Hugging Face, not in this repository.** The released checkpoints are the repo ids in
  [External assets](#external-assets) (the README's Models table lists them too): use one of those or a local path the
  user gives, and never make up another id or URL. `apexio-peraction serve core --checkpoint-dir`, `checkpoint init`
  and `from_pretrained` take a repo id; `train --config-dir` needs a local copy (`hf download <repo_id> --local-dir
  <dir>`). The DINOv3 encoder is a gated repository: the machine needs `hf auth login` with an account Meta has
  granted access, or a local copy of the encoder.
* **Installing is one command, and it is not written out here.** `bash scripts/setup_env.sh` builds the conda
  environment `apexio` with both packages at the locked versions (`deploy`: only what serving needs); the user's own
  environment is the split in [Develop, route A](develop.md#a-check-the-install). Do not invent a third
  procedure. `setup_env.sh` wants Linux x86_64 and conda and always brings torch (built for CUDA 12.8: on the GPU it
  needs an NVIDIA driver 525 or newer, through CUDA's minor-version compatibility), so a machine that only runs `apexio` components (console, cognition_sys2, a
  robot client) takes `pip install -e packages/apexio` instead.
* **Two packages, one rule between them.** `apexio` (control, hub, trigger, cognition_sys2, console, wire) has no
  torch and runs anywhere; `apexio-peraction` (model, `apexio-peraction serve core`, training) needs torch and a GPU for real use.
  Where both run they share one environment. Into the user's own environment, torch built for the host's driver goes
  in *before* `pip install -e packages/apexio-peraction`.
* **Do not edit the contracts** to make something fit: Robot Protocol v2 is frozen (`tests/apexio/test_wire_golden.py`), and
  Policy Protocol 3, stream 3.0 and checkpoint `format_version` 4 only allow additions
  ([docs/guides/extending.md](../guides/extending.md#compatibility-promises)). Adapt on your side of the protocol.
* **No credentials in files.** A profile key ending in `_api_key_env` names an env var. Stream tokens go in
  `APEXIO_STREAM_TOKEN`.
* **A real robot moves.** Nothing reaches its actuators before **STOP (publish)**, and the policy drives it only
  after **STOP (first motion)**; start with the robot's own speed and joint limits on. The policy server clips only
  grippers to [0, 1]; it enforces no joint, workspace or velocity limits. "Not connected" may be true of this run
  and not of the machine: look for a driver that is live already, and its ROS domain, before anything publishes
  ([A live robot nearby](deploy.md#a-live-robot-nearby)).

## Repository map

| Path | What |
|---|---|
| `packages/apexio/apexio/wire/` | `array_codec.py`, `policy/` (Policy Protocol v3 client, `fit_image`, `handshake_payload`), `robot/` (Robot Protocol v2 server and client) |
| `packages/apexio/apexio/{control,hub,trigger,cognition_sys2,console,stream}/` | the runtime: `apexio <component> --profile P` |
| `packages/apexio-peraction/apexio_peraction/` | `model/`, `inference/`, `serve/`, `train/`, `data/` (LeRobot v3 reader), `configs/{embodiment,model,data,experiment}/` |
| `examples/` | two layers ([examples/README.md](../../examples/README.md)): a robot client, if the robot has none, and an adapter from a client to the policy protocol or Robot Protocol v2 |
| `examples/clients/ros/` | a ROS 1 / ROS 2 robot client (topics in, command topics out) for either backend, with its tests; `g2.yaml` drives a G2 with it; `replay.py` runs it on a recorded episode, with no ROS and no robot |
| `examples/clients/minimal_loop.py` | the minimal loop for a robot with a client of its own, over Robot Protocol v2 or the policy protocol, with its test |
| `examples/benchmarks/robotwin/` | RoboTwin post-training and closed-loop eval; `xpolicylab/ApexioPerAction/` is an XPolicyLab policy directory |
| `examples/robots/agibot_g2/` | a complete real-robot deployment (AgiBot G2, whose robot client is not in this repository): `profile.yaml`, skill images, site notes |
| `examples/plugins/` | an ESP32 door sensor and an alert forwarder on the stream hub |
| `integrations/dsh/` | a DeepSeek Harness plugin: one DSH session as the robot's Cognition-Sys2 on the Cognition-Sys2 gateway |
| `tools/` & `scripts/` | the agent tools below; `examples/benchmarks/robotwin/convert_to_lerobot.py` (data converter), `scripts/benchmarks/verify_parity.py` and `scripts/ci/train_smoke.sh` (GPU checks), `scripts/benchmarks/control_latency.py` |
| `docs/` | the contracts (`protocols/`: `robot.md` (Robot Protocol v2), `policy.md`, `stream.md`, `cognition_sys2_gateway.md`), `profile.md` (every profile key), `architecture/` (`overview.md`, `peraction.md`), `extending.md`, `diagnostics.md` |
| `docs/agent/` | the agent guides, one per goal ([Pick the guide](#pick-the-guide)); `*_zh.md` in Chinese |
| `tests/` | CPU tests; `tests/apexio/test_control_cli.py` is a full loop (a scripted policy server, control, hub, a Robot Protocol v2 client) and a template for routes F and H |

## Tools

The checks the guides ask for are written and tested; run them rather than writing your own, and put what they print
into the phase reports. Each one's docstring (`python tools/<name>.py -h`) has its arguments and file formats.

| Tool | Prints | Used in |
|---|---|---|
| `tools/check_data.py inventory` | every signal of a source (LeRobot v3 / v2.x, HDF5, ROS 2 bag): shape, range, rate; per video its codec, stored size, keyframe interval, decode rate | post-training phases 1, 2 |
| `tools/check_data.py check` | route D's checks of a LeRobot v3 dataset against an embodiment, each ok / warn / fail | post-training phase 5 |
| `tools/check_data.py slots` | the pose100 slot table; with `--init` / `--pretrained`, its evidence | post-training phases 3, 6 |
| `tools/inspect_server.py` | a server's `/info`: checkpoint, conventions, instructions, frames, what the actions are; `--grippers` (the data's grasps per gripper and task), `--check-instruction`, `--check-state` | deploy phases 2, 3, 4, 7 |
| `tools/check_link.py` | TCP round trips, throughput, what each hop needs, timed policy requests split by stage (network, unpack, preprocess, policy, pack; the server under `APEXIO_PERACTION_TIMING=1`) | deploy phases 1, 5 |
| `tools/evaluate_open_loop.py` | a held-out episode replayed against the server: error / hold / ratio per field, gripper timing, overlays | deploy phase 2, post-training phase 8 |
| `tools/render_action_overlay.py` | a camera file (datasheet FOV or calibration, TF, table, gripper), extrinsics fitted from marked frames, chunks drawn on images in 2.5D (path, turning and opening gripper, the hand now) | deploy phases 2, 7, 8 |
| `examples/clients/ros/report.py` | a ROS client record: latency and where it went (fit, send, wait, the server's stages), `\|action - state\|`, step intervals, the tracking delay and the step at each chunk boundary, a gripper's closes, opens and re-grasps, the three curves | deploy phases 7 to 9, troubleshooting |

## External assets

None of these ship with the repository. Those with a Hugging Face id download on first use into the Hugging Face
cache; for the others, or a machine without network, ask the user for local paths.

| Asset | Used by | Where it is referenced | License |
|---|---|---|---|
| pretrained PerAction directory (`model.safetensors`, pose100, `format_version` 4; `model/<name>.yaml`; `cognition_sys1_processor/`): `tencent/Hy-Embodied-Apexio-1.0-{nano,s,m}-hy05`, `tencent/Hy-Embodied-Apexio-1.0-s-rynn1.1`, `tencent/Hy-Embodied-Apexio-1.0-{nano,s,m}-umt5` | `checkpoint init`, `train --config-dir` (routes C, D) | the package README | its model card; the cognition_sys1's weights are in it |
| the cognition_sys1 its model config names (RynnBrain1.1-2B, HY-Embodied-0.5 `tencent/HY-Embodied-0.5`, or a trimmed UMT5) | cognition_sys1, training and deploy | `cognition_sys1.model_path` | its model card (RynnBrain 1.1, UMT5: Apache-2.0; HY-Embodied-0.5: Tencent HY Community License) |
| DINOv3 ViT-L/16 `facebook/dinov3-vitl16-pretrain-lvd1689m` (`nano`: ViT-B/16 `facebook/dinov3-vitb16-pretrain-lvd1689m`), gated | vision encoder, training and deploy | `vision.model_path` | DINOv3 License (Meta), also for weights derived from it |
| Qwen3-Embedding-0.6B `Qwen/Qwen3-Embedding-0.6B` | subgoal teacher, training only | `readout.subgoal_teacher` | Apache-2.0 |
| k7 target stats (`{"mean", "var"}` `.pt`) | training from scratch only (the train smoke); the pretrained and every post-trained checkpoint carry their own | `vision.target_stats` | -- |
| a post-trained run directory; released: `tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin` (RoboTwin 2.0, 14-D joints) | serving and eval (routes B, E, F, G) | `--checkpoint-dir` | that of the pretrained directory it started from |
| RoboTwin 2.0 assets and demos | routes B, C | RoboTwin's `_download_assets.sh`, its data release | RoboTwin's |
| RAEv2: decoder code (`src/stage1/decoders`, `configs/decoder/ViTXL`) and weights (`stage1/imagenet/dinov3l-k7`) | in-training world-model images only (`training.prediction_visualizer`, off by default) | `training.prediction_visualizer.decoder_*` | CC BY-NC 4.0: non-commercial use only |

## Reporting back

Tell the user which route was taken, each stop with the answer it got, the exact commands that ran, what passed and
what did not, and where outputs are (run directory, `eval_result/`, recording directory). For eval numbers, state the
suite, task count, episodes per task and any deviation from the protocol of
[route B](robotwin_eval.md#b-evaluate-in-robotwin-closed-loop).
