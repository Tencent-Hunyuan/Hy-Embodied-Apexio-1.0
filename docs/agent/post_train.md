# Post-train on the user's data

[中文](post_train_zh.md)

The agent guide for post-training PerAction: route D on a real robot's demonstrations, route C on RoboTwin's. Read
[AGENT_README](README.md) first: its operating rules and stops hold here, and every **STOP (name)** below is
one of them. The finished run is checked offline in stages 1 and 2 of
[Before the robot moves](deploy.md#before-the-robot-moves); deploying it is [Deploy on a robot](deploy.md).

## Phases

Eight phases, each ending in a [phase report](README.md#phases-and-their-reports) that the user confirms
before the next one starts. "Step N" is a step of [Clarify the goal](#clarify-the-goal). Route C (RoboTwin) skips
phases 3 and 4: its embodiment exists and `examples/benchmarks/robotwin/convert_to_lerobot.py` converts it. The tools named in a phase
print what its report needs; run them, do not rewrite them.

1. **Survey and plan.** Steps 1, 2, 6 and 7 (`tools/check_data.py inventory PATH`, `du -sh`, `nvidia-smi`, `nproc`).
   Report: the data's format (LeRobot v3 or what else), size and disk (local or a network mount), episodes, frames per
   episode, fps; per camera its stored size, codec, keyframe interval and decode rate, and the decode cost they add up
   to (step 2); the weights' paths; GPUs, CPU cores and free disk. Ends at **STOP (plan)**.
2. **Fields.** Step 3, from the inventory's signals. Report: every signal in the source with its shape, rate, range
   and a proposed role; the tasks and episodes proposed. Ends at **STOP (fields)**.
3. **Conventions and slots.** Step 4, [route D](#d-post-train-on-a-new-robot) steps 2 and 3. Report: the field table
   (dims, units, ranges, gripper direction, frame, rotation format, what each action is: the command and its lead,
   or the next state, the share of idle frames) and the pose100 slot table (`tools/check_data.py slots --embodiment
   E` on the draft yaml).
   Ends at **STOP (mapping)**; the embodiment is
   written after it.
4. **A converted sample.** Step 5 on one or two episodes; data already in LeRobot v3 skips it. Report: each of step
   5's checks on the sample with its value (counts, frames per video, values at random frames, the side-by-side
   frames' paths, the instructions' bytes), and the time and size extrapolated to the whole set. Ends at
   **STOP (long run)** for the whole set.
5. **The whole dataset.** The conversion, step 5's checks again, route D's Must check items on the data
   (`tools/check_data.py check DATASET --embodiment E --stats S --frames-out frames/`), and `data stats`. Report: the
   counts against the source, each of those items with its value (dims sum, gripper ranges, `fps / 15`, rot6d columns,
   one decoded frame per camera, stats outliers), the smallest std `data stats` printed.
6. **Debug run.** `checkpoint init`, steps 8 and 9, a `training.debug=true` run with
   `training.input_timing_steps=20`, its checkpoint served once. Report: the dims inherited out of 100 (init equals
   pretrained value for value on them: `tools/check_data.py slots --embodiment E --init INIT --pretrained
   $PRE/model.safetensors`), the debug run's loss, its input timing (`data_sec` against `compute_sec` per step in
   `<run>/input_timing/rank0.json`, the first few rows being warm-up: `data_sec` near or above `compute_sec` means the
   GPUs wait on decoding, step 2), its checkpoint's handshake, the run directory's `deploy_info.json` (instructions,
   frames; or the warning that it was not written), and the budget proposed: global batch, learning rate, epochs,
   estimated hours (the budget's steps times `sec_per_step` of the step-20 record in `<run>/metrics.jsonl`),
   `save_steps`, `keep_last_k_checkpoints`, disk. When the GPUs wait, the options go with it: more
   `training.dataset_num_workers` (8 per GPU) while cores are idle, the data on a local disk, or smaller videos
   (step 5). Ends at **STOP (long run)**.
7. **The long run.** [Route C](#c-post-train-on-robotwin) step 4 or route D step 6. Report, also when it stopped
   early: the last step against the budget, the loss, `rel_hold@<k>` and the instruction-swap ratio over the
   evaluations, the checkpoints kept.
8. **Validate the output.** [Stages 1 and 2](deploy.md#before-the-robot-moves) (`tools/evaluate_open_loop.py` on a held-out
   episode). Report: as the deploy guide's phase 2. Deploying it starts at [Deploy on a robot](deploy.md), phase 1.

## Clarify the goal

Ask in rounds until the route, every input it needs and its stops are settled; clarifying ends at **STOP (plan)**.
A step marked **STOP** is asked when it is reached, with its evidence, not up front.

1. **Which robot recorded the data, and where will the model run?** RoboTwin: route C, then B. A real robot:
   route D, then [Deploy on a robot](deploy.md#deploy-on-a-robot). The data's path.
2. **The format and the size.** Look first. LeRobot v3 is the layout the reader opens: `meta/info.json`,
   `meta/tasks.parquet`, `meta/episodes/chunk-*/file-*.parquet`, `data/chunk-*/file-*.parquet` and
   `videos/<key>/chunk-*/file-*.mp4` (`codebase_version` v3.x when LeRobot itself wrote it). Anything else needs
   converting: RoboTwin HDF5 (`examples/benchmarks/robotwin/convert_to_lerobot.py` exists), an older LeRobot (v2.x has `meta/episodes.jsonl`
   and one `episode_*.parquet` per episode; LeRobot ships a v2.1 to v3.0 converter), rosbags, an HDF5 or folders of
   the user's own. Measure it: `du -sh`, the episodes, frames per episode, the cameras and their resolution, raw
   frames or video already (`ros2 bag info` / `rosbag info`, `h5ls -r`). Tell the user early: not LeRobot v3 yet, its
   size, and that how to convert it is decided in step 5, once a sample has been timed.

   **The decode cost.** Training decodes the videos on the CPU at their stored size and keeps little of it: per sample
   and camera, the default dataloader takes two frames 1 s apart, decodes every frame from the keyframe before the
   first one to the second, about `fps + keyframe_interval / 2` frames, and resizes the two to 256x192 (`fit_image`).
   The cost grows with the pixels per frame (1920x1080 is 42 times 256x192), the fps, the keyframe interval and the
   cameras. `inventory` prints each video's `codec`, stored `size`, `keyframe_interval` and `decode_fps` (one training
   decoder on this machine); one DataLoader worker then delivers at most about `1 / sum((fps + keyframe_interval / 2) /
   decode_fps)` samples a second, the sum over the cameras, and each GPU has `training.dataset_num_workers` (8) of
   them while the cores last. Flag it to the user with these numbers when a camera is stored above 640x480 (over 6
   times the pixels the model sees) or its keyframe interval exceeds `2 x fps` (x264 and x265 default to 250):
   training may then wait on decoding, and that is cheapest fixed while converting (step 5). Whether it waits is
   measured in the debug run (phase 6). Data on a network mount adds its reads to the wait.
3. **STOP (fields): choose the fields with the user.** Raw data usually holds more than the model should get: joint
   velocities and efforts, depth streams, the leader arm next to the follower, a camera that will not be on the robot
   at deploy, flags and timestamps. List every signal in the source (each HDF5 dataset, bag topic, parquet column or
   dim range of a vector, video key) with its shape, rate and range and a proposed role -- state, action, camera or
   drop -- with a reason per row. Recommended: what the task needs and the robot can report and command live, usually
   the hand poses (or joints) and grippers, plus the torso or base when the task moves them, and the cameras that stay
   mounted on the robot; the rest dropped unless the user wants it. Look for what the robot was sent next to what it
   measured (a teleop or leader-arm target, a controller's setpoint or `command` topic) and propose it as the action
   of its field when it is there: it is what the policy will send, and it leads the measured state by the
   controller's delay, which deploy otherwise has to add ([Timing](troubleshoot.md#4-timing-and-chunk-execution)).
   Whether it is usable is step 4's; without one, the action is the next state. Each state field is something the
   robot client has to supply live in the same units, each action field something it has to send, each camera another
   stream over the network ([Which layer runs on which machine](deploy.md#which-layer-runs-on-which-machine)) and
   another video decoded for every training sample (step 2). Ask the same for the episodes: which tasks, and whether
   failed, aborted or calibration episodes go in. In data already in LeRobot v3, a camera is dropped by leaving it out
   of `cameras`, a state field by `masked_state` (zeroed after normalisation, the model never reads it), an action
   field only by rewriting the data. Until the yes, nothing beyond one or two sample episodes is converted and no
   embodiment is written.
4. **STOP (mapping): the conventions of the chosen fields.** Draft the field table from the data (route D's
   checks): each dim's name where the data has one, its range and likely units; the grippers and their range; the
   cameras and their resolution; fps; what each action is; the share of idle frames; the instructions. A command is
   usable when, on a sample converted with it (`tools/check_data.py check`, "action source"): it exists for the
   whole episode at the state's rate or more, with capture stamps and no gaps (teleop disengaged, a dropped topic);
   it is in the state's frame and units, or a known conversion away; after the best time shift it lies close to the
   measured state in free motion (apart from contact and the gripper's grasp), and that shift is steady across
   episodes. Not usable (a residual after the shift, an offset, clipping at the workspace edge, a lead that wanders):
   the next state for that field, and say why. Show it, and ask only what the data cannot tell: what an unnamed dim
   is, which way each gripper closes, where each camera is mounted, the pose frame and rotation format, whether
   `action` is a target or a delta. Write the embodiment after the answer. A converter writes the data in this
   table's order and units (grippers scaled to [0, 1], rotations as rot6d). The same table gets a second pass
   against the pose100 slots -- which dims inherit pretrained weights, which start at zero, which can be dropped or
   re-slotted -- and both go to the user together (route D, step 3).
5. **The conversion**, when step 2 found one is needed. Write the converter from `examples/benchmarks/robotwin/convert_to_lerobot.py` for
   the chosen fields only (ask what recorded the data and for its docs), convert one or two episodes, time them, pass
   the checks below on them, and extrapolate the time and the output size to the whole set:
   * **Small** (about an hour on this machine, and it fits the free disk, `df -h`): **STOP (long run)**, asking
     whether to convert it all now. After a yes, convert it, then run the checks again on the whole set.
   * **Large**: **STOP (long run)**: tell the user the whole set has to be converted to LeRobot v3 before training,
     with the estimate, and offer: the user runs the checked converter where the data lives (recommended; with the
     template's one video file per episode and camera, encoding parallelises across episodes), you run it here in the
     background, or a subset first. A converted subset can start the debug run meanwhile; its stats are redone on the
     whole set.

   The checks: episode and frame counts equal the source's; each video's frame count equals its episode's `length`;
   state and action at a few random frames equal the source values after the table's conversions; one decoded frame
   per camera, saved next to the source frame, is the same camera and in RGB; the instructions in
   `meta/tasks.parquet` equal the source text byte for byte; then route D's checks and `data stats`.

   **Size and keyframes.** The converter sets the stored size and the keyframe interval at no extra pass, so when
   step 2 flagged them, ask before writing it, with the decode cost: keep the recorded size, or write the videos
   smaller with a short keyframe interval. Recommended when flagged: each camera's aspect kept (training and deploy
   center-crop to 4:3 first, so another aspect is another field of view), a size whose 4:3 crop keeps a margin over
   256x192 (1280x720 or 1920x1080 to 640x360), a keyframe interval of at most `fps` frames (the template: `g` 8). Data
   already in LeRobot v3 needs a re-encode into a new directory for it: **STOP (long run)**, with the debug run's input
   timing as the evidence (phase 6); writing over the user's copy is **STOP (destructive)**. Nothing changes at
   deploy: the camera keeps the mode it recorded in and the server resizes what it gets
   ([Observations must look like the data](troubleshoot.md#5-observations-must-look-like-the-data)); `/info`'s
   `video_size` is then the stored size, not the camera's, and intrinsics are scaled to the frame they are used on
   ([Projecting the predicted path](deploy.md#projecting-the-predicted-path-onto-an-image)).
6. **Weights.** The pretrained directory: a released one (which size and Cognition-Sys1, from
   [External assets](README.md#external-assets)), copied locally for `train --config-dir` with `hf download <repo_id>
   --local-dir <dir>`, or a local path the user gives; and the encoders its model config names (hub ids download on
   first use, DINOv3 after `hf auth login` with granted access).
7. **Compute.** GPUs and nodes (check `nvidia-smi`), CPU cores (`nproc`: the videos are decoded on them, step 2), the
   environment (`scripts/setup_env.sh`, or their own), disk for outputs. A `*-hy05` checkpoint's Cognition-Sys1 (3.8B
   parameters) trains with the rest: its fp32 weights, gradients and AdamW state take ~61 GB, so one 64 GB GPU runs out
   of memory whatever the batch; `hsdp_zero2` over 2 or more GPUs shards them (2 x 64 GB: `nano` / `s-hy05` at
   `batch_size=4`; 8 x 64 GB: `m-hy05` at 8, 42 GB each). The RynnBrain and UMT5 checkpoints fit on one GPU.
8. **Budget.** `min(35000 steps, 10 epochs)` by default (`training.max_steps=35000`, `training.num_epochs=10`: the run
   ends at whichever comes first; 50 epochs with no step cap for RoboTwin), swanlab or not, a validation split
   (lower `data.val_every` for a small set). Recommended: the package defaults -- global batch 64
   (`training.batch_size` 8 per GPU on 8 GPUs) with `training.learning_rate=3.5e-5`, and `5e-5 * sqrt(batch / 128)`
   when the global batch shrinks. `training.max_steps` stays at 35000.
9. **What the run keeps.** `training.save_steps` (10000) and `training.keep_last_k_checkpoints` (1) usually leave the last
   step as the only checkpoint, while `metrics.jsonl` keeps the action evaluation of every step: an earlier step that
   evaluates better can then be seen but not deployed, only retrained for. Ask before the run, not after: keep the
   defaults, or lower `save_steps` and raise `keep_last_k_checkpoints` to be able to choose on `rel_hold` (stage 1 of
   [Before the robot moves](deploy.md#before-the-robot-moves)) -- every kept checkpoint is another full copy of the
   weights.

Ends in route C or D: the debug run, then **STOP (long run)** with its results and the budget of steps 8 and 9, then
the long run; afterwards the output and open-loop checks (stages 1 and 2 of
[Before the robot moves](deploy.md#before-the-robot-moves)), and the deploy questions.

## C. Post-train on RoboTwin

Source of truth:
[packages/apexio-peraction/README.md](../../packages/apexio-peraction/README.md#post-train-robotwin-example).

**Needs**: GPUs (the example uses 8 per node), the `[train]` extra, RoboTwin 2.0 HDF5 demos (or XPolicyLab's LeRobot
export), and from [External assets](README.md#external-assets): the pretrained directory (its model config
names the cognition_sys1, DINOv3 and Qwen3-Embedding it needs).

1. `python examples/benchmarks/robotwin/convert_to_lerobot.py ROBOTWIN_HDF5_ROOT DATA [--tasks ...] [--episodes N]`. It keeps every frame
   (no idle trimming), which suits a smoke set; say so if the user converts the whole release for a real run, which
   is a **STOP (long run)**.
2. `apexio-peraction data stats --embodiment robotwin_joint14 --data-root DATA --stats-out stats.safetensors`.
3. `apexio-peraction checkpoint init $PRE/model.safetensors init.safetensors --embodiment robotwin_joint14`.
4. `torchrun ... -m apexio_peraction.cli train --config-dir $PRE model=$M embodiment=robotwin_joint14 data=robotwin ...`
   with the overrides in the package README, including `'training.init_weights_new_prefixes=[readout.]'`. RoboTwin runs
   `training.num_epochs=50 training.max_steps=null` (everywhere else `min(35000 steps, 10 epochs)`). First with `training.debug=true`,
   then **STOP (long run)** with its result, then the run itself.

**Done when** a run directory under `training.output_path` (default `outputs/peraction/`) holds `config.yaml`,
`checkpoint_step_<N>.safetensors`, `normalization_stats.safetensors` and, for a VLM Cognition-Sys1 (not UMT5),
`cognition_sys1_processor/`; then evaluate it
with [route B](robotwin_eval.md#b-evaluate-in-robotwin-closed-loop).

### Review

Often wrong:

* `train` without `--config-dir $PRE model=$M`, or `checkpoint init --model` set to another model config (both
  must be the pretrained directory's), or `init_weights_new_prefixes` is missing:
  weights load strictly, so a missing or extra key stops the run.
* The stats file comes from a different dataset or embodiment than the one trained on.
* `training.batch_size` is per GPU: the global batch is `batch_size` x GPUs x `gradient_accumulation_steps` (the
  default 8 x 8 = 64).
* `num_epochs` and `max_steps` both null is an error. The default budget is `min(35000 steps, 10 epochs)`
  (`max_steps=35000`, `num_epochs=10`, whichever ends first; `max_steps` counts batches) at `learning_rate=3.5e-5` for
  a global batch of 64; RoboTwin sets `num_epochs=50 max_steps=null`; a smaller global batch takes
  `5e-5 * sqrt(batch / 128)`.
* swanlab is off by default. `project.swanlab.project=NAME` turns it on (the host must be logged in: `swanlab login`);
  `<run>/metrics.jsonl` is written either way.
* Multi-node needs torchrun's `--nnodes` / `--node_rank` / `--master_addr` on every node, launched from the same
  working directory, and `training.output_path` on one file system every node mounts at the same path: the ranks write
  their parts of a resumable state there and read them back on a resume. A node that does not see the run directory
  stops the run at its start (`ranks [...] do not see .../config.yaml`). Hydra's own `outputs/<date>/<time>_node<N>/`
  holds only the launch's log (a directory per node and start second, each line tagged `[rank N]`); the run is in
  `training.output_path`.
* `init.safetensors` from `checkpoint init` records the pretrained directory's path (the processor and a bundled
  encoder are read from it): a training host that does not see that path stops (`was sliced from ..., which is
  gone`). Slice on the training host.

Must check:

- [ ] The converter's last line (`wrote DATA: N episodes, F frames, I instructions`) matches the selected tasks and
  episodes, and every episode had an `instructions.json`.
- [ ] On one converted episode, `action[t] == state[t + 1]` holds numerically.
- [ ] A `training.debug=true` run (20 steps, a checkpoint at step 10) finishes and its checkpoint serves, before the
  long run is launched.
- [ ] The loss in `<run>/metrics.jsonl` falls over the first few hundred steps.
- [ ] With a validation split (`data.val_every`, 0 disables it) and `training.eval_steps=N`, the in-training
  action eval reports `rel_hold@<k>` below 1 (better than holding still). With
  `training.action_eval.instruction_swap=true`, `eval_action_swap_ratio@<k>` well above 1 (near 1 means the policy
  ignores its instruction, which sinks a multitask suite).
- [ ] The run directory holds the three files, its `config.yaml` names embodiment `robotwin_joint14`, and a served
  handshake reports `action_dim` 14, `state_dim` 14 and the three cameras.

## D. Post-train on a new robot

Source of truth: [packages/apexio-peraction/README.md](../../packages/apexio-peraction/README.md#a-new-robot) and
[docs/architecture/peraction.md](../architecture/peraction.md#the-100-d-whole-body-slot-layout-pose100). No code changes: a new robot
is three yaml files.

**Needs**: the robot's demonstrations; from the user, which signals and cameras the model uses (chosen at a stop,
[Post-train](#post-train-on-the-users-data) step 3), the meaning, units and order of every state / action dimension,
the gripper direction, and the cameras. Plus route C's assets.

1. **Data**: LeRobot v3 with `observation.state`, `action` and one video per camera. Per field `action[t]` is the
   command the robot was sent at `t` where one was recorded and is usable (step 4 of
   [Clarify the goal](#clarify-the-goal)), else the next state, `action[t] == state[t + 1]`. Write a converter if
   needed, for the fields chosen at **STOP (fields)** only; `examples/benchmarks/robotwin/convert_to_lerobot.py` is the template. The lead
   of each action over the state goes with the run to deploy (`/info`'s `data.action_lead_s`).
2. **Embodiment** `apexio_peraction/configs/embodiment/<name>.yaml` (the file named as its `name`), written after
   **STOP (mapping)**. **Recommend end-effector poses for a real robot (`agibot_g2_eef.yaml`) and joint space for
   RoboTwin (`robotwin_joint14.yaml`): that pairing is
   the configuration to aim for**, eef because hand poses relative to the current hand frame survive the differences
   between rigs, joints because RoboTwin's demos and `--action-type joint` eval use them (so numbers stay
   comparable). Do not move a real robot to raw joints by habit, nor the benchmark to eef. A robot whose data has only
   joints gets hand poses from forward kinematics first. Fill in:
   * `state` / `action`: `[name, dim, kind]` in vector order. A pose is 9-D xyz + rot6d. Kinds:
     `pose aperture wrench se2 vel joint other`.
   * `grippers` (1-D action fields), `invert` for the ones recorded 0 open .. 1 closed, so that all are 1 open .. 0
     closed.
   * `relative`: pose fields whose actions are in the current hand frame. Joints stay absolute.
   * `pretrain_slots`: map each field onto the pose100 slots (`left_arm_joints`, `left_eef_pose`, `left_gripper`,
     `left_dex_hand`, `right_*`, `torso_joints`, `torso_lift`, `head_joints`, `mobile_base`, `head_pose`, `head_imu`).
     A shorter joint / dexterous-hand field takes the slot's first dims. Unmapped fields start at zero.
   * `cameras`: `video` (the LeRobot key), `merge: true` for wrist-style 2x2 merging, and
     `pretrain: head | left_wrist | right_wrist` to keep that camera's pretrained weights. Any camera set works,
     a head camera alone too.
3. **STOP (mapping) for the dimension table: what the model reads and writes, and which pose100 dims each field
   inherits, before `pretrain_slots` is written.** The yaml being valid is not enough: `pretrain_slots` decides what
   starts from the pretrained weights and what starts at zero, and a wrong mapping trains to completion and only turns
   the prior into noise. The pose100 layout (`SLOTS` in `train/pretrain_slicing.py`): per side from base 0 (left) / 40
   (right), arm joints +0:7, EEF xyz +7:10, rot6d +10:16, gripper +16, dexterous hand +17:29; torso joints 29:34,
   torso lift 39:40, head joints 74:77, mobile base 77:80, head pose 80:89, head IMU 89:95.
   * **Generate the table, do not hand-write it**: `tools/check_data.py slots --embodiment E` (from `build_slot_map`, which
     maps body dims to pose100 dims); the table changes with `--embodiment`.
   * One row per field, four columns: the dataset's `[start:stop]`, the field, its pose100 slot (the dims) or "none",
     inherited / zero column (zero row).
   * Say in the table that "zero column / zero row" is the **initialisation**, not the training: every state / action
     dim goes into the model and is updated, it just has no pretrained prior (an all-zero output row is the dim's
     mean in normalised space).
   * **Stop and ask three things**: which dims to **drop** (delete the field from `state` / `action`; the vector
     shortens); which fields to **re-slot** (e.g. `base_velocity_body -> mobile_base` (77:80), `torso_pose_root ->
     head_pose` (80:89), any pair whose shapes fit); whether the "no prior, learns from zero" dims are acceptable.
     Write nothing before the user's yes.
   * Shapes must fit: a 9-D pose slot (xyz + rot6d) takes only a 9-D pose field; a joint slot may be longer than the
     field (6 joints take the first 6 of 7); aperture is a 1-D slot; `mobile_base` is a 3-D slot. Any other length
     has no slot and `checkpoint init` refuses it.
   * Show evidence: after `checkpoint init`, `tools/check_data.py slots --embodiment E --init init.safetensors
     --pretrained $PRE/model.safetensors` checks that the inherited columns / rows are equal value for value and
     everything else is zero; report how many of the 100 dims are inherited.
   * This is fixed once written: changing `pretrain_slots` means re-running `checkpoint init` and retraining.
4. **Model**: the pretrained directory's `model/<name>.yaml`; a `cognition_sys1.system_prompt` naming the robot's cameras
   on the command line if they differ.
5. **Data** `configs/data/<robot>.yaml`: `defaults: [base]` (as `robotwin.yaml`), or `defaults: [g2]` for
   its `state_aug` when the body has `relative` poses.
6. `data stats`, `checkpoint init --embodiment <name>`, then
   `train --config-dir $PRE model=$M embodiment=<name> data=<robot> ...` as in route C, with the package
   defaults for a real robot: `num_epochs=10` and `max_steps=35000` (whichever ends first), `batch_size=8` per GPU,
   `learning_rate=3.5e-5` at the 64 global batch (`5e-5 * sqrt(batch / 128)` for a smaller one). First with
   `training.debug=true`, then **STOP (long run)** with its result, then the run itself.

**Done when** training writes a run directory, and `apexio-peraction serve core --checkpoint-dir RUN_DIR` answers a handshake whose
`layout` and `cameras` are the embodiment's, and the open-loop check (stage 2 of
[Before the robot moves](deploy.md#before-the-robot-moves)) passes on a held-out episode.

### Review

Often wrong (each of these trains without an error and fails on the robot):

* Every signal in the raw data converted and trained on because it was there (joint velocities, efforts, the leader
  arm, a camera that is not on the robot at deploy): the robot client then has to supply each of them live, or the
  model reads placeholders ([Observation sync](troubleshoot.md#3-observation-sync)).
* The gripper direction: after `invert`, every gripper must be 1 open .. 0 closed.
* Units: degrees instead of radians, millimetres instead of metres.
* Poses as quaternions or Euler angles instead of 9-D xyz + rot6d (the first two columns of the rotation matrix), or
  in a frame other than the one the user thinks (`agibot_g2_eef.yaml`'s comments show how one was checked).
* `action` is a delta, in another frame or units than the state, a command with gaps, an offset or clipped, or the
  state itself (a converter a frame early): `check_data`'s action source is neither the next state nor a command.
* The next state taken where a usable command was recorded: deploy then has to lead by the controller's whole delay.
* Field order in the yaml differs from the vector order in the data.
* Left and right cameras, or left and right arms, swapped.
* The dataset's fps is not a multiple of `target_fps` (15): the step is `round(fps / 15)` frames, so 20 or 25 fps data
  learns 20 Hz or 12.5 Hz actions. The robot must then run at that rate.
* Grippers not in [0, 1] in the data (metres, degrees, a robot's raw range): `invert` is `1 - x` and deploy clips to
  [0, 1].
* Long idle heads and tails in the demonstrations: the robot learns to stand still.
* The yaml files sit outside the installed package's `configs/` directory: `apexio-peraction train` selects them by name.

Must check:

- [ ] The user chose the state, action and camera fields and the episodes before more than a sample was converted,
  and the embodiment holds exactly those.
- [ ] Field dims sum to the length of `observation.state` and of `action` in the data.
- [ ] Every gripper column lies in [0, 1], and `meta/info.json`'s `fps` divided by 15 is a whole number (or the
  robot's control rate is set to the rate it gives).
- [ ] The stats' `min` / `max` / `q01` / `q99` per dim show no outlier rows.
- [ ] `tools/check_data.py check`'s action source is `ok` on every shared field: the next state, or a command whose
  lead is steady across episodes (its lead in ms is the collecting controller's delay); the user knows which.
- [ ] In one grasp episode, the gripper value goes the expected way between open and closed after `invert`.
- [ ] Every rot6d pose has two unit-length, orthogonal columns.
- [ ] Each camera's `video` key exists in the dataset, and one decoded frame looks right (RGB, the expected camera).
- [ ] `pretrain_slots` maps every field that should start from pretrained weights.
- [ ] The dim -> slot table was confirmed by the user: dropped dims are gone from `state` / `action`, re-slotted
      fields are re-slotted; after `checkpoint init` the inherited columns / rows equal `$PRE/model.safetensors` value for
      value and the rest are zero (say how many of the 100 dims are inherited).
- [ ] `data stats` succeeds, and a `training.debug=true` run, then `apexio-peraction serve core` on its checkpoint, succeed before
  the long run.
- [ ] The debug run's input timing: `data_sec` well below `compute_sec` after the warm-up rows, or the user chose to
  train with the wait (phase 6).
- [ ] The in-training action eval (route C) reports `rel_hold@<k>` below 1 on held-out episodes.
- [ ] The open-loop check on a held-out episode: the returned chunk follows the recorded next actions.
- [ ] Before the first robot run, the [When it runs but works badly](troubleshoot.md#when-it-runs-but-works-badly) list
  has been read with the user: camera latency and control rate are cheaper to match now than to debug later.

