# RoboTwin 2.0 (aloha-agilex, joint space)

Post-train PerAction on RoboTwin's joint-14 demos and evaluate it closed-loop in RoboTwin through
[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab). The body is `configs/embodiment/robotwin_joint14.yaml` (14-D state /
action: left arm 6 joints + gripper, right arm 6 joints + gripper, grippers 1 open .. 0 closed; head + two 2x2-merged
wrist cameras), the recipe `configs/experiment/robotwin.yaml` and `configs/data/robotwin.yaml`.

**Joint is the right action space for RoboTwin; a real robot is better served by end-effector poses.** RoboTwin's
demos, its `--action-type joint` eval and the published numbers are all joint space, so a checkpoint trained here is
only comparable (and only usable for this eval) in joints. On hardware, prefer eef as the [g2 example](../../robots/agibot_g2/README.md)
does (`configs/embodiment/agibot_g2_eef.yaml`: 9-D hand poses relative to the current hand frame); that pairing — eef on the
robot, joint in RoboTwin — is the configuration to aim for.

The robot client is the environment's: XPolicyLab steps the simulator, hands each observation to a policy and executes
the actions it returns. `xpolicylab/ApexioPerAction/` is the adapter, an XPolicyLab policy directory that speaks the
policy protocol to `apexio-peraction serve core`: copy it to `XPolicyLab/policy/ApexioPerAction/`.

## Post-train

The data is LeRobot v3 in XPolicyLab's keys (`observation.state` / `action` 14-D in the order above, videos
`observation.images.cam_high`, `cam_left_wrist`, `cam_right_wrist`). Either export it with XPolicyLab's
`scripts/transform_lerobot_v30_format.py "RoboTwin.*.aloha_agilex"`, or convert the RoboTwin 2.0 release HDF5 directly:

```bash
python examples/benchmarks/robotwin/convert_to_lerobot.py ROBOTWIN_HDF5_ROOT DATA      # <task>/episode_<i>/episode_<i>.hdf5 -> LeRobot v3
apexio-peraction data stats --embodiment robotwin_joint14 --data-root DATA --stats-out stats.safetensors
apexio-peraction checkpoint init $PRE/model.safetensors init.safetensors --embodiment robotwin_joint14
```

then `apexio-peraction train --config-dir $PRE model=$M embodiment=robotwin_joint14 data=robotwin training.num_epochs=50 training.max_steps=null ...` as
in the [package README](../../../packages/apexio-peraction/README.md#post-train-robotwin-example) (RoboTwin runs 50
epochs with no step cap, everything else is the package default: min(35000 steps, 10 epochs)). The run directory
(`config.yaml`, `checkpoint_step_<N>.safetensors`, `normalization_stats.safetensors`, `cognition_sys1_processor/`) is all the
eval needs.

## Closed-loop eval (XPolicyLab)

The adapter uses only apexio's public surface, `apexio-peraction serve core` and the [policy protocol](../../../docs/protocols/policy.md)
(`apexio.wire.policy.PolicyClient`, `fit_image`): the same path a robot deploy takes, so nothing in apexio changes for it.

RoboTwin evaluates through XPolicyLab: XPolicyLab is RoboTwin's git submodule, `env_cfg/` is RoboTwin's, and every
run goes through RoboTwin's `scripts/eval_policy.sh`. From scratch:

```bash
# 1. RoboTwin + its eval env (RoboTwin docs: Install & Download)
git clone --recurse-submodules https://github.com/RoboTwin-Platform/RoboTwin.git && cd RoboTwin
conda create -n RoboTwin python=3.10 -y && conda activate RoboTwin
bash scripts/_install.sh          # requirements, pytorch3d, XPolicyLab (updated to main), sapien / mplib patches, cuRobo
bash scripts/_download_assets.sh  # background_texture / embodiments / objects (~15 GB of zips)
# RoboTwin records every episode with an ffmpeg binary on PATH (the pip package "ffmpeg" is not one):
#   apt install ffmpeg   or   conda install -c conda-forge ffmpeg

# 2. the policy directory and the policy env
cp -r /path/to/apexio/examples/benchmarks/robotwin/xpolicylab/ApexioPerAction XPolicyLab/policy/
conda create -n apexio_policy python=3.10 -y && conda activate apexio_policy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # a build for your driver, first
APEXIO_ROOT=/path/to/apexio bash XPolicyLab/policy/ApexioPerAction/install.sh       # XPolicyLab + apexio, editable

# 3. evaluate (from RoboTwin's root, the RoboTwin env active); trim env_cfg/eval/all_tasks.yml for a subset
conda activate RoboTwin
bash scripts/eval_policy.sh multitask --config env_cfg/eval/all_tasks.yml --policy-name ApexioPerAction \
  --checkpoint-file RUN_DIR --env-cfg-type aloha_agilex --action-type joint \
  --policy-conda-env apexio_policy --eval-env-conda-env RoboTwin --test-num 25 --task-config demo_clean
```

Results: `eval_result/multitask/<time>/` (`--output-dir` moves it): `summary.json` (a job's `status: success` means it
ran to the end) and `logs/<job>.log`, whose last line is the task's `Final success rate: k/n`; one video per episode
in `eval_result/<task>/ApexioPerAction/<task_config>/<checkpoint dir name>/<time>/episode<i>.mp4`. A first check: one task
(`tasks: [beat_block_hammer]`, `gpu_ids: "0"`) and `--test-num 2`, about 8 minutes on an H20.
Without a simulator, `EVAL_ENV_TYPE=debug bash XPolicyLab/policy/ApexioPerAction/eval.sh RoboTwin beat_block_hammer
RUN_DIR aloha_agilex joint 0 0 0 apexio_policy RoboTwin` checks the wiring (shapes and IO) only.

* torch first: PyPI's default torch build can need a newer driver than the eval host has (11-2026: CUDA 13, driver
  >= 580). Install a build for your driver (`cu126` / `cu128` on driver >= 525) before `install.sh`, which keeps it.
* `--env-cfg-type aloha_agilex`: XPolicyLab's action profile of RoboTwin's aloha-agilex (6 joints + 1 gripper per arm);
  RoboTwin's README example `arx_x5` has the same dims. The simulated robot comes from `--task-config`.
* `eval.sh` (from XPolicyLab's `demo_policy`) needs `conda` on `PATH` and runs the policy server on `127.0.0.1`
  (`POLICY_SERVER_HOST` overrides): `demo_policy`'s `localhost` hangs where `/etc/hosts` maps localhost to the host's
  own IP (seen on cloud containers), since `wait_for_policy_server.sh` resolves it to 127.0.0.1 and never sees the
  server listen.
* An eval host without internet: set `HF_HUB_OFFLINE=1` (the encoders load from the paths in `config.yaml`).

* `RUN_DIR`: the run directory (or a `checkpoint_step_<N>.safetensors` in it), or its name under the policy's
  `checkpoints/` (XPolicyLab's checkpoint resolution). Its `config.yaml` names the frozen encoders by path
  (`cognition_sys1.model_path`, `vision.model_path`): rewrite them to the eval host's copies. The training-only paths
  (data, stats, `init_weights_path`, `vision.target_stats`: the checkpoint carries the target stats) are not read.
* `EVAL_ENV_TYPE=debug` is XPolicyLab's simulator-free wiring check (shapes and IO); run it first.
* `deploy.yml`: `denoise_steps` 10, `replan_steps` 15 (the whole chunk before replanning), `compile` false,
  `bf16_weights` false (fp32 weights under bf16 autocast, as the published numbers ran);
  `eval_batch` stays false (one `apexio-peraction serve core` holds one episode).

Per policy server, `model.py`:

* starts `python -m apexio_peraction.cli serve core --checkpoint-dir RUN_DIR --host 127.0.0.1 --port <free>` on the policy GPU and
  waits for it to bind (it binds once the model is loaded and warmed up); the server dies with the policy server (`PR_SET_PDEATHSIG`,
  Linux), even on `kill -9`;
* checks the handshake against the robot (`get_robot_action_dim_info(env_cfg_type)`: 6 + 1 per arm) and the cameras
  `head_camera`, `left_wrist_camera`, `right_wrist_camera`;
* `reset` per episode (the cognition_sys1 reads the episode's first frame);
* per `get_action` one `obs`: `vision/cam_head`, `cam_left_wrist`, `cam_right_wrist` colors fitted to the handshake's
  `image_size`, the bare instruction, the state `left_arm_joint_state + left_ee_joint_state + right_arm_joint_state +
  right_ee_joint_state`, `count = replan_steps`; the reply's actions go back as `{left,right}_{arm,ee}_joint_state`
  dicts, one per step.

The RoboTwin protocol of the OpenWAM evals: joint actions, the whole 15-step chunk before replanning, 10 denoise steps,
seed 0, no compile; 50 tasks x 25 episodes per suite (`demo_clean`, `demo_randomized`).
