# ApexioPerAction

apexio's PerAction, a world-action policy, on RoboTwin 2.0 (`aloha_agilex`)
with absolute joint control and 15-step chunks. The adapter starts `apexio-peraction serve core` on the policy GPU and talks the
apexio policy protocol to it, the same path a robot deploy takes; the model code stays in apexio.

Joint space is what RoboTwin evaluates in (`--action-type joint`), so it is the right choice here; a real robot is
better driven with end-effector poses instead (apexio's `configs/embodiment/agibot_g2_eef.yaml`, the
[g2 example](../../../../robots/agibot_g2/README.md)) — that pairing is the configuration to aim for.

## Install

```bash
conda create -n apexio_policy python=3.10 -y && conda activate apexio_policy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # a build for your driver, first
APEXIO_ROOT=/path/to/apexio bash install.sh
```

PyPI's default torch build can need a newer driver than the eval host (11-2026: CUDA 13, driver >= 580); `install.sh`
keeps a torch that is already installed.

## Data Processing

PerAction trains on LeRobot v3 with XPolicyLab's keys: `observation.state` / `action` = left arm joints 6 + left gripper
+ right arm joints 6 + right gripper (14-D), videos `observation.images.cam_high`, `cam_left_wrist`, `cam_right_wrist`
(apexio's `configs/embodiment/robotwin_joint14.yaml`). `scripts/transform_lerobot_v30_format.py "RoboTwin.*.aloha_agilex"`
gives that layout; apexio's `examples/benchmarks/robotwin/convert_to_lerobot.py` converts RoboTwin 2.0 release HDF5 into it directly.

## Train

In apexio (`apexio-peraction data stats`, `checkpoint init`, `train`): see
`examples/benchmarks/robotwin` in the apexio repository. A run directory
(`config.yaml`, `checkpoint_step_<N>.safetensors`, `normalization_stats.safetensors`, `cognition_sys1_processor/`) is what eval
loads; put it under
`checkpoints/` or pass its path as `ckpt_name`. Its `config.yaml` names the frozen encoders by path
(`cognition_sys1.model_path`, `vision.model_path`): they must exist on the eval host.

## Eval

From the RoboTwin root (this directory at `XPolicyLab/policy/ApexioPerAction`, the RoboTwin env active):

```bash
bash scripts/eval_policy.sh multitask --config env_cfg/eval/all_tasks.yml --policy-name ApexioPerAction \
  --checkpoint-file /path/to/run_dir --env-cfg-type aloha_agilex --action-type joint \
  --policy-conda-env apexio_policy --eval-env-conda-env RoboTwin --test-num 25 --task-config demo_clean
```

`deploy.yml`: `denoise_steps` (10), `replan_steps` (15), `compile` (false), `bf16_weights` (false: fp32 weights under
bf16 autocast, as the published numbers ran). `eval_batch` must stay false: one
`apexio-peraction serve core` holds one episode. `eval.sh` runs the policy server on `127.0.0.1` (`POLICY_SERVER_HOST` overrides),
not `demo_policy`'s `localhost`, which hangs where `/etc/hosts` maps localhost to the host's own IP. RoboTwin needs an
`ffmpeg` binary on `PATH` for its episode videos.
