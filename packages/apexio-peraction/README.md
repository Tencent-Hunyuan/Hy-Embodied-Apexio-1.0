# apexio-peraction

The always-on Perception–Action (PerAction) core and Cognition-Sys1 encoder of Hy-Embodied-Apexio-1.0: post-training on
a robot's LeRobot v3 data and the inference server (`apexio-peraction serve core`, speaking the
[policy protocol](../../docs/protocols/policy.md)). Architecture & report terminology mapping:
[PerAction architecture](../../docs/architecture/peraction.md).

```bash
pip install -e packages/apexio-peraction               # inference
pip install -e "packages/apexio-peraction[train]"      # + post-training
```

| Command | Does |
|---|---|
| `apexio-peraction data stats --embodiment E --data-root D --stats-out S.safetensors` | normalization stats of a dataset |
| `apexio-peraction data export-deploy-info --embodiment E --data-root D --out RUN_DIR` | `deploy_info.json` for a run trained before training wrote it |
| `apexio-peraction checkpoint init PRE/model.safetensors INIT.safetensors --embodiment E` | slice pose100 pretrained weights to the robot (`--model`: default the directory's `model/*.yaml`) |
| `apexio-peraction train [hydra overrides]` | post-training (`torchrun`) |
| `apexio-peraction serve core --checkpoint-dir CKPT [--port 8848]` | the PerAction inference server |
| `apexio-peraction serve cognition-sys1 --checkpoint-dir CKPT` | Cognition-Sys1 alone, on another GPU / host (both servers bind loopback unless `--host`) |

`E` and `M` are a name under `apexio_peraction/configs/{embodiment,model}/` or a yaml path.

## Configs

`apexio-peraction train` composes `configs/train.yaml` from config groups (`embodiment=`, `model=`, `data=`) or an
end-to-end recipe (`+experiment=g2` / `+experiment=robotwin`):

| Group | Packaged | Says |
|---|---|---|
| `embodiment` | `agibot_g2_eef`, `robotwin_joint14` (no default: name the robot; the file name is the embodiment's `name`) | the robot body: cameras (LeRobot video keys), state / action fields `[name, dim, kind]`, grippers, conventions into the pretraining frame, pose100 slot of each field |
| `model` | `base` (default: none), `nano_hy05`, `s_hy05`, `m_hy05`, `s_qwen35` (`<tier>_<Cognition-Sys1>`) | the network (flat `model.*` keys). Post-training: the pretrained directory's `model/<name>.yaml` (`--config-dir <dir> model=<name>`), or a packaged tier |
| `data` | `base` (default), `g2`, `robotwin` | the reader recipe: frames, horizon, image / state augmentation (`g2`: base plus the relative-pose `state_aug`) |
| `experiment` | `g2`, `robotwin` | robot recipes on a packaged model config (`s_qwen35`: set `model.cognition_sys1.model_path`), composing `embodiment`, `model`, `data` and the budget; a released checkpoint is post-trained with `--config-dir <dir> model=<name>` instead |

The embodiment decides the model's cameras and dims (`model.vision.cameras`, `model.layout.action_dim` / `state_dim` /
`gripper_dims`) and is saved in the checkpoint's `config.yaml`; the server reads the body from there.

## A new robot

1. **Data**: a LeRobot v3 dataset with `observation.state`, `action` (per field the command the robot was sent where
   one was recorded and is usable, else the next state, `action[t] == state[t + 1]`; `tools/check_data.py check` says
   which, `deploy_info`'s `action_lead_s` carries it to deploy) and one video per camera.
   `examples/benchmarks/robotwin/convert_to_lerobot.py` is a converter example (RoboTwin HDF5).
2. **Embodiment** `configs/embodiment/<name>.yaml`, the file named as its `name`. **Pick the action space by
   deployment: end-effector poses for a real robot, joint space for RoboTwin** — `agibot_g2_eef.yaml` (eef: 9-D hand
   poses relative to the current hand frame) is the recommended setup for hardware; `robotwin_joint14.yaml` keeps
   RoboTwin's absolute joint actions. Then:
   * `state` / `action`: `[name, dim, kind]` in vector order; `eef_pose` is 9-D xyz + rot6d; kinds: `eef_pose`,
     `eef_wrench`, `gripper_aperture`, `base_pose_se2`, `base_velocity_se2`, `joint_position`, `joint_velocity`,
     `padding`, `other`.
   * `grippers`: 1-D action fields, 1 open .. 0 closed after `invert`; `invert` the ones recorded the other way.
   * `relative`: pose fields whose actions are taken in the current frame (as pretraining's EEF poses); joints stay
     absolute.
   * `flip_rotation`, `masked_state`: see `data/embodiment.py`.
   * `pretrain_slots`: field -> pose100 slot (`left_arm_joints`, `left_eef_pose`, `left_gripper`, `left_dex_hand`, the
     `right_*` ones, `torso_joints`, `torso_lift`, `head_joints`, `mobile_base`, `head_pose`, `head_imu`). Joint and
     dexterous-hand fields may be shorter and take the slot's first dims (e.g. a 6-joint arm takes the first 6 of 7).
     Unlisted fields start at zero.
   * `cameras`: `pretrain: head | left_wrist | right_wrist` (with the same `merge`) keeps that camera's pretrained
     weights; others start fresh.
3. **Model**: the pretrained directory's `model/<name>.yaml` (its tier and Cognition-Sys1); change `model.*` keys on
   the command line if cameras differ.
4. **Data**: `defaults: [base]` plus the changes; `defaults: [g2]` adds `state_aug` for `relative` poses.

## Post-train (RoboTwin example)

```bash
python examples/benchmarks/robotwin/convert_to_lerobot.py ROBOTWIN_HDF5_ROOT DATA --tasks adjust_bottle-aloha-agilex_clean_50-50 --episodes 50
apexio-peraction data stats --embodiment robotwin_joint14 --data-root DATA --stats-out stats.safetensors
PRE=PRETRAINED_DIR M=$(basename $PRE/model/*.yaml .yaml)   # the model config's name, whatever the directory's
apexio-peraction checkpoint init $PRE/model.safetensors init.safetensors --embodiment robotwin_joint14
torchrun --nproc_per_node 8 -m apexio_peraction.cli train --config-dir $PRE model=$M embodiment=robotwin_joint14 data=robotwin \
  data.data_root=DATA data.normalization_stats_path=stats.safetensors \
  training.init_weights_path=init.safetensors 'training.init_weights_new_prefixes=[readout.]' \
  training.distributed=hsdp_zero2 training.batch_size=8 training.num_epochs=50 training.max_steps=null
```

* A pretrained directory holds `model.safetensors` (`format_version` 4; Cognition-Sys1's trained weights are in
  it), `model/<name>.yaml` and `cognition_sys1_processor/`.
* The weights load strictly: `init_weights_new_prefixes` names modules that start fresh (e.g. `[readout.]`).
* `checkpoint init` records the pretrained directory's path in `init.safetensors` (its processor and bundled encoder are
  read from there): slice on the machine that trains, or where that path exists.
* GPU memory: a `*-hy05` Cognition-Sys1 (3.8B parameters) trains with the rest, and its fp32 weights, gradients and
  AdamW state alone take ~61 GB on one GPU, so one 64 GB GPU runs out of memory (at `batch_size=4` already: a smaller
  batch does not help). `hsdp_zero2` shards the optimizer state over the GPUs: 2 x 64 GB train `nano` / `s-hy05` at
  `batch_size=4`, 8 x 64 GB train `m-hy05` at the default 8 (42 GB each). The RynnBrain and UMT5 ones fit on one.
* Multi-node: torchrun's `--nnodes` / `--node_rank` / `--master_addr`, with `training.output_path` on a shared file
  system; `training.batch_size` is per GPU.

## Serve

```bash
apexio-peraction serve core --checkpoint-dir RUN_DIR --port 8848          # binds once loaded and warmed up; --compile-enabled=false: no CUDA graphs, a shorter start
```

```python
from apexio.wire.policy import PolicyClient

client = PolicyClient("127.0.0.1:8848")
pong = client.handshake()  # layout (dims, fields), cameras, image_size, embodiment of the checkpoint
client.send({"type": "reset"})  # a new subgoal: Cognition-Sys1 encodes this subgoal's start frame
reply = client.send(
    {
        "type": "obs",
        "instruction": "adjust the bottle",
        "state": qpos,
        "count": 15,
        "images": {"head_camera": head, "left_wrist_camera": lw, "right_wrist_camera": rw},
    }
)
actions = reply["actions"]  # 15 x action_dim, raw robot units
```

`curl http://HOST:8848/info` (`apexio.wire.policy.fetch_info`) describes what is served ([docs/protocols/policy.md](../../docs/protocols/policy.md#server-info)).

## Evaluate in simulation

Closed-loop RoboTwin 2.0 through [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab):
[examples/benchmarks/robotwin](../../examples/benchmarks/robotwin/README.md#closed-loop-eval-xpolicylab).

## Tests

```bash
python -m pytest tests/peraction              # CPU
scripts/ci/train_smoke.sh ...                      # GPU: 2 training steps on synthetic G2 data, then one served request
```
