# PerAction architecture

`apexio_peraction.model.PerActionCore` (`model/core.py`) is the always-on Perception–Action (PerAction) core: a
latent-space Mixture-of-Transformers over three experts that share one multi-head self-attention per layer:

| Expert (`EXPERTS`) | Blocks | Role |
|---|---|---|
| Perception Expert (`perception`) | `V_ctx` (current-frame calibrated DINOv3 features per camera), `S_ctx` (normalised state) | goal-blind observation encoder producing shared per-layer K/V cache |
| Action Expert (`action`) | `cognition_sys1` ($G_t$), `readout` ($R$: progress $\hat{\rho}_t$, subgoal), `intent_queries` ($Q$), `a_tgt` ($A_t^\tau$, denoised via flow matching) | goal-conditioned action generation & subgoal progress tracking |
| Prediction Expert (`prediction`) | `a_cond` ($A_t$, committed actions), `s_tgt` ($s_{t+1:t+H+1}$), `v_tgt` ($v_{t+H}$) | goal-isolated, action-conditioned physical consequence forecasting |

Each MoT layer holds the three experts' weights (`layers.<i>.experts.<name>`); the joint attention keeps them in one
module (`model/components/mot.py`).

* **Cognition-Sys1** (`model/cognition_sys1/`), invoked once per subgoal outside the control loop to produce `K`
  cached goal tokens $G_t$; `apexio-peraction serve cognition-sys1` can run it on another GPU or host. Three kinds in the
  model family:
  * `hy`: HY-Embodied-0.5 MoT (32 full-attention layers, vendored `_vendor/hunyuan_vl_mot/`,
    Apache-2.0, SDPA kernels in `model/cognition_sys1/hy_mot.py`) — default in the released
    `nano / s / m` family (`readout_layers: [6, 11, 16, 21, 26, 31]`), served via `VLMCognitionSys1` (`vlm.py`);
  * `qwen`: a 24-layer Qwen3.5 VLM (`RynnBrain1.1-2B` in the real-robot `s` base, `Qwen3.5-0.8B/2B` in ablations;
    `readout_layers: [3, 7, 11, 15, 19, 23]`) over episode-start frames and the subgoal instruction (`register` or
    `pool` mode), served via `VLMCognitionSys1` (`vlm.py`);
  * `umt5`: a UMT5 encoder (`UMT5-small-trim32k`, 35M) over the bare instruction only, `pool` mode (frozen by default;
    `pool_trainable: true` fine-tunes it with its vocabulary embedding frozen), implemented by `UMT5CognitionSys1`
    (`umt5.py`).
* **vision encoder** (`model/components/vision_encoder.py`): frozen DINOv3 (ViT-B/16 or ViT-L/16) with multi-layer
  feature calibration over `target_layers`, standardised by the checkpoint's `target_mean` / `target_var`. Merged wrist
  cameras use 2×2 spatial patch merging (`ctx_in_merge`) on the Perception input path and 2×2 channel-wise max-pooling
  on the Prediction / QueryDecoder targets. Any camera set works.
* **masking** (`model/components/mot.py`, `BLOCKS`): query sees key iff `rank(k) <= rank(q)`, and Prediction rows
  (`a_cond` rank 5, `s_tgt` rank 6, `v_tgt` rank 7) never attend to Action-branch rows (`cognition_sys1` rank 1,
  `readout` / `intent_queries` rank 2, `a_tgt` rank 3). This enforces strict goal isolation (zero gradient or attention
  leakage from Prediction into Action or Cognition-Sys1).
* **readout** (`model/components/readout.py`): subgoal progress $\hat{\rho}_t$ (21-bin two-hot cross-entropy, an Event
  Trigger signal at deploy) and a train-only auxiliary subgoal token (InfoNCE against frozen `Qwen/Qwen3-Embedding-0.6B`),
  each present when its loss weight is `> 0`. Setting both weights to `0` omits the readout block altogether (matching
  pretrained checkpoints trained without readout; post-training enables readout fresh with
  `training.init_weights_new_prefixes=[readout.]`).
* **intent queries & Query Decoder** (`model/components/query_decoder.py`; `layout.num_intent_queries`, `loss.intent`):
  64 clean learnable rows `Q` in the prefix form a deterministic intent latent read by `A_tgt`. During training,
  `QueryDecoder` regresses per-patch visual residuals $v_{t+H} - v_t$ (`loss.intent`); at deployment it is skipped by
  default (run only if a client explicitly requests `aux.intent: true` for `control.policy.vision_predictor: intent_decoder`).

## In the technical report

Direct correspondence between the *Hy-Embodied-Apexio-1.0* technical report and the codebase:

| Technical Report | Codebase |
|---|---|
| On-Demand Cognition Tier (`Cognition-Sys2`) | `apexio cognition-sys2` (`apexio/cognition_sys2/`), `CognitionSys2Supervisor` & `OneShotDecider` / `GatewayDecider` / `ShadowDecider` |
| On-Demand Cognition Tier (`Cognition-Sys1`, cached goal tokens $G_t$) | `VLMCognitionSys1` / `UMT5CognitionSys1` (`model/cognition_sys1/`), block `cognition_sys1` |
| Trigger Router | `TaskRouter` (`routing.py`) + optional `trigger.gate` (off by default) |
| Always-On PerAction Core | `PerActionCore` (`model/core.py`), package `apexio-peraction`, CLI `apexio-peraction` |
| Perception / Action / Prediction Experts | `EXPERTS = ("perception", "action", "prediction")` (`model/components/mot.py`) |
| Subgoal progress $\hat{\rho}_t$ | `readout.progress_head` (`model/components/readout.py`) |
| Intent queries $Q$ (64) & Query Decoder (train-only) | `intent_queries` (`layout.num_intent_queries`) & `QueryDecoder` (`model/components/query_decoder.py`, skipped at inference by default) |
| Noisy / clean action tokens $A_t^\tau$ / $A_t$ | `a_tgt` / `a_cond` |
| Consequence prediction $\hat{O}_{t+H} = (s_{t+1:t+H+1}, v_{t+H})$ | `s_tgt` & `v_tgt` via Stage 2 KV-cached `rollout_prediction` (`run_deferred_prediction`) |
| Event Trigger | `apexio trigger` (`apexio/trigger/`) |

The three PerAction tiers differ in MoT backbone and DINOv3 visual encoder. All use 192 × 256 three-view RGB inputs
(head + two 2×2-merged wrists), 64 intent queries, an $H = 15$ action horizon, and asymmetric SwiGLU FFN multipliers
`4 / 6 / 2` (`perception / action / prediction`):

| Tier | `backbone` dim × depth (heads) | Vision encoder, `vision.target_layers` | PerAction params |
|---|---|---|---|
| `nano` | `768 × 16` (12) | DINOv3 ViT-B/16, blocks 5–11 | 0.47B |
| `s` | `1024 × 28` (16) | DINOv3 ViT-L/16, odd blocks 11–23 | 1.46B |
| `m` | `1664 × 28` (26) | DINOv3 ViT-L/16, odd blocks 11–23 | 3.26B |

Control-loop parameters include the frozen DINOv3 encoder and all three MoT experts, excluding the subgoal-cached
Cognition-Sys1. `PerActionConfig`'s defaults match the `s` tier; packaged HY-Embodied-0.5 configs live at
`configs/model/{nano,s,m}_hy05.yaml` (plus `configs/model/s_qwen35.yaml`, with end-to-end robot recipes in
`configs/experiment/{g2,robotwin}.yaml`).

## Where the code is

| Layer | File | What |
|---|---|---|
| common | `errors.py`, `artifacts.py`, `config.py` | `PerActionError` hierarchy, checkpoint discovery & HF Hub resolution, uniform config helpers (torch-free) |
| model | `model/core.py` (entry point), `model/losses.py`, `model/sampling.py`, `model/checkpoint.py`, `model/cognition_sys1/`, `model/components/` | `PerActionCore`: `from_config(cfg.model)`, `from_pretrained(repo_or_dir)`, `forward(batch)` (training loss), named inference methods (`encode_cognition_sys1`, `sample`, `sample_with_aux`, `rollout_prediction`), `save_checkpoint` / `load_checkpoint` |
| data | `data/lerobot.py`, `data/embodiment.py`, `data/transforms/normalize.py` | the LeRobot v3 reader, robot body conventions (sharing `apexio.schema.FIELD_KINDS`), and z-score normalizer |
| inference | `inference/config.py`, `inference/engine.py`, `inference/runner.py`, `inference/loader.py`, `inference/preprocessor.py`, `inference/cognition_sys1_client.py`, `inference/compile.py`, `inference/timing.py` | pure inference runtime: `PerActionInferenceEngine.from_pretrained`, `.predict(...)`, Stage 1 action chunk, cached Cognition-Sys1 tokens, Stage 2 KV-cached consequence rollout |
| serve | `serve/config.py`, `serve/core.py`, `serve/cognition_sys1.py`, `serve/info.py` | typed `ServeConfig`, `PerActionServer` (`serve core`), and `CognitionSys1Server` (`serve cognition-sys1`) |
| train | `train/trainer.py`, `train/batch.py`, `train/run_dir.py`, `train/resume_loader.py`, `train/pretrain_slicing.py`, `train/optim.py`, `train/metrics.py`, `train/action_eval.py`, `train/prediction_visualizer.py`, `train/grad_diagnostics.py` | training loop (HSDP ZeRO-2 or DeepSpeed), batching, the run directory, slicing pretrained weights to a body, in-training evaluation |
| cli | `cli/main.py`, `cli/serve.py`, `cli/data.py`, `cli/checkpoint.py`, `cli/train.py` | the `apexio-peraction` command (argparse; `train` hands its arguments to Hydra) |

Layers only import downwards (`tests/test_layering.py`).

## Two-stage non-blocking inference

1. **Stage 1 (`obs` → `action`)**: `PerActionInferenceEngine.generate()` encodes the observation through DINOv3 + Perception
   Expert, runs Action Expert denoising against the cached Cognition-Sys1 goal tokens, skips `QueryDecoder` by default,
   clones the Perception Expert's per-layer K/V cache (`extract_perception_kv`), and immediately returns the action chunk
   plus `aux` (`progress`, `state`, `vision_realized`).
2. **Stage 2 (`prediction` → `prediction_ack`, off the actuation critical path)**: `apexio control` resolves the final
   lane (`PolicyLane` + `PartsLock` + velocity `limits`, `HoldLane` in standby/hold, or `PrepareLane`), writes the
   committed chunk to `control.action` on the stream, and sends that exact committed chunk to `apexio-peraction serve core` via
   `prediction`. The server immediately acknowledges (`prediction_ack`), then runs Stage 2
   `PerActionCore.rollout_prediction` reusing the cached Perception Expert K/V (1-step flow denoising in a dedicated
   CUDA graph) and delivers `aux_prediction` on the next reply.

## Configuration

Every hyperparameter is a flat field of `PerActionConfig` (`model/config.py`) under `model.*`; packaged model tiers
live in `configs/model/{nano_hy05,s_hy05,m_hy05,s_qwen35}.yaml`, and end-to-end robot recipes live
in `configs/experiment/{g2,robotwin}.yaml`. The robot decides `vision.cameras` / `merged_cameras` and
`layout.action_dim` / `state_dim` / `gripper_dims` via `configs/embodiment/<robot>.yaml` (`data/embodiment.py`), saved
into the checkpoint's `config.yaml`.

## A checkpoint directory

`config.yaml` (training config + embodiment), `checkpoint_step_<N>.safetensors` (keys `peraction.*`, metadata
`format_version` `"4"`; frozen pretrained encoders are excluded and rebuilt from `model_path`),
`normalization_stats.safetensors` (`apexio-peraction data stats`), and `cognition_sys1_processor/` (tokenizer, chat template
and image processor as trained).

## The 100-D whole-body slot layout (`pose100`)

Pretraining maps heterogeneous embodiments into a 100-D whole-body state–action vector (Table 8 of the technical
report), per side from base `0` (left) / `40` (right): arm joints `+0:7` (`left_arm_joints` / `right_arm_joints`),
EEF xyz `+7:10` + rot6d `+10:16` (`left_eef_pose` / `right_eef_pose`), parallel-jaw gripper aperture `+16`
(`left_gripper` / `right_gripper`, 1 open .. 0 closed), dexterous hand finger joints `+17:29` (`left_dex_hand` /
`right_dex_hand`); torso joints `29:34` (`torso_joints`), torso vertical lift `39:40` (`torso_lift`), head joints
`74:77` (`head_joints`), mobile base `77:80` (`mobile_base`), head 6-DoF pose `80:89` (`head_pose`), and head 6-axis
IMU `89:95` (`head_imu`).

Post-training does not carry unused slots: `apexio-peraction checkpoint init --embodiment <robot>` slices the pretrained
action / state projections to the target robot's dims according to `pretrain_slots` (unlisted dims start at zero), and
keeps pretrained camera embeddings and QueryDecoder weights for cameras whose `pretrain` matches `head`, `left_wrist`,
or `right_wrist`.

## Changing the architecture and keeping pretrained weights

1. Change `model/core.py` (and its helpers in `model/components/`, `model/losses.py`, `model/sampling.py`) and the
   matching `PerActionConfig` fields. New training inputs flow through `train/batch.py`; new deploy outputs through
   `PerActionInferenceEngine._build_aux` and policy protocol `aux`.
2. List new or reshaped modules in `training.init_weights_new_prefixes='["my_new_head.", "action_in."]'`
   (module paths without the `peraction.` file prefix).
3. Run the CPU tests (`tests/peraction` and `tests/test_layering.py`), then train.
