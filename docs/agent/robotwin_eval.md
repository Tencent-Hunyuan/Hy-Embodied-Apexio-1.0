# Reproduce the RoboTwin numbers

[中文](robotwin_eval_zh.md)

The agent guide for RoboTwin 2.0 closed-loop evaluation (route B); retraining first is
[route C](post_train.md#c-post-train-on-robotwin) of the post-training guide. Read [AGENT_README](README.md)
first: its operating rules and stops hold here.

## Phases

Four phases, each ending in a [phase report](README.md#phases-and-their-reports) that the user confirms
before the next one starts.

1. **Plan.** [Clarify the goal](#clarify-the-goal). Report: the checkpoint and the encoders' paths, the GPU and its
   driver, whether RoboTwin is installed, free disk, the full protocol or a subset. Ends at **STOP (plan)**.
2. **Setup and wiring.** [Route B](#b-evaluate-in-robotwin-closed-loop) steps 1 to 3. Report:
   `torch.cuda.is_available()` in `apexio_policy`, `ffmpeg -version`, the encoder paths that exist, the wiring check's
   output, the `[ApexioPerAction] serving ...` line.
3. **Two episodes.** Route B step 4. Report: `Final success rate: k/2`, the time it took, one episode video (path).
   Ends at **STOP (long run)**.
4. **The full suite.** Route B step 5. Report: per-task rates and their mean per suite, every job's status, any
   deviation from the protocol; then [Reporting back](README.md#reporting-back).

## Clarify the goal

Ask in rounds until the route, every input it needs and its stops are settled; clarifying ends at **STOP (plan)**.
A step marked **STOP** is asked when it is reached, with its evidence, not up front.

1. Evaluate an existing RoboTwin checkpoint (route B), or post-train it as well (C, then B)?
2. The checkpoint (the released `tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin`, copied locally with `hf download
   <repo_id> --local-dir <dir>`: XPolicyLab's `ckpt_name` takes a path) or the pretrained directory, the encoders'
   paths; the GPU and its driver; RoboTwin installed or not; about 15 GB of disk.
3. The full protocol (route B: 50 tasks x 25 episodes, both suites), or a subset, which is then not comparable with
   published numbers: say so.

Ends in route B's wiring check and its two-episode run, then **STOP (long run)**, then the full suite.

## B. Evaluate in RoboTwin (closed loop)

Source of truth:
[examples/benchmarks/robotwin/README.md](../../examples/benchmarks/robotwin/README.md#closed-loop-eval-xpolicylab).

**Needs**: Linux, an NVIDIA GPU, conda and an `ffmpeg` binary on `PATH`, about 15 GB for RoboTwin's assets, and a
RoboTwin-trained run directory (`config.yaml`, `checkpoint_step_<N>.safetensors`, `normalization_stats.safetensors`,
`cognition_sys1_processor/`)
together with the two frozen encoders its `config.yaml` names (`cognition_sys1.model_path`, `vision.model_path`).

1. Rewrite those two paths in the run's `config.yaml` to the eval host's copies. Training-only paths in it are not read.
2. Install RoboTwin, copy `examples/benchmarks/robotwin/xpolicylab/ApexioPerAction` to `RoboTwin/XPolicyLab/policy/`, and
   create the `apexio_policy` env with `install.sh`, exactly as in the example README. Torch for the host's driver comes
   first.
3. Wiring check without the simulator:
   `EVAL_ENV_TYPE=debug bash XPolicyLab/policy/ApexioPerAction/eval.sh RoboTwin beat_block_hammer RUN_DIR aloha_agilex joint 0 0 0 apexio_policy RoboTwin`.
4. One task, two episodes (about 8 minutes on an H20): trim `env_cfg/eval/all_tasks.yml` to
   `tasks: [beat_block_hammer]`, `gpu_ids: "0"`, and run `scripts/eval_policy.sh multitask ... --test-num 2`.
5. **STOP (long run)** with the two-episode result, then the full suite: `--test-num 25`, once with
   `--task-config demo_clean` and once with `demo_randomized`.

**Done when** every `eval_result/multitask/<time>/logs/<job>.log` ends with `Final success rate: k/n` and
`summary.json` marks each job `status: success`. Report the per-task rates and their mean, per suite.

To be comparable with published numbers, keep the protocol: 50 tasks x 25 episodes per suite, joint actions,
`denoise_steps` 10, `replan_steps` 15 (the whole chunk), seed 0, `compile` false, `bf16_weights` false (`deploy.yml`).

The published numbers are the RoboTwin 2.0 tables of the [technical report](https://arxiv.org/abs/2612.13810)
(Tables 5–7; Table 6 is also in the README's [Results](../../README.md#results)): mean success in % over the 50 tasks,
`demo_clean` (C2C) / `demo_randomized` (C2R).

[route C](post_train.md#c-post-train-on-robotwin)'s defaults are a different budget from the report's Stage 2 recipe
(Table 9), so a report names the post-training recipe next to its numbers.

### Review

Often wrong:

* A PyPI torch that needs a newer driver than the host has (11-2026: CUDA 13, driver >= 580).
* `config.yaml` still points at the training host's encoder paths; on a host without internet the load then tries
  the hub and fails (set `HF_HUB_OFFLINE=1` once the paths are local).
* `pip install ffmpeg` is not an ffmpeg binary; without one RoboTwin cannot write the episode videos.
* `localhost` hangs where `/etc/hosts` maps it to the host IP (`eval.sh` already uses `127.0.0.1`).
* `eval_batch: true`: one server holds one episode, so batching breaks the episode state.
* `--checkpoint-file` pointing at a run directory serves its *latest* `checkpoint_step_<N>`, not necessarily the one meant.
* A crashed job reported as 0% and averaged in.

Must check:

- [ ] `python -c "import torch; print(torch.cuda.is_available())"` prints `True` in `apexio_policy`, and
  `ffmpeg -version` works in the RoboTwin env.
- [ ] The two encoder paths in the run's `config.yaml` exist on the eval host.
- [ ] The `EVAL_ENV_TYPE=debug` wiring check passes before any simulator run.
- [ ] The log line `[ApexioPerAction] serving <dir> (<file or latest>) ... denoise_steps=10, replan_steps=15` names
  the intended checkpoint and protocol values.
- [ ] `deploy.yml` is unchanged (`denoise_steps` 10, `replan_steps` 15, `compile` false, `bf16_weights` false, `eval_batch` false), the task
  list holds all 50 tasks, `--test-num 25`, and both `demo_clean` and `demo_randomized` ran.
- [ ] Every job is `status: success` and every `n` in `Final success rate: k/n` equals `--test-num`; rerun any job
  that is not, instead of counting it.
- [ ] One or two episode videos per suite show the policy driving the arms on the right task.
- [ ] After the run, `nvidia-smi` shows no leftover `apexio_peraction.cli serve` process.

