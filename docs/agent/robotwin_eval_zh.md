# 复现 RoboTwin 成绩

[English](robotwin_eval.md)

RoboTwin 2.0 闭环评测的 agent 指引（路线 B）；要先重新后训练的，是后训练指引里的
[路线 C](post_train_zh.md#c-在-robotwin-上后训练)。先读 [AGENT_README](README_zh.md)：它的操作规则和停顿点在这里
同样成立。

## 阶段

共四个阶段，每个阶段以一份[阶段报告](README_zh.md#阶段和阶段报告)结束，用户确认后才开始下一个。

1. **方案。** [确认意图](#确认意图)。报告：checkpoint 和编码器的路径、GPU 及其驱动、RoboTwin 是否已装、剩余磁盘、完整协议
   还是子集。停在 **STOP (plan)**。
2. **安装和接线。** [路线 B](#b-robotwin-闭环评测) 第 1 到 3 步。报告：`apexio_policy` 环境里 `torch.cuda.is_available()`
   的结果、`ffmpeg -version`、存在的编码器路径、接线检查的输出、`[ApexioPerAction] serving ...` 这一行。
3. **两个 episode。** 路线 B 第 4 步。报告：`Final success rate: k/2`、耗时、一段 episode 视频（路径）。停在
   **STOP (long run)**。
4. **全量。** 路线 B 第 5 步。报告：按套件列出每个任务的成功率及其均值、每个 job 的状态、与协议的任何偏差；然后按
   [汇报](README_zh.md#汇报)收尾。

## 确认意图

一轮一轮地问，直到路线、它需要的每一项输入以及它的停顿点都确定；确认意图的终点是 **STOP (plan)**。标了 **STOP** 的步骤到了
那一步再带着证据问，不要一开始就全问。

1. 用现成的 RoboTwin checkpoint 评测（路线 B），还是连后训练也复现（先 C 再 B）？
2. checkpoint（已发布的 `tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin`，用 `hf download <repo_id> --local-dir <dir>`
   拷到本地：XPolicyLab 的 `ckpt_name` 只接受路径）或预训练目录、编码器的路径；GPU 及其驱动；RoboTwin 是否已装；约 15 GB 磁盘。
3. 完整协议（路线 B：每套 50 个任务 × 25 个 episode，两套都跑），还是一个子集；子集的结果与公开成绩不可比，要向用户说明。

终点是路线 B 的接线检查和两个 episode 的试跑，然后 **STOP (long run)**，再跑全量。

## B. RoboTwin 闭环评测

准绳：[examples/benchmarks/robotwin/README.md](../../examples/benchmarks/robotwin/README.md#closed-loop-eval-xpolicylab)。

**需要**：Linux、NVIDIA GPU、conda、`PATH` 上有 `ffmpeg` 可执行文件、约 15 GB 空间放 RoboTwin 资产，以及一个在 RoboTwin
上训练出的 run 目录
（`config.yaml`、`checkpoint_step_<N>.safetensors`、`normalization_stats.safetensors`、`cognition_sys1_processor/`），外加它的
`config.yaml` 指定的两个冻结编码器（`cognition_sys1.model_path`、`vision.model_path`）。

1. 把 run 目录 `config.yaml` 里这两个路径改成评测主机上的副本。其中只用于训练的路径不会被读取。
2. 安装 RoboTwin，把 `examples/benchmarks/robotwin/xpolicylab/ApexioPerAction` 复制到 `RoboTwin/XPolicyLab/policy/`，再用
   `install.sh` 创建 `apexio_policy` 环境，完全照示例 README 做。先装与主机驱动匹配的 torch。
3. 不启动模拟器的接线检查：
   `EVAL_ENV_TYPE=debug bash XPolicyLab/policy/ApexioPerAction/eval.sh RoboTwin beat_block_hammer RUN_DIR aloha_agilex joint 0 0 0 apexio_policy RoboTwin`。
4. 一个任务、两个 episode（H20 上约 8 分钟）：把 `env_cfg/eval/all_tasks.yml` 裁成 `tasks: [beat_block_hammer]`、
   `gpu_ids: "0"`，然后运行 `scripts/eval_policy.sh multitask ... --test-num 2`。
5. **STOP (long run)**，带上两个 episode 的结果，然后跑全量：`--test-num 25`，`--task-config demo_clean` 和
   `demo_randomized` 各跑一遍。

**完成标准**：每个 `eval_result/multitask/<time>/logs/<job>.log` 的最后一行是 `Final success rate: k/n`，且
`summary.json` 里每个 job 都是 `status: success`。按套件分别汇报每个任务的成功率及其均值。

要和公开成绩可比，必须保持评测协议：每套 50 个任务 × 每任务 25 个 episode，关节动作，`denoise_steps` 10，
`replan_steps` 15（执行完整个 chunk），seed 0，`compile` false，`bf16_weights` false（见 `deploy.yml`）。

公开成绩见[技术报告](https://arxiv.org/abs/2612.13810)的 RoboTwin 2.0 表格（Table 5–7；Table 6 也在 README 的
[实验结果](../../README_zh.md#实验结果)里）：50 个任务的平均成功率（%），`demo_clean` (C2C) / `demo_randomized` (C2R)。

[路线 C](post_train_zh.md#c-在-robotwin-上后训练)的默认值和技术报告的 Stage 2 配方（Table 9）是两套训练预算，所以汇报成绩时要写明用的是哪套后训练配方。

### Review

易错点：

* PyPI 默认的 torch 需要比主机更新的驱动（2026-11：CUDA 13，驱动 >= 580）。
* `config.yaml` 里仍是训练主机上的编码器路径；评测主机不能联网时，加载会去访问 hub 然后失败（路径改成本地后设
  `HF_HUB_OFFLINE=1`）。
* `pip install ffmpeg` 装的不是 ffmpeg 可执行文件；没有它 RoboTwin 写不出 episode 视频。
* `/etc/hosts` 把 `localhost` 映射到本机 IP 时会卡住（`eval.sh` 已改用 `127.0.0.1`）。
* `eval_batch: true`：一个服务端只持有一个 episode，批量评测会破坏 episode 状态。
* `--checkpoint-file` 指向 run 目录时，serve 的是其中*最新*的 `checkpoint_step_<N>`，不一定是想评的那个。
* 崩掉的 job 被当成 0% 算进均值。

必测项：

- [ ] `apexio_policy` 环境里 `python -c "import torch; print(torch.cuda.is_available())"` 输出 `True`，RoboTwin 环境里
  `ffmpeg -version` 能运行。
- [ ] run 目录 `config.yaml` 里的两个编码器路径在评测主机上存在。
- [ ] 任何模拟器运行之前，`EVAL_ENV_TYPE=debug` 接线检查先通过。
- [ ] 日志行 `[ApexioPerAction] serving <dir> (<file or latest>) ... denoise_steps=10, replan_steps=15` 指向预期的
  checkpoint 和协议参数。
- [ ] `deploy.yml` 未改动（`denoise_steps` 10、`replan_steps` 15、`compile` false、`bf16_weights` false、`eval_batch` false），任务列表含全部
  50 个任务，`--test-num 25`，`demo_clean` 和 `demo_randomized` 都跑了。
- [ ] 每个 job 都是 `status: success`，每个 `Final success rate: k/n` 里的 `n` 都等于 `--test-num`；不满足的 job 要重跑，
  不能算进去。
- [ ] 每套抽看一两个 episode 视频，确认是策略在驱动机械臂，且任务对得上。
- [ ] 跑完后 `nvidia-smi` 里没有残留的 `apexio_peraction.cli serve` 进程。

