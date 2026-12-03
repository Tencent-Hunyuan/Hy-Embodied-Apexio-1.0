# 检查、研究和修改 Apexio

[English](develop.md)

安装检查（A）、离线处理录制（K）和修改模型架构（L）的 agent 指引。先读 [AGENT_README](README_zh.md)：它的操作规则和
停顿点在这里同样成立。改代码还要遵守 [CONTRIBUTING.md](../../.github/CONTRIBUTING.md)。

这里每条路线都分三个阶段，每个阶段以一份用户确认过的[阶段报告](README_zh.md#阶段和阶段报告)结束：**方案**（路线的
各项输入；停在 **STOP (plan)**）、**搭建**（路线的各步，遇到的停顿点照停）、**检查**（路线必测项的每一项，附实测值）。

## A. 检查安装

```bash
bash scripts/setup_env.sh     # conda 环境 `apexio`：两个包都按锁定版本装好
conda activate apexio
python -m pytest -q -rs            # 跑全量
```

这就是 CI 的 `locked` job。下面这套分步装是装进用户自己环境的办法（Python 3.10 或更新），也是检查分层的唯一
办法——锁定环境里一定有 torch，看不出 `apexio` 是不是真的不依赖它（CI 的 `apexio` 和 `peraction` job）。

```bash
pip install -e packages/apexio pytest
python -m pytest -q -rs tests/apexio tests/test_layering.py   # 不需要 torch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # 或主机对应的 CUDA 版本
pip install -e "packages/apexio-peraction[train]"
python -m pytest -q -rs tests/peraction                        # 小模型在 CPU 上跑一步训练和一次部署推理
```

有 GPU 和 checkpoint 时：`python scripts/benchmarks/verify_parity.py CKPT out.npz`（三条固定请求；适用于 G2 布局的 checkpoint），以及
`scripts/ci/train_smoke.sh SYS1_DIR DINOV3 QWEN3_EMB TARGET_STATS.pt`（在合成数据上训练两步，再把产出的 checkpoint
serve 一次）。

**完成标准**：全量 pytest 通过。这就是 CI 跑的内容（`.github/workflows/ci.yml`）。

### Review

易错点：

* 环境已存在时 `setup_env.sh` 直接退出：先 `conda env remove -n apexio` 再重跑。不要为了补装什么就往里 pip，
  那样装出来的就不再是锁定的那一套了。
* `tests/peraction` 用了 `pytest.importorskip`：缺 torch、`av`、`transformers` 或 `hydra` 时，整个文件会被跳过，结果看起来
  仍然全绿。
* 不小心把 torch 装进了只装 `apexio` 的环境，掩盖了本不该存在的 import。锁定环境里一定有 torch，所以它也验证不了这件事：
  分层要用它自己的环境。

必测项：

- [ ] 加 `-rs` 运行并读跳过摘要：`tests/peraction` 下没有任何文件被跳过。
- [ ] `setup_env.sh` 跑到了最后的 `pip check`（它遇到第一个失败就会停）。
- [ ] 只装 `apexio` 的环境里没有 torch（`python -c "import torch"` 报错），且 `tests/apexio tests/test_layering.py` 在其中
  通过。
- [ ] Python 3.10 及以上（`setup_env.sh` 固定 3.11；CI 的 `apexio` job 覆盖 3.10 到 3.13）。
- [ ] 在 GPU 上，`scripts/benchmarks/verify_parity.py` 与同一张卡上先前录的参考结果逐位一致，且加 `--client-resize` 与不加的输出相同。

## K. 离线处理录制

设置了 `hub.recording.dir` 后可以回放会话：`apexio console --profile P --session DIR`，以及
`apexio inspect --session DIR timeline | why --step N | trace | lag | channels | tail <ch>`
（[docs/reference/diagnostics.md](../reference/diagnostics.md)）。`tests/apexio/fixtures/g2_recording` 是一段真实 G2 录制，可以拿来试这些命令（`channels`、`tail`、`at`：它没有 `diagnostics.trace`，所以 `timeline`、`why`、`trace` 对它没有输出）。
`tests/apexio/test_trigger_replay_golden.py` 把它确定性地回放给 trigger，是做 trigger 实验的现成框架；只有在有意改变行为时才
重新生成它的 golden 文件。stream 负载下的控制环延迟：`python scripts/benchmarks/control_latency.py 20 30`。

### Review

易错点：

* 没开 `hub.recording.features: true` 的录制里没有 `policy.vision*`，无法从中回放 trigger 的视觉信号。
* 录制的图像被缩到 `recording.image_long_side`（384），不是策略当时看到的帧。
* 一个目录里有多个客户端会话，却当成一个来读：用 `--session-index` 选（默认最后一个）。
* 为了让测试通过而重新生成 trigger 的 golden 文件。
* 拿不同机器上的 `benchmark_control.py` 数字做对比。

必测项：

- [ ] 分析开始前，`apexio inspect --session DIR channels` 列出了分析需要的所有通道。
- [ ] 只有在有意改变行为时才重新生成 golden 文件，并在提交说明里写明改了什么。
- [ ] 延迟对比在同一台主机、同样负载下进行。

## L. 修改 PerAction 架构

准绳：[docs/architecture/peraction.md](../architecture/peraction.md#changing-the-architecture-and-keeping-pretrained-weights)。
修改 `model/peraction.py` 和对应的 `PerActionConfig` 字段；新的训练输入走 `train/batch.py`，新的部署输出走
`PerActionInferenceEngine._build_aux`。把新增或改了形状的模块列进 `training.init_weights_new_prefixes`，其余部分从预训练权重加载。
训练前先跑 `python -m pytest tests/peraction` 和 `tests/test_layering.py`（各层只能向下 import）。

### Review

易错点：

* 新增或改了形状的模块没列进 `init_weights_new_prefixes`：严格加载会让训练停下。
* 反过来：前缀写得太宽，预训练好的模块悄悄从头初始化。
* 改了 checkpoint 的键结构，却没升 `format_version`、没在 `tools/` 里配转换器。
* 新的部署输出以改名或必填字段的形式发送：policy 协议只允许新增（可选的 `aux` 字段、新的能力）。
* 低层 import 了高层（比如 `model` import `train`）。

必测项：

- [ ] `python -m pytest tests/peraction tests/test_layering.py` 通过，且没有任何跳过（`-rs`）。
- [ ] `scripts/ci/train_smoke.sh` 在 GPU 上通过。
- [ ] 改动关闭时，对已有 checkpoint 跑 `scripts/benchmarks/verify_parity.py`，结果与改动前录的参考逐位一致。
- [ ] 正式长跑前，列出模型 `state_dict()` 中落在每个 `init_weights_new_prefixes` 前缀下的键：只有预期的模块被匹配到
  （没有任何日志会告诉你哪些模块是重新初始化的）。

