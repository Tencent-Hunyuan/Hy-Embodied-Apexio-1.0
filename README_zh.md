<div align="center">

<!-- TODO(release): a logo. -->

<h1>Hy-Embodied-Apexio-1.0</h1>

<h3>面向连续交互运行的常驻感知具身智能体框架<br/>Always-On Perceptual Embodied X-agent for Interactive Operations</h3>

<p><b>Tencent Robotics X &nbsp;·&nbsp; Futian Laboratory &nbsp;·&nbsp; Tencent Hy Team</b></p>

<!-- TODO(release): the arXiv and project page badges once they are published. -->
<p>
  <a href="docs/Hy-Embodied-Apexio-1.0.pdf"><img src="https://img.shields.io/badge/Technical_Report-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white" alt="Technical Report"></a>
  <a href="https://huggingface.co/collections/tencent/hy-embodied-apexio-10"><img src="https://img.shields.io/badge/Hugging_Face-Models-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"></a>
</p>

<p>
  <a href="README.md"><b>English</b></a> &nbsp;|&nbsp; <b>简体中文</b>
</p>

</div>

---

https://github.com/user-attachments/assets/70ee3b15-4ead-4a28-a470-de64c2bfbe03

<br/>

让具身智能体（智能机器人）在开放环境中围绕外部任务与内在需求连续自主运行，需要兼顾持续感知、认知能力、响应速度与计算成本。为此，腾讯 Robotics X、福田实验室与混元团队联合发布 Hy-Embodied-Apexio-1.0（简称 Apexio）。Apexio 是一个分层具身架构（Stratified Embodied AI Architecture）：Always-On 的感知行动层（Perception Action，简称 PerAction）持续感知外部环境与自身内部状态，并执行动作、预测后果；On-Demand（按需介入）的快、慢认知层（Cognition）负责复杂任务理解、推理与规划；Reflexive（反射式）的肢体执行层（Execution）则承担高频肢体控制与物理反馈。面对外部任务与内在需求，系统结合预测偏差与任务进度，动态调配不同层级的能力，形成持续运行的分层协作闭环。

**技术报告：**[Hy-Embodied-Apexio-1.0（PDF）](docs/Hy-Embodied-Apexio-1.0.pdf)。

## 新闻

- **2026-12-03**：代码和预训练权重发布。

## 项目亮点

- **分层具身架构：** 按需认知、常驻感知行动与反射式执行三层，由预测偏差与任务进度协调。
- **成本更低、操作更强：** 长程任务成功率 95%，Sys2 认知成本降低约 74%；RoboTwin 2.0 平均成功率 79.4%（[实验结果](#实验结果)）。
- **轻量模型家族：** `nano` / `s` / `m` 三档 PerAction 核心（0.47B–3.26B，动作延迟 7.8–28.1 ms），Cognition-Sys1 在控制环外运行。
- **任意 Agent 作为 Cognition-Sys2：** 任意兼容 OpenAI 接口的 VLM 或 agent 框架经 [Cognition-Sys2 网关](docs/protocols/cognition_sys2_gateway.md)接入，例如 [DeepSeek Harness](integrations/dsh/README_zh.md)。
- **Coding Agent 指南：** 为 Cursor、Claude Code、Codex 提供分步[指南](#用-coding-agent-上手)。

---

## 快速上手

完整说明见 [docs/getting-started/quickstart.md](docs/getting-started/quickstart.md)。

### 1. 安装

```bash
# 仅运行时（不依赖 PyTorch、无需 GPU、Python >= 3.10）
pip install -e packages/apexio

# 装进已有的 PyTorch（CUDA 12.8+）环境：推理；改成 "packages/apexio-peraction[train]" 再加后训练
pip install -e packages/apexio -e packages/apexio-peraction

# 完整锁定环境（推理 + 后训练，Linux x86_64 + conda，CUDA 12.8+）
bash scripts/setup_env.sh && conda activate apexio
```

### 2. 本地运行完整闭环（无需 GPU）

```bash
python tools/launch_demo.py
```

自动按拓扑顺序拉起全套运行时与模拟机器人，在浏览器打开 **http://127.0.0.1:8800** 即可实时查看相机流、每步延迟瀑布图、Event Trigger 信号与 Hold / 急停控制（`Ctrl-C` 优雅关闭全部进程）。在 GPU 机器上加 `--checkpoint-dir tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin` 即可切换为真实 PerAction 模型闭环（Hugging Face 访问权限同第 3 步）。

### 3. 加载预训练或后训练模型

检查点从 Hugging Face 下载，加载时重建的 DINOv3 视觉编码器是 gated 仓库：先申请 [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)（`nano` 用 [`facebook/dinov3-vitb16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)）的访问权限，再执行一次 `hf auth login`。

```python
import numpy as np
from apexio_peraction import PerActionInferenceEngine

engine = PerActionInferenceEngine.from_pretrained(
    "tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin",
    device="cuda:0",
)
result = engine.predict(
    images={"head": head_rgb, "left_wrist": lw_rgb, "right_wrist": rw_rgb},
    state=np.zeros(14, dtype=np.float32),
    instruction="adjust the bottle",
)
actions = result.actions  # (15, 14)，机器人原始单位
```

或直接启动 Policy Protocol v3 推理服务：

```bash
apexio-peraction serve core --checkpoint-dir tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin --port 8848
```

---

## 系统与模型架构

<div align="center">
  <img src="docs/images/report/2-architecture.png" width="800" alt="Hy-Embodied-Apexio-1.0 架构：上层为按需认知层（Cognition-Sys2 & Cognition-Sys1），下层为常驻 PerAction 核心">
</div>

<br/>

- **认知层（按需）：** **Router**（`TaskRouter`）将常规请求直达 **Cognition-Sys1**，复杂请求交由 **Cognition-Sys2**。Sys2（`apexio cognition-sys2`）负责推理与子目标规划；Sys1（`cognition_sys1`）将每个子目标与当前画面编码为 32 个缓存目标表征。
- **感知行动层（常驻，≥ 15 Hz，`PerActionCore`）：** 同一 MoT 主干内统一目标无关的**感知专家**、目标条件化的**行动专家**（动作块、子目标进度）与行动条件化的**预测专家**（未来视觉特征与本体状态）；**Event Trigger**（`apexio trigger`）将预测偏差与阶段完成上报至 Router。
- **执行层（反射式）：** 高频肢体控制；Hy-Apexio-1.0 中由机器人自身的底层控制器承担。

> 进程、闭环与端口：[docs/architecture/overview_zh.md](docs/architecture/overview_zh.md)（[English](docs/architecture/overview.md)）；报告术语与代码对照：[docs/architecture/peraction.md](docs/architecture/peraction.md#in-the-technical-report)。

---

## 实验结果

- **真机持续运行：** 四轮试验成功率 95%（Harness VLA 为 80%），每分钟 Sys2 输入 token 比固定 5 秒轮询降低约 74%；3 次 30 分钟连续运行全部完成（Harness VLA 为 1/3）。
- **按需唤醒：** 唤醒准确率 95%，事件召回率 100%（轮询基线最高 57%）。
- **操作能力：** RoboTwin 2.0 平均成功率 79.4%，动作前向 28.1 ms；真机双臂单技能平均成功率 83.3%，较 π0.5 提升 16.6 个百分点。

### RoboTwin 2.0

<div align="center">
  <img src="docs/images/report/3-robotwin.png" width="640" alt="RoboTwin 2.0 Co-train 基准上的任务成功率：Hy-Embodied-Apexio-1.0 与 VLA、WAM 基线对比（技术报告 Table 6）">
</div>

*[技术报告](docs/Hy-Embodied-Apexio-1.0.pdf) Table 6：50 项双臂任务，`clean-only` 协议。C2C：干净场景训练与测试；C2R：干净场景训练、域随机化场景测试。Cognition-Sys2（`gemini-nano-banana-2.1`）仅在任务开始时删除画面中的干扰物。*

---

## 模型

### 预训练基座权重（`pose100`）

在 100 维统一全身槽位上预训练；后训练前用 `apexio-peraction checkpoint init <repo_id> init.safetensors --embodiment <robot>` 切片到目标本体，或用 `PerActionCore.from_pretrained("<repo_id>")` 直接加载。

| 规模 | MoT 宽度 × 层数（头数） | 视觉编码器 | Cognition-Sys1（控制环外缓存） | PerAction 参数量 | 动作块（4 步） | 完整闭环（+1 步预测） | Checkpoint |
|:---:|:---:|---|---|:---:|:---:|:---:|---|
| **`nano`** | `768 × 16` (12) | DINOv3 ViT-B/16 | `HY-Embodied-0.5`（总参数 4B，激活 2.2B） | **0.47B** | **7.8 ms** | **9.7 ms** | [`tencent/Hy-Embodied-Apexio-1.0-nano-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-nano-hy05) |
| **`s`** | `1024 × 28` (16) | DINOv3 ViT-L/16 | `HY-Embodied-0.5`（总参数 4B，激活 2.2B） | **1.46B** | **17.5 ms** | **20.6 ms** | [`tencent/Hy-Embodied-Apexio-1.0-s-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-hy05) |
| **`m`** | `1664 × 28` (26) | DINOv3 ViT-L/16 | `HY-Embodied-0.5`（总参数 4B，激活 2.2B） | **3.26B** | **28.1 ms** | **34.9 ms** | [`tencent/Hy-Embodied-Apexio-1.0-m-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-hy05) |
| **`s`** *(RynnBrain Sys1)* | `1024 × 28` (16) | DINOv3 ViT-L/16 | `RynnBrain1.1-2B` | **1.46B** | **17.5 ms** | **20.6 ms** | [`tencent/Hy-Embodied-Apexio-1.0-s-rynn1.1`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-rynn1.1) |
| **`nano`** *(纯文本对照)* | `768 × 16` (12) | DINOv3 ViT-B/16 | `UMT5-small-trim32k`（35M，冻结） | **0.47B** | **7.8 ms** | **9.7 ms** | [`tencent/Hy-Embodied-Apexio-1.0-nano-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-nano-umt5) |
| **`s`** *(纯文本对照)* | `1024 × 28` (16) | DINOv3 ViT-L/16 | `UMT5-small-trim32k`（35M，参与训练） | **1.46B** | **17.5 ms** | **20.6 ms** | [`tencent/Hy-Embodied-Apexio-1.0-s-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-umt5) |
| **`m`** *(纯文本对照)* | `1664 × 28` (26) | DINOv3 ViT-L/16 | `UMT5-small-trim32k`（35M，冻结） | **3.26B** | **28.1 ms** | **34.9 ms** | [`tencent/Hy-Embodied-Apexio-1.0-m-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-umt5) |

*表格延迟为[技术报告](docs/Hy-Embodied-Apexio-1.0.pdf) Table 1 / Table 4 在单张 NVIDIA RTX 5090 D v2 上的模型前向耗时中位数（`bf16`、batch 1、三路相机、开启 compile、4 步动作去噪）。完整闭环另加 1 步后果预测，它复用 Stage 1 感知专家 KV cache，`nano` / `s` / `m` 单独耗时 2.3 / 4.4 / 7.4 ms。*

### 后训练任务权重

| 基准 / 本体 | 规模与 Sys1 | 动作空间 | Checkpoint |
|---|---|---|---|
| **RoboTwin 2.0**（50 任务） | `m` + `HY-Embodied-0.5` | 14-D 关节空间 | [`tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin) |

---

## 用 coding agent 上手

在 coding agent（**Cursor**、**Claude Code**、**Codex** 等）里打开本仓库，说明要做什么：

| 你说 | Agent 按这份指南做 |
|---|---|
| *"帮我部署到我的机器人上"* | [部署到机器人](docs/agent/deploy_zh.md) |
| *"用我机器人的数据后训练"* | [后训练](docs/agent/post_train_zh.md) |
| *"复现 RoboTwin 的成绩"* | [复现 RoboTwin 成绩](docs/agent/robotwin_eval_zh.md) |
| *"在机器人上能跑，但效果不好"* | [跑得起来但效果差](docs/agent/troubleshoot_zh.md) |
| *"换成我自己的策略"*、*"换一个大模型"*、*"加一个门磁传感器"*、*"接到 LIBERO 上"* | [扩展 Apexio](docs/agent/extend_zh.md) |
| *"检查安装"*、*"看看这段录制"*、*"改模型结构"* | [检查、研究和修改 Apexio](docs/agent/develop_zh.md) |

装环境、决定哪台机器跑什么、沿途的检查，都是各份指南里的步骤。agent 先读 [AGENT_README](docs/agent/README_zh.md)，然后每次问几个问题，直到方案定下来。不用 agent 的话，这些指南本身就是可以照着做的分步说明。

---

## 引用

<!-- TODO(release): the arXiv identifier once it is published. -->

```bibtex
@techreport{hyembodiedapexio2026,
  title       = {Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations},
  author      = {Weijie Zhou and Yuyang Zhang and Zibo Zhang and Chengwei Zhu and Yufei Huang and Zeyu Huang and
                 Yuchun Guo and Haitao Lin and Minghui Wang and Yubo Dong and Kaixuan Wang and Xingyu Zhou and
                 Mingming Yu and Lingzhu Xiang and Lingchen and Yajuan Zhu and Yueyu Long and Yuchen Si and Zisheng Lu and
                 He Zhang and Zhengyou Zhang},
  institution = {Tencent Robotics X, Futian Laboratory, Tencent Hy Team},
  year        = {2026},
  url         = {https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0},
}
```

## 致谢

PerAction 基于 **[HY-Embodied-0.5](https://huggingface.co/tencent/HY-Embodied-0.5)**、**[RynnBrain](https://github.com/alibaba-damo-academy/RynnBrain)** 和 **[UMT5](https://huggingface.co/google/umt5-small)**（Cognition-Sys1）、**[DINOv3](https://github.com/facebookresearch/dinov3)**（视觉编码器）和 **[Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding)**（subgoal teacher）。后训练读取 **[LeRobot](https://github.com/huggingface/lerobot) v3** 数据集，仿真评测通过 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) 运行 **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)**，真机参考示例是智元 **AgiBot G2**。训练数据加载和部分其他代码参考了 [OpenWAM](https://openwam-official.github.io/)，100 维全身槽位设计（`pose100`）参考了 [InternW0-Δ](https://github.com/InternRobotics/InternW0-Delta) 的统一槽位。

## 许可证

Apache-2.0：[LICENSE](LICENSE)，适用于代码和发布的 PerAction 权重；LICENSE 里也列出了本仓库包含的第三方代码。`*-hy05` 检查点（含 `-m-hy05-RoboTwin`）的 Cognition-Sys1 由 HY-Embodied-0.5 训练而来，带有其派生参数，因此同时受 Tencent HY Community License 约束。PerAction 所基于的模型（[HY-Embodied-0.5](https://huggingface.co/tencent/HY-Embodied-0.5)、[RynnBrain](https://github.com/alibaba-damo-academy/RynnBrain)、[UMT5](https://huggingface.co/google/umt5-small)、[DINOv3](https://github.com/facebookresearch/dinov3)、[Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding)）遵循各自发布方的许可，使用前请阅读各自的模型卡。其中 RynnBrain、UMT5 和 Qwen3-Embedding 是 Apache-2.0；HY-Embodied-0.5 权重遵循 Tencent HY Community License；DINOv3 遵循 Meta 的 [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/)，再分发由它衍生的权重时也适用。可选的训练中世界模型可视化（`training.prediction_visualizer`，默认关闭）会加载 RAEv2 的 decoder 代码和权重，它们是 CC BY-NC 4.0，仅限非商业用途。所有外部资产及其许可见 [AGENT_README](docs/agent/README_zh.md#外部资产)。
