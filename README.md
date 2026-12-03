<div align="center">

<!-- TODO(release): a logo. -->

<h1>Hy-Embodied-Apexio-1.0</h1>

<h3>Always-On Perceptual Embodied X-agent for Interactive Operations</h3>

<p><b>Tencent Robotics X &nbsp;·&nbsp; Futian Laboratory &nbsp;·&nbsp; Tencent Hy Team</b></p>

<!-- TODO(release): the arXiv and project page badges once they are published. -->
<p>
  <a href="docs/Hy-Embodied-Apexio-1.0.pdf"><img src="https://img.shields.io/badge/Technical_Report-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white" alt="Technical Report"></a>
  <a href="https://huggingface.co/collections/tencent/hy-embodied-apexio-10"><img src="https://img.shields.io/badge/Hugging_Face-Models-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"></a>
</p>

<p>
  <b>English</b> &nbsp;|&nbsp; <a href="README_zh.md"><b>简体中文</b></a>
</p>

</div>

---

https://github.com/user-attachments/assets/70ee3b15-4ead-4a28-a470-de64c2bfbe03

<br/>

For an embodied agent (an intelligent robot) to run continuously and autonomously in open environments, driven by external tasks and internal needs, it has to balance continuous perception, cognitive capability, response speed and compute cost. To this end, Tencent Robotics X, Futian Laboratory and the Tencent Hy Team release Hy-Embodied-Apexio-1.0 (Apexio). Apexio is a Stratified Embodied AI Architecture: the Always-On Perception–Action tier (PerAction) continuously perceives the external environment and the robot's internal state, executes actions and predicts their consequences; the On-Demand fast and slow Cognition tier handles complex task understanding, reasoning and planning; the Reflexive Execution tier handles high-frequency body control and physical feedback. Facing external tasks and internal needs, the system combines prediction errors with task progress to allocate the capabilities of each tier dynamically, forming a continuously running stratified collaboration loop.

**Technical report:** [Hy-Embodied-Apexio-1.0 (PDF)](docs/Hy-Embodied-Apexio-1.0.pdf).

## News

- **2026-12-03**: code and pretrained checkpoints released.

## Project Highlights

- **Stratified Embodied Architecture:** On-demand Cognition, always-on PerAction and reflexive Execution, coordinated by prediction errors and task progress.
- **Lower Cognition Cost, Stronger Manipulation:** 95% long-horizon success at about 74% lower Cognition-Sys2 cost; 79.4% average success on RoboTwin 2.0 ([Results](#results)).
- **Lightweight Model Family:** `nano` / `s` / `m` PerAction cores (0.47B–3.26B, 7.8–28.1 ms per action), with Cognition-Sys1 outside the control loop.
- **Any Agent as Cognition-Sys2:** Any OpenAI-compatible VLM or agent harness connects through the [Cognition-Sys2 gateway](docs/protocols/cognition_sys2_gateway.md), e.g. [DeepSeek Harness](integrations/dsh/README.md).
- **Coding Agent Guides:** Step-by-step [guides](#get-started-with-a-coding-agent) for Cursor, Claude Code and Codex.

---

## Architecture

<div align="center">
  <img src="docs/images/report/2-architecture.png" width="800" alt="Hy-Embodied-Apexio-1.0 architecture: On-Demand Cognition (Sys2 & Sys1) above the Always-On PerAction core">
</div>

<br/>

- **Cognition (on-demand):** the **Router** (`TaskRouter`) sends routine requests to **Cognition-Sys1** and complex ones to **Cognition-Sys2**. Sys2 (`apexio cognition-sys2`) reasons and plans subgoals; Sys1 (`cognition_sys1`) encodes each subgoal and the current views into 32 cached goal tokens.
- **PerAction (always-on, ≥ 15 Hz, `PerActionCore`):** one MoT backbone with a goal-blind **Perception Expert**, a goal-conditioned **Action Expert** (action chunks, subgoal progress) and an action-conditioned **Prediction Expert** (future visual features and state). The **Event Trigger** (`apexio trigger`) reports deviations and stage completions to the Router.
- **Execution (reflexive):** high-rate body control; in Hy-Apexio-1.0, the robot's own low-level controller.

> Processes, loops and ports: [docs/architecture/overview.md](docs/architecture/overview.md) ([中文](docs/architecture/overview_zh.md)); report terms mapped to code: [docs/architecture/peraction.md](docs/architecture/peraction.md#in-the-technical-report).

---

## Quick Start

Full walk-through: [docs/getting-started/quickstart.md](docs/getting-started/quickstart.md).

### 1. Install

```bash
# Runtime only (no PyTorch, no GPU, Python >= 3.10)
pip install -e packages/apexio

# Into an existing PyTorch (CUDA 12.8+) environment: inference; "packages/apexio-peraction[train]" adds post-training
pip install -e packages/apexio -e packages/apexio-peraction

# Full pinned environment (inference + post-training, Linux x86_64 + conda, CUDA 12.8+)
bash scripts/setup_env.sh && conda activate apexio
```

### 2. Run the Full Closed Loop Locally (No GPU)

```bash
python tools/launch_demo.py
```

Starts the whole runtime and a simulated robot in dependency order; open **http://127.0.0.1:8800** in a browser for the
live camera frames, per-step latency waterfalls, Event Trigger signals, and Hold / E-Stop controls (`Ctrl-C` shuts every
process down cleanly). Pass `--checkpoint-dir tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin` on a GPU host to close the
loop with the real PerAction model instead of the mock policy (Hugging Face access as in step 3).

### 3. Load a Pretrained or Post-Trained Model

The checkpoints download from Hugging Face, and the DINOv3 vision encoder they rebuild is a gated repository: request
access to [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
(`nano`: [`facebook/dinov3-vitb16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)),
then run `hf auth login` once.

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
actions = result.actions  # (15, 14), raw robot units
```

Or serve it directly over Policy Protocol v3:

```bash
apexio-peraction serve core --checkpoint-dir tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin --port 8848
```

---

## Results

- **Real robot, continuous operation:** 95% success on 4-round trials (Harness VLA: 80%) with about 74% fewer Cognition-Sys2 input tokens per minute than 5 s polling; 3/3 30-minute runs (Harness VLA: 1/3).
- **On-demand wake-up:** 95% precision and 100% event recall (polling baselines: at most 57%).
- **Manipulation:** 79.4% average on RoboTwin 2.0 at 28.1 ms per action; 83.3% on real-robot bimanual skills, 16.6 points above π0.5.

### RoboTwin 2.0

<div align="center">
  <img src="docs/images/report/3-robotwin.png" width="640" alt="Task success rates on the RoboTwin 2.0 Co-train benchmark: Hy-Embodied-Apexio-1.0 against VLA and WAM baselines (Table 6 of the technical report)">
</div>

*Table 6 of the [technical report](docs/Hy-Embodied-Apexio-1.0.pdf): 50 bimanual tasks, `clean-only` protocol. C2C: trained and tested in clean scenes; C2R: trained in clean scenes, tested in domain-randomized ones. Cognition-Sys2 (`gemini-nano-banana-2.1`) removes distractors from the views once at task start.*

---

## Models

### Pretrained Foundation Checkpoints (`pose100`)

Pretrained on 100-D whole-body slots; slice to your robot via `apexio-peraction checkpoint init <repo_id> init.safetensors --embodiment <robot>` or inspect directly via `PerActionCore.from_pretrained("<repo_id>")`.

| Tier | MoT Width × Depth (Heads) | Visual Encoder | Cognition-Sys1 (Cached Outside Loop) | PerAction Params | Action (4-step) | Full Loop (+1-step Pred.) | Checkpoint |
|:---:|:---:|---|---|:---:|:---:|:---:|---|
| **`nano`** | `768 × 16` (12) | DINOv3 ViT-B/16 | `HY-Embodied-0.5` (4B total, 2.2B active) | **0.47B** | **7.8 ms** | **9.7 ms** | [`tencent/Hy-Embodied-Apexio-1.0-nano-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-nano-hy05) |
| **`s`** | `1024 × 28` (16) | DINOv3 ViT-L/16 | `HY-Embodied-0.5` (4B total, 2.2B active) | **1.46B** | **17.5 ms** | **20.6 ms** | [`tencent/Hy-Embodied-Apexio-1.0-s-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-hy05) |
| **`m`** | `1664 × 28` (26) | DINOv3 ViT-L/16 | `HY-Embodied-0.5` (4B total, 2.2B active) | **3.26B** | **28.1 ms** | **34.9 ms** | [`tencent/Hy-Embodied-Apexio-1.0-m-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-hy05) |
| **`s`** *(RynnBrain Sys1)* | `1024 × 28` (16) | DINOv3 ViT-L/16 | `RynnBrain1.1-2B` | **1.46B** | **17.5 ms** | **20.6 ms** | [`tencent/Hy-Embodied-Apexio-1.0-s-rynn1.1`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-rynn1.1) |
| **`nano`** *(text-only ref.)* | `768 × 16` (12) | DINOv3 ViT-B/16 | `UMT5-small-trim32k` (35M, frozen) | **0.47B** | **7.8 ms** | **9.7 ms** | [`tencent/Hy-Embodied-Apexio-1.0-nano-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-nano-umt5) |
| **`s`** *(text-only ref.)* | `1024 × 28` (16) | DINOv3 ViT-L/16 | `UMT5-small-trim32k` (35M, trained) | **1.46B** | **17.5 ms** | **20.6 ms** | [`tencent/Hy-Embodied-Apexio-1.0-s-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-umt5) |
| **`m`** *(text-only ref.)* | `1664 × 28` (26) | DINOv3 ViT-L/16 | `UMT5-small-trim32k` (35M, frozen) | **3.26B** | **28.1 ms** | **34.9 ms** | [`tencent/Hy-Embodied-Apexio-1.0-m-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-umt5) |

*Table 1 / Table 4 of the [technical report](docs/Hy-Embodied-Apexio-1.0.pdf): pure model-forward medians on an NVIDIA RTX 5090 D v2 (`bf16`, batch 1, 3 views, compiled, 4 action denoising steps). The full loop adds the 1-step consequence prediction, which reuses the Stage 1 Perception KV cache and takes 2.3 / 4.4 / 7.4 ms on its own for `nano` / `s` / `m`.*

### Post-Trained Task Checkpoints

| Benchmark / Robot | Tier & Sys1 | Action Space | Checkpoint |
|---|---|---|---|
| **RoboTwin 2.0** (50 tasks) | `m` + `HY-Embodied-0.5` | 14-D joint space | [`tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin) |

---

## Get started with a coding agent

Open this repository in a coding agent (**Cursor**, **Claude Code**, **Codex**, ...) and state what you want to do:

| Say | The Agent Follows |
|---|---|
| *"Deploy it on my robot"* | [Deploy on a robot](docs/agent/deploy.md) |
| *"Post-train it on my robot's data"* | [Post-train](docs/agent/post_train.md) |
| *"Reproduce the RoboTwin numbers"* | [RoboTwin eval](docs/agent/robotwin_eval.md) |
| *"It runs on the robot, but badly"* | [Troubleshoot](docs/agent/troubleshoot.md) |
| *"Use my own policy"*, *"use another LLM"*, *"add a door sensor"*, *"plug it into LIBERO"* | [Extend](docs/agent/extend.md) |
| *"Check the install"*, *"look at this recording"*, *"change the model"* | [Develop](docs/agent/develop.md) |

Setting up the environment, deciding which machine runs what, and the checks along the way are all steps of the guides.
The agent reads [AGENT_README](docs/agent/README.md) first, then asks a few questions at a time until the plan is
settled. Without an agent, the guides are step-by-step instructions you can follow yourself.

---

## Citation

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

## Acknowledgements

PerAction builds on **[HY-Embodied-0.5](https://huggingface.co/tencent/HY-Embodied-0.5)**, **[RynnBrain](https://github.com/alibaba-damo-academy/RynnBrain)** and **[UMT5](https://huggingface.co/google/umt5-small)** (Cognition-Sys1), **[DINOv3](https://github.com/facebookresearch/dinov3)** (vision encoder) and **[Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding)** (subgoal teacher). Post-training reads **[LeRobot](https://github.com/huggingface/lerobot) v3** datasets, the simulated evaluation runs **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)** through [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), and the real-robot reference example is an **AgiBot G2**. The training data loading and parts of the other code were written with reference to [OpenWAM](https://openwam-official.github.io/), and the 100-D whole-body slot layout (`pose100`) with reference to the canonical slots of [InternW0-Δ](https://github.com/InternRobotics/InternW0-Delta).

## License

Apache-2.0: [LICENSE](LICENSE), for the code and the released PerAction weights, which also lists the third-party code
this repository includes. The Cognition-Sys1 of the `*-hy05` checkpoints (`-m-hy05-RoboTwin` included) is trained from
HY-Embodied-0.5, so those checkpoints carry parameters derived from it and are also subject to the Tencent HY Community
License. The models our stack builds on ([HY-Embodied-0.5](https://huggingface.co/tencent/HY-Embodied-0.5), [RynnBrain](https://github.com/alibaba-damo-academy/RynnBrain), [UMT5](https://huggingface.co/google/umt5-small), [DINOv3](https://github.com/facebookresearch/dinov3), [Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding)) are under their publishers' licenses: read each model card before use. RynnBrain, UMT5, and Qwen3-Embedding are Apache-2.0; HY-Embodied-0.5 weights are under the Tencent HY Community License; DINOv3 is under Meta's [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/), which also covers redistributing weights derived from it. The optional in-training world-model images (`training.prediction_visualizer`, off by default) load RAEv2's decoder code and weights, which are CC BY-NC 4.0: non-commercial use only. Every external asset, with its license: [AGENT_README](docs/agent/README.md#external-assets).
