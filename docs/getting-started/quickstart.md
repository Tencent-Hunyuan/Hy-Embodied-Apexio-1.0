# Quick Start

Apexio runs either **without a GPU** (the full multi-process closed loop and the Operator Console) or **with a released
PerAction checkpoint** from Hugging Face.

## 1. Install

**Option A — Runtime only (no GPU, no PyTorch, Python >= 3.10):**

```bash
pip install -e packages/apexio
```

**Option B — Full pinned environment (inference + post-training, Linux x86_64 + conda):**

```bash
bash scripts/setup_env.sh
conda activate apexio
```

Or install `apexio-peraction` into an existing PyTorch (CUDA 12.8+) environment:

```bash
pip install -e packages/apexio -e packages/apexio-peraction          # inference
pip install -e packages/apexio -e "packages/apexio-peraction[train]" # + post-training
```

## 2. Run the Full Closed Loop Locally (No GPU)

Start the entire stratified runtime (`control`, `hub`, `trigger`, `cognition-sys2`, `console`, a mock policy and a
synthetic robot client):

```bash
python tools/launch_demo.py
```

Open **http://127.0.0.1:8800** in your browser to inspect live camera streams, per-step latency waterfalls, Event
Trigger signals, and operator Hold / E-Stop controls. Press `Ctrl-C` to stop all processes cleanly.

To run the same local stack against a real PerAction checkpoint from Hugging Face (requires GPU and the Hugging Face
access in [step 3](#3-run-peraction-inference)):

```bash
python tools/launch_demo.py \
  --checkpoint-dir tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin \
  --profile examples/robots/robotwin/profile.yaml
```

## 3. Run PerAction Inference

Load the post-trained RoboTwin checkpoint directly from Hugging Face (or a local run directory).

The checkpoints rebuild their frozen DINOv3 vision encoder from Hugging Face, and that is a gated repository: request
access to [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
(`nano`: [`facebook/dinov3-vitb16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)),
then run `hf auth login` once on the machine.

```python
import numpy as np
from apexio_peraction import PerActionInferenceEngine

engine = PerActionInferenceEngine.from_pretrained(
    "tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin",
    device="cuda:0",
)
result = engine.predict(
    images={
        "head": np.zeros((480, 640, 3), dtype=np.uint8),
        "left_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
        "right_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
    },
    state=np.zeros(14, dtype=np.float32),
    instruction="adjust the bottle",
)
print(result.actions.shape)  # (15, 14) in raw robot units
```

To inspect or modify a **pose100 pretrained foundation checkpoint** directly in PyTorch:

```python
import torch
from apexio_peraction import PerActionCore

model = PerActionCore.from_pretrained(
    "tencent/Hy-Embodied-Apexio-1.0-s-hy05",
    device="cuda:0",
    dtype=torch.bfloat16,
)
```

## 4. Serve PerAction over Policy Protocol v3

```bash
apexio-peraction serve core \
  --checkpoint-dir tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin \
  --port 8848
```

Then verify what is being served:

```bash
python tools/inspect_server.py 127.0.0.1:8848
```

## Next Steps

* **Post-train on your own robot (LeRobot v3)**: slice a pose100 pretrained base straight from Hugging Face:
  ```bash
  apexio-peraction checkpoint init tencent/Hy-Embodied-Apexio-1.0-s-hy05 init.safetensors --embodiment robotwin_joint14
  ```
  See [packages/apexio-peraction/README.md](../../packages/apexio-peraction/README.md) or [docs/agent/post_train.md](../agent/post_train.md).
* **Connect a real or simulated robot**: [examples/README.md](../../examples/README.md).
* **Use a coding agent (Cursor / Claude Code / Codex)**: open the repo and follow [docs/agent/README.md](../agent/README.md).
