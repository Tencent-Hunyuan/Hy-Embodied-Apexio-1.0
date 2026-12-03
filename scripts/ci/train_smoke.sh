#!/usr/bin/env bash
# GPU smoke of the post-training entry point (not part of the CPU suite): a synthetic G2 dataset, a shrunk backbone,
# the frozen pool Cognition-Sys1, the default backend (hsdp_zero2) on one GPU, 2 optimizer steps, then the saved
# checkpoint served once.
#
#   scripts/ci/train_smoke.sh SYS1_DIR DINOV3_DIR QWEN3_EMBEDDING_DIR TARGET_STATS.pt [OUT_DIR]
#
# SYS1_DIR: a VLM for Cognition-Sys1 (Qwen3.5-2B, RynnBrain1.1-2B). The recipe is configs/experiment/g2.yaml.
# TARGET_STATS.pt: {"mean", "var"} of the calibrated target (a pretrained checkpoint's peraction.target_mean / target_var).
set -euo pipefail
[ $# -ge 4 ] || { sed -n 2,7p "$0"; exit 2; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${5:-$(mktemp -d)}
PYTHONPATH="$ROOT/tests/peraction${PYTHONPATH:+:$PYTHONPATH}" python -c "from synthetic_eef import make_dataset; make_dataset('$OUT/data')"
python -m apexio_peraction.cli data stats --embodiment agibot_g2_eef --data-root "$OUT/data" --stats-out "$OUT/stats.safetensors"
torchrun --nproc_per_node 1 --master_port "${MASTER_PORT:-29571}" -m apexio_peraction.cli train +experiment=g2 \
  data.data_root="$OUT/data" data.normalization_stats_path="$OUT/stats.safetensors" data.val_every=0 \
  data.image_aug.enabled=false \
  model.cognition_sys1.model_path="$1" model.cognition_sys1.mode=pool model.vision.model_path="$2" \
  model.readout.subgoal_teacher="$3" model.vision.target_stats="$4" \
  model.backbone.dim=256 model.backbone.depth=2 model.backbone.heads=4 \
  training.batch_size=2 training.max_steps=2 training.num_epochs=null \
  training.dataset_num_workers=0 training.output_path="$OUT/run" training.grad_diagnostics=false project.seed=0
python "$ROOT/scripts/benchmarks/verify_parity.py" "$(ls -d "$OUT"/run/*/ | head -1)" "$OUT/serve.npz"
echo "train smoke OK: $OUT"
