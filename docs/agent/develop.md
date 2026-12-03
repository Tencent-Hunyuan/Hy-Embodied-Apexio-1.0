# Check, study and change Apexio

[中文](develop_zh.md)

The agent guide for the install check (A), offline work on recordings (K) and changes to the model architecture (L).
Read [AGENT_README](README.md) first: its operating rules and stops hold here. Changes to the code also
follow [CONTRIBUTING.md](../../.github/CONTRIBUTING.md).

Each route here runs in three phases, each ending in a
[phase report](README.md#phases-and-their-reports) that the user confirms: **plan** (the route's inputs;
ends at **STOP (plan)**), **build** (the route's steps, with the stops they meet), and **check** (every item of the
route's Must check, with its value).

## A. Check the install

```bash
bash scripts/setup_env.sh     # conda env `apexio`: both packages at the locked versions
conda activate apexio
python -m pytest -q -rs            # the whole suite
```

That is CI's `locked` job. The split below is the install into the user's own environment (Python 3.10 or newer), and
it is the only way to check the layering: the locked environment always has torch, so it cannot show whether
`apexio` really runs without it (CI's `apexio` and `peraction` jobs).

```bash
pip install -e packages/apexio pytest
python -m pytest -q -rs tests/apexio tests/test_layering.py   # no torch needed
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build for the host
pip install -e "packages/apexio-peraction[train]"
python -m pytest -q -rs tests/peraction                        # one training step and one deploy chunk, tiny model, CPU
```

With a GPU and a checkpoint: `python scripts/benchmarks/verify_parity.py CKPT out.npz` (three fixed requests; for G2-layout
checkpoints) and `scripts/ci/train_smoke.sh SYS1_DIR DINOV3 QWEN3_EMB TARGET_STATS.pt` (two training steps on
synthetic data, then the checkpoint served once).

**Done when** the suite passes. That is what CI runs (`.github/workflows/ci.yml`).

### Review

Often wrong:

* `setup_env.sh` exits when the environment already exists: `conda env remove -n apexio` and run it again. Do not
  pip on top of it to patch something in -- what is installed then is no longer the locked set.
* `tests/peraction` uses `pytest.importorskip`: without torch, `av`, `transformers` or `hydra` whole files are
  skipped and the run still looks green.
* torch gets installed into the `apexio`-only environment by accident, which hides an import that should not be
  there. The locked environment always has torch, so it cannot show this either: the layering needs its own
  environment.

Must check:

- [ ] Run with `-rs` and read the skip summary: no `tests/peraction` file is skipped.
- [ ] `setup_env.sh` reached its closing `pip check` (it stops at the first failure).
- [ ] In an environment with `apexio` only, `python -c "import torch"` fails and
  `tests/apexio tests/test_layering.py` pass there.
- [ ] Python is 3.10 or newer (`setup_env.sh` pins 3.11; CI runs `apexio` on 3.10 through 3.13).
- [ ] On a GPU, `scripts/benchmarks/verify_parity.py` against a reference made earlier on the same GPU is bit-identical, and
  `--client-resize` gives the same outputs as without it.

## K. Work offline on recordings

With `hub.recording.dir` set, a session can be replayed: `apexio console --profile P --session DIR`, and
`apexio inspect --session DIR timeline | why --step N | trace | lag | channels | tail <ch>`
([docs/reference/diagnostics.md](../reference/diagnostics.md)). `tests/apexio/fixtures/g2_recording` is a real G2 recording to try them
on (`channels`, `tail`, `at`: it has no `diagnostics.trace`, so `timeline`, `why` and `trace` print nothing for
it). `tests/apexio/test_trigger_replay_golden.py` replays it through the trigger deterministically, which is the
harness for trigger experiments; regenerate its golden file only for an intended change. Control-loop latency under
stream load: `python scripts/benchmarks/control_latency.py 20 30`.

### Review

Often wrong:

* A recording made without `hub.recording.features: true` has no `policy.vision*`, so the trigger's vision signal cannot
  be replayed from it.
* Recorded images are shrunk to `recording.image_long_side` (384), so they are not the frames the policy saw.
* A directory holding several client sessions read as one: `--session-index` picks one (default: the last).
* The trigger golden file regenerated to make a test pass.
* `benchmark_control.py` numbers compared across different machines.

Must check:

- [ ] `apexio inspect --session DIR channels` lists every channel the analysis needs before it starts.
- [ ] A golden file is regenerated only for an intended behaviour change, and the commit says which.
- [ ] Latency comparisons run on the same host and load.

## L. Change the PerAction architecture

Source of truth:
[docs/architecture/peraction.md](../architecture/peraction.md#changing-the-architecture-and-keeping-pretrained-weights).
Change `model/peraction.py` and the matching `PerActionConfig` fields; new training inputs go through `train/batch.py`,
new deploy outputs through `PerActionInferenceEngine._build_aux`. List new or reshaped modules in
`training.init_weights_new_prefixes` so that everything else loads from the pretrained weights. Run
`python -m pytest tests/peraction` and `tests/test_layering.py` (layers import only downwards) before training.

### Review

Often wrong:

* A new or reshaped module left out of `init_weights_new_prefixes`: the strict load stops the run.
* The opposite: a prefix so broad that pretrained modules start fresh without notice.
* A changed checkpoint key layout without a `format_version` bump and a converter in `tools/`.
* A new deploy output sent as a renamed or required field: the policy protocol allows additions only (an optional
  `aux` field, a new capability).
* A lower layer importing a higher one (`model` importing `train`, say).

Must check:

- [ ] `python -m pytest tests/peraction tests/test_layering.py` passes with nothing skipped (`-rs`).
- [ ] `scripts/ci/train_smoke.sh` passes on a GPU.
- [ ] With the change switched off, `scripts/benchmarks/verify_parity.py` on an existing checkpoint is bit-identical to a
  reference recorded before the change.
- [ ] Before the long run, list the model's `state_dict()` keys under each `init_weights_new_prefixes` entry: only
  the intended modules match (nothing logs which modules start fresh).

