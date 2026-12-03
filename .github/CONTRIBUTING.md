# Contributing

## Set up

```bash
bash scripts/setup_env.sh   # conda env "apexio": both packages, ruff, mypy, pytest, at the versions locked there
```

## Before a commit

```bash
D="packages tests examples tools scripts"
ruff check $D && ruff format --check $D && mypy
python -m pytest -q -rs tests/apexio tests/test_layering.py tests/examples    # ~1 min, no GPU, no robot
python -m pytest -q -rs tests/peraction                                       # with torch installed
```

CI (`.github/workflows/ci.yml`) runs the same on Python 3.10 to 3.13, with a coverage floor on `apexio`, and installs
both packages from built wheels for `scripts/ci/check_wheels.py` (every source file installed, every module imports, both
commands start). The rules are in `pyproject.toml`. `ruff format` decides the layout: do not hand-align code against it.

## GPU checks

```bash
python scripts/benchmarks/verify_parity.py CKPT out.npz --reference ref.npz                 # PerAction numerics, bit-exact
python scripts/benchmarks/verify_parity.py CKPT out2.npz --reference ref.npz --client-resize # frames fitted as control sends them
scripts/ci/train_smoke.sh SYS1_DIR DINOV3 QWEN3_EMB STATS.pt                                # 2 training steps, then serve
# With a real-robot checkpoint: PerAction served behind control / hub / trigger with a simulated robot (a stalled
# server included), and a changed instruction against an explicit reset. Skipped without APEXIO_PERACTION_CHECKPOINT.
APEXIO_PERACTION_CHECKPOINT=CKPT python -m pytest -q -rs tests/apexio/test_closed_loop.py tests/peraction/test_peraction_server.py -k gpu
```

Control-loop latency under stream load: `python scripts/benchmarks/control_latency.py 20 30`. Traces, health counters and
`apexio inspect`: [docs/reference/diagnostics.md](../docs/reference/diagnostics.md).

## What a change needs

* **A test that fails without it**, for anything with logic in it. Timing-dependent behaviour is tested with a fake
  clock or by waiting on a condition, not with a fixed sleep.
* **The profile reference** (`docs/reference/profile.md`) for a new or changed profile key.
* **A changed default or a new limit states where the number comes from** (a recording, a measurement, a datasheet),
  in the comment next to it. The trigger thresholds and the G2 profile show the form.
* **Changes to how the robot moves** (control lanes, preparation, the applier, limits, the G2 profile) pass
  `tests/apexio/test_closed_loop.py` and say in the commit message whether they ran on a robot.

## What does not change in passing

The contracts ([docs/guides/extending.md](../docs/guides/extending.md#compatibility-promises)): Robot Protocol v2 is frozen, Policy
Protocol v3, the stream schema and the checkpoint format are versioned. Golden tests pin the
wire bytes and the trigger's behaviour on a recording; regenerate one only for a change that is meant to move it,
and say so. PerAction's numerics are checked against a reference on a GPU (`scripts/benchmarks/verify_parity.py`): a change that
is not bit-exact says so and comes with a new reference. A change to `apexio-peraction` or to control's policy path
also runs the [GPU checks](#gpu-checks).

Layering is tested (`tests/test_layering.py`): `apexio` does not import torch, its components meet only through
`apexio.stream`, and `apexio-peraction` uses nothing of `apexio` but `apexio.wire`.

## Commits

One change per commit, in the imperative or as a statement of what is now true; the subject says what changed for a
reader of the log, the body why and how it was checked.

## Security

See [SECURITY.md](SECURITY.md). Do not open a public issue for something that could move a robot.
