# Tools

Standalone helper utilities kept intentionally outside the core `apexio` and `apexio-peraction` packages so both core
packages remain minimal and focused on the runtime / model mainline.

## Local Demo & Diagnostics

| Tool | Purpose |
|---|---|
| `tools/launch_demo.py` | Local closed-loop stack launcher (a mock policy without a GPU by default, or `--checkpoint-dir` with a real PerAction run / Hugging Face repo) |
| `tools/run_mock_body.py` | Mock robot body for testing external Cognition-Sys2 agents over the gateway |
| `tools/inspect_server.py` | Inspect `GET /info` of a running `apexio-peraction serve core` or `apexio control` health port |
| `tools/check_link.py` | Measure RTT, TCP throughput, bandwidth requirements, and end-to-end policy request latency |

## Data, Checkpoints & Offline Evaluation

| Tool | Purpose |
|---|---|
| `tools/check_data.py` | Inspect raw datasets (`inventory`), validate LeRobot v3 datasets against an embodiment (`check`), and inspect pose100 slot mappings (`slots`) |
| `tools/evaluate_open_loop.py` | Replay a held-out LeRobot v3 episode open-loop against a running policy server |
| `tools/render_action_overlay.py` | Project predicted action chunks onto camera frames in 2.5D |

## Repository Scripts & Example-Specific Utilities

* Environment, CI, and benchmarks live under `scripts/`:
  * `scripts/setup_env.sh` — pinned conda environment setup
  * `scripts/ci/check_wheels.py` — built-wheel install & import verification
  * `scripts/ci/train_smoke.sh` — 2-step GPU post-training smoke check
  * `scripts/benchmarks/control_latency.py` — control-loop latency under stream load
  * `scripts/benchmarks/verify_parity.py` — bit-exact PerAction GPU numerics check
* Robot / benchmark-specific tools live alongside their examples:
  * `examples/benchmarks/robotwin/convert_to_lerobot.py` — RoboTwin 2.0 HDF5 → LeRobot v3 converter
  * `examples/clients/ros/report.py` — ROS client JSONL recording diagnostics and three-curve plotter
