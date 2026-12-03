# Diagnostics

Every control request is one trace (`kind` `infer`) on `diagnostics.trace`; each process reports counters that must
not grow on `diagnostics.health` (1 Hz) and its code and config once on `meta.run.<role>`. Logs are JSONL per process
(`control.log_dir`), each line tagged with the trace id, step and stage it was written in.

## Stages of a control request

`stage` is the key everything groups by; keep the names stable.

| Stage | What it covers |
|---|---|
| `wire.parse` | validate the request history (steps strictly increasing, timestamps positive and non-decreasing) |
| `obs.put` | write `obs.frame` / `obs.state`, hand images to the JPEG thread |
| `lock.wait` | wait for the lock shared with goal and command handling |
| `policy.infer` | the policy call — the only heavy stage |
| `policy.write` | write `policy.output` / `policy.vision*`, and `policy.predicted_state` for the earlier request whose Stage 2 prediction rollout came back with this reply |
| `lane.sample` | pick this step's chunk from the active lane |
| `unattributed` | the trace's total minus its top-level spans (code without a span, thread switches) |

New spans: `with tracer.span("<area>.<what>", **meta):`, with no dynamic content in the name (the step is a field).

## Tools

```bash
apexio inspect --url ws://127.0.0.1:9100 timeline        # step line, per-stage latency, anomalies
apexio inspect --url ws://127.0.0.1:9100 watch           # the same, refreshing
apexio inspect --session /tmp/apexio_sessions/g2 why --step 1234 --log /tmp/apexio_control   # one step: waterfall, channels, logs
apexio inspect --session ... trace | lag | channels | tail <channel> | at <channel> <step>
```

The console shows the same timeline live, and replays a recording offline:
`apexio console --profile P --session /tmp/apexio_sessions/g2`.

`control.health_port` serves `GET /livez` (200 once the process is up) and `GET /readyz` (200 once the policy warmed
up, 503 before); orchestrators wait on `readyz` before sending the robot.

## Switches

For the complete table of all `APEXIO_*` environment variables (credentials, logging, diagnostics, and PerAction), see
[docs/reference/env_vars.md](env_vars.md).

| Variable | Effect |
|---|---|
| `APEXIO_LOG_DIR` | JSONL log directory (overrides `control.log_dir`; `apexio inspect why --log` defaults to it) |
| `APEXIO_LOG_LEVEL` / `APEXIO_LOG_JSON=0` / `APEXIO_LOG_STDOUT=0` / `APEXIO_LOG_COLOR=0\|1` | log level, no JSONL file, file only, force colour |
| `APEXIO_CALL_RECORD_DIR` | journal of every cognition_sys2 and gate model call: `<dir>/<role>_calls.jsonl` (request, raw output, usage, latency, error), images and audio once under `<dir>/media/`; `APEXIO_EXPERIMENT_ID` tags each line |
| `APEXIO_WIRE_TIMING=1` | the Robot Protocol v2 client logs per-request timing (chatty) |
| `APEXIO_PERACTION_TIMING=1` | every PerAction `action` reply carries `timing`: `stages_ms` (`unpack`, `preprocess` with per-camera `decode` / `resize`, `policy` / `engine` / `generate` / `prefix` / `denoise` / ..., `pack`), `payload_bytes`, `server_ms`. Each stage synchronizes the GPU, so the timed total runs slightly above the untimed one |
| `APEXIO_PERACTION_DECODE_THREADS` | codec threads per training video decoder (default 2; `0` = libav's choice) |
