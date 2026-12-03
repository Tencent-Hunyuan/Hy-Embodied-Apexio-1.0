# Environment Variables

All Apexio-owned environment variables share the single `APEXIO_` prefix. Credentials and tokens are never stored in
deployment profiles (`docs/reference/profile.md`); profile keys ending in `api_key_env` / `token_env` name the environment
variable read by that process.

## Credentials & Auth Tokens

| Variable | Default Consumer | Purpose |
|---|---|---|
| `APEXIO_STREAM_TOKEN` | `apexio.stream.transport.RemoteStream` | Bearer token presented to `apexio hub` when `hub.tokens` is configured |
| `APEXIO_COGNITION_SYS2_API_KEY` | `apexio cognition-sys2` (`cognition_sys2.api_key_env`) | API key for the OpenAI-compatible Cognition-Sys2 model endpoint |
| `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN` | `apexio cognition-sys2` (`cognition_sys2.gateway.token_env`), `@apexio/dsh`, `tools/run_mock_body.py` | Optional shared token required on Cognition-Sys2 gateway `hello` |
| `APEXIO_COGNITION_SYS2_GATEWAY_URL` | External agent examples (`docs/architecture/overview.md`) | WebSocket URL of the Cognition-Sys2 gateway (default `ws://127.0.0.1:9300`) |
| `APEXIO_TRIGGER_GATE_API_KEY` | `apexio trigger` (`trigger.gate.api_key_env`) | API key for the optional Event Trigger visual wake gate model |
| `APEXIO_SPEECH_API_KEY` | `apexio console` (`console.speech.api_key_env`) | API key for console ASR / TTS speech services |

## Logging, Diagnostics & Call Journaling

| Variable | Default | Purpose |
|---|---|---|
| `APEXIO_LOG_LEVEL` | `INFO` | Process log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `APEXIO_LOG_DIR` | Component default (`control.log_dir`) | Directory for JSONL process logs (`apexio inspect why --log` also defaults here) |
| `APEXIO_LOG_JSON` | `1` | Write JSONL log files (`0` / `false` disables) |
| `APEXIO_LOG_STDOUT` | `1` | Emit human-readable logs to stdout (`0` / `false` disables) |
| `APEXIO_LOG_COLOR` | auto (TTY, disabled by `NO_COLOR`) | Force ANSI colour (`1`) or disable (`0`) |
| `APEXIO_CALL_RECORD_DIR` | unset | Journal every Cognition-Sys2 and Trigger Gate model call to `<dir>/<role>_calls.jsonl` (media deduplicated under `<dir>/media/`) |
| `APEXIO_EXPERIMENT_ID` | unset | Optional experiment tag written into each line of the call journal |
| `APEXIO_WIRE_TIMING` | `0` | `1` enables per-request timing logs in the Robot Protocol v2 client |

## PerAction (`apexio-peraction`) Serving, Data & GPU Tests

| Variable | Default | Purpose |
|---|---|---|
| `APEXIO_PERACTION_TIMING` | `0` | `1` attaches per-stage CUDA-synchronised timing (`stages_ms`, `payload_bytes`, `server_ms`) to Policy Protocol `action` replies |
| `APEXIO_PERACTION_DECODE_THREADS` | `2` | Video codec threads per training DataLoader decoder (`0` lets libav decide) |
| `APEXIO_PERACTION_CHECKPOINT` | unset | Run directory used by opt-in GPU tests (`tests/apexio/test_closed_loop.py`, `tests/peraction/test_peraction_server.py`) |
| `APEXIO_PERACTION_HY_EMBODIED` | unset | Local HY-Embodied-0.5 directory for opt-in Cognition-Sys1 tests (`tests/peraction/test_cognition_sys1.py`) |
| `APEXIO_PERACTION_RYNNBRAIN` | unset | Local RynnBrain1.1 directory for opt-in Cognition-Sys1 tests (`tests/peraction/test_cognition_sys1.py`) |
