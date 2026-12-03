# Deployment profile

One YAML file per deployment, one section per component: `control`, `hub`, `trigger`, `cognition_sys2`, `console`.
Every component reads only its own section into its config dataclass, where the defaults live; an unknown section or
key is an error, so a renamed key fails loudly instead of falling back to a default. Example:
[`examples/robots/agibot_g2/profile.yaml`](../../examples/robots/agibot_g2/profile.yaml).

```bash
apexio <component> --profile P [section.key=value ...]     # values parsed as YAML: trigger.gate.enabled=false
```

Relative paths (`done_image`, `notes`) resolve against the profile's directory. Credentials never go into the
profile: a key ending in `_api_key_env` / `_token_env` names the environment variable that holds the secret.

## `control`

| Key | Default | Meaning |
|---|---|---|
| `policy.url` | required | `host:port` of the policy server, already listening |
| `policy.actions_per_chunk` | `15` | actions per reply (the server's chunk) |
| `policy.control_fps` | `15.0` | the robot's control rate (base pose integration); must equal the checkpoint's when the server reports it |
| `policy.future_steps` | `15` | the predicted frame is this many steps ahead (the checkpoint's `frame_offsets[1]`; control refuses to start on a mismatch when the server reports it) |
| `policy.vision_predictor` | `prediction` | `prediction` \| `intent_decoder`: which vision prediction goes to `policy.vision` for the trigger |
| `policy.prediction` | `true` | ask for the Stage 2 consequence prediction rollout (predicted state / vision) when the server offers it |
| `policy.request_timeout_s` | `3.0` | deadline of one predict (reconnect, reset, obs; not the warmup). On a timeout, a lost connection or an error / malformed reply control closes the connection and answers the robot with hold (`policy_failures` in `diagnostics.health`, no `policy.output`); a later request reconnects (at most once a second; requests in between get hold at once), checks the handshake and starts a new episode. Without a hold lane the error goes to the robot. Keep it above a normal predict, including the Cognition-Sys1 encode of the first request after a reset, and below the robot client's own deadline (`examples/clients/ros` `request_timeout_s`: 5 s) |
| `policy.checkpoint` | `""` | written into the run record only |
| `layout` | required | the robot's vectors and cameras, below |
| `skills` | `{}` | skill id -> skill, below |
| `host` / `port` | `127.0.0.1` / `9000` | Robot Protocol v2 for the robot client; the interface address when the robot client runs on another machine (no auth) |
| `health_port` | none | on `host`, HTTP `GET /livez` (200 once up), `/readyz` (200 once the policy warmed up, 503 before) and `/info` (JSON: the wire contract, `control.layout`, the policy server and the handshake control accepted; the server's own `/info` is at `policy.info`) |
| `image_format` | `raw` | `raw` \| `jpeg`: how the robot client sends images (`ServerMetadata.wire_image_format`) |
| `stream_port` | `9101` | control's own stream, loopback only; `apexio hub` mirrors it |
| `realtime_window_s` | `15.0` | retention of the dense channels in control's stream |
| `task_mode` | `passthrough` | `passthrough`: a client `set_goal` goes to the policy; `event`: it becomes a `system.event` (`user_input`) for Cognition-Sys2. Forced to `event` when any skill has a `start_pose` |
| `hold_without_goal` | `false` | without a goal the policy still runs but the robot holds (for a policy that does not keep still without an instruction) |
| `authority` | `""` | issuer rules file; empty = the packaged `apexio/control/authority.yaml` ([commands](../protocols/stream.md#commands)) |
| `log_dir` | `""` | JSONL log directory (`APEXIO_LOG_DIR` overrides) |
| `gil_watchdog` | `true` | report wake-up lag of the control process on `diagnostics.telemetry` |
| `idle_timeout_s` | `-1` | `> 0`: stop the control process after this long without a robot request (`-1`: never) |
| `max_message_bytes` | 512 MiB | largest Robot Protocol v2 message |

### `control.layout`

| Key | Meaning |
|---|---|
| `embodiment` | name reported to the robot client |
| `cameras.<cam>` | `aliases` (keys the robot client may send it under), `policy_name` (the policy server's key, `<cam>_camera` for PerAction), `warmup_shape` `[H, W, 3]` |
| `state_fields` | `[name, dim, kind]` in wire state order |
| `model_action_fields` | `[name, dim, kind]` in the policy chunk's order |
| `base` | optional `{pose, velocity}`: a state field the chunk does not contain (`kind: base_pose_se2`), integrated from a 3-D model velocity field (`kind: base_velocity_se2`) and appended to the wire action. Omit for a fixed base |
| `gripper` | `state_indices`, `action_indices`, and the robot units of model `open` (0) and `closed` (1) |
| `parts` | body part -> wire action fields; `skills.<id>.active_part` names one |
| `unactuated` | state fields the robot client does not drive: skill poses ignore them |
| `limits` | velocity model action field -> max `\|value\|` (one number, or one per dim): a policy chunk is clipped to it before it goes to the robot and before the base pose is integrated (`actions_clipped` in `diagnostics.health`). Only fields with a `base_velocity_se2` / `joint_velocity` kind; positions are not bounded here |

Canonical `kind` vocabulary (shared identically with `apexio_peraction/data/embodiment.py`):
`eef_pose` (xyz, or xyz + rot6d: rotation is restored and checked with `rotation_tolerance`), `base_pose_se2` (planar
x, y, yaw restored by commanding the `base_velocity_se2` field), `base_velocity_se2` / `joint_velocity` (zero while
holding), `padding` / `eef_wrench` (never restored), `gripper_aperture`, `joint_position`, `other` (plain vectors
restored through their own actions, checked against `tolerance`).

The field names, dims, gripper dims and camera keys must equal what the policy server reports in its handshake;
control refuses to start otherwise ([policy protocol](../protocols/policy.md#handshake)).

A real robot's layout is best written on end-effector poses: `eef_pose` fields for the arms, as the
[g2 example](../../examples/robots/agibot_g2/profile.yaml) does — the recommended action space on hardware
(`configs/embodiment/agibot_g2_eef.yaml`). A simulator benchmark keeps its own space instead (RoboTwin is joint space), and its
layout must match that checkpoint.

### `control.skills.<id>`

| Key | Meaning |
|---|---|
| `instruction` | the instruction sent to the policy (`meta.skills.instructions`) |
| `description` | when to use it, for Cognition-Sys2 only (`meta.skills.descriptions`) |
| `done_image` | a frame of the finished skill, shown to Cognition-Sys2 (`meta.skills.done_images`) |
| `start_pose` / `end_pose` | restored before the skill starts / when Cognition-Sys2 sends `finish`: `min_duration_s` (2), `timeout_s` (30, at most 300) and `fields.<state field>`: `target`, `tolerance`, `max_velocity`, `max_acceleration`, plus `rotation_tolerance`, `max_angular_velocity`, `max_angular_acceleration` for rotations |
| `active_part` | one `layout.parts` entry: only its action fields move while the skill runs, the rest hold the pose the goal started at (for a policy that moves parts the skill does not use) |
| `arrival` | navigation: `{tolerance, rotation_tolerance, target?}` (target defaults to the `end_pose` base target); inside it Cognition-Sys2 finishes the skill (`meta.skills.arrivals`; needs `layout.base`) |

## `hub`

| Key | Default | Meaning |
|---|---|---|
| `host` / `port` | `127.0.0.1` / `9100` | where trigger, cognition_sys2, console and plugins connect; `0.0.0.0` to reach it from other machines (`tokens` optional) |
| `tokens` | none | `{token: [issuer, ...]}`: with it the hub serves only connections that present one of the tokens (reads and writes alike); the list is the command issuers that token may write (`[]`: none) |
| `realtime_window_s` | `15.0` | retention of the dense channels in the mirror |
| `recording.dir` | `""` | record every channel here (`apexio inspect --session`, `apexio console --session`) |
| `recording.exclude` | `[]` | channel patterns not recorded, e.g. `["obs.image.*_wrist"]` |
| `recording.features` | `false` | also record `policy.vision*` (large) |
| `recording.image_long_side` | `384` | recorded images shrink to this long side (`0`: as streamed); the live stream is untouched |

## `trigger`

| Key | Default | Meaning |
|---|---|---|
| `gate.enabled` | `false` | optional Router visual gate: when enabled, asks a fast VLM whether a vision surprise or routine watch warrants waking Cognition-Sys2 (off by default: PerAction's internal prediction-error and progress signals drive escalation directly) |
| `gate.model` / `gate.base_url` / `gate.api_key_env` | `""` / `""` / `APEXIO_TRIGGER_GATE_API_KEY` | the gate model (OpenAI-compatible); `gate.base_url` and `gate.model` are required while `gate.enabled` is true |
| `gate.timeout_s` | `5.0` | a gate call that takes longer counts as `unsure` (the event goes through) |
| `watch_region` | `""` | without a goal: the region the gate watches, in words (empty: the whole view) |
| `state_threshold` | `8.0` | measured vs predicted state deviation that is a surprise |
| `vision_threshold` | `0.8` | measured vs predicted vision deviation that is a surprise during a sub-task or while the robot moves |
| `observe_vision_margin` | `0.05` | without a goal, robot still: least margin over the recent quiet level |
| `progress_threshold` | `0.85` | progress that proposes completion (`.inf` disables) |
| `progress_warmup_steps` | `60` | progress ignored this many steps after a goal starts |
| `cooldown_s` | `2.0` | at most one wake per cooldown |
| `watch_every_s` | `3.0` | during a sub-task, ask the gate on a clock (`.inf` disables) |
| `keyframe_cams` | `[head]` | cameras whose keyframes an event carries; the first is the one the gate watches |

The console can retune `state_threshold`, `vision_threshold` and `observe_vision_margin` live (`meta.trigger_config`).

### Vision threshold while the robot is still (`trigger/engine.py`)

Current mechanism, constants in `engine.py`, not in the profile:

- A sub-task always uses `vision_threshold`, even when the robot is still: its quiet level is tight (0.11-0.15) and the
  still threshold woke on noise every ~4 s (a replay of 22 G2 recordings: 108 extra wakes).
- Without a goal, moving or still comes from `obs.state`: the position fields of `control.layout.state_fields` (every
  kind except `eef_wrench`, `padding`, `gripper_aperture`, and velocities: wrenches are noise at rest) changing by more
  than 0.02 over 14 steps (~1 s); still = no such change for 2 s.
  Moving: `vision_threshold`.
- Still: threshold = p20 + max(`observe_vision_margin`, 3 × (p50 − p20)) over the quiet samples of the last 120 s;
  none (no wake) until 100 samples (~8 s, one `vision_error` per step at ~12-13 Hz).
- Quiet samples: still, under the threshold, no crossing in the last 2 s. Cleared on motion and on a session / goal
  change, so each stop costs ~10 s without vision wakes.

Known weak points, not settled:

- Before 100 samples exist everything is taken, so a person in view at the start enters the baseline (on a G2 recording it
  lifted p80 to a 0.54 threshold over a 0.28 floor; p50 instead of p80 only softens it).
- The ~10 s blind time after every stop, and a person staying long enough becomes the baseline.
- Constants were chosen by replaying recordings without labels of when people were in view; a labelled set is needed
  to compare alternatives (e.g. a local level over the last few seconds instead of a 120 s window).

## `cognition_sys2`

| Key | Default | Meaning |
|---|---|---|
| `model` / `base_url` / `api_key_env` | `""` / `""` / `APEXIO_COGNITION_SYS2_API_KEY` | the reasoning model (an API or a self-hosted vLLM, OpenAI-compatible) |
| `reasoning_effort` | `""` | passed through when set |
| `timeout_s` | `30.0` | per call |
| `period_s` | `0` | `> 0`: also look every N s (the fixed-rate baseline against prediction-triggered wakes) |
| `notes` | `""` | a file appended to the system prompt (site experience) |
| `mode` | `oneshot` | who decides each wake: `oneshot` = `model` above; `external` = the client on the [Cognition-Sys2 gateway](../protocols/cognition_sys2_gateway.md) (any agent that speaks its protocol); `shadow` = `oneshot` drives, the external Cognition-Sys2 decides the same wakes for the record only |
| `gateway.host` / `gateway.port` | `127.0.0.1` / `9300` | the Cognition-Sys2 gateway (`external` / `shadow`); a client on another machine comes through an SSH tunnel |
| `gateway.token_env` | `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN` | env var with the gateway token (optional) |
| `gateway.decision_timeout_s` | `60` | how long an open wake waits for the gateway's client (also while none is connected); then Cognition-Sys2 looks again 10 s later |
| `gateway.on_lease_loss` | `continue` | when the client's lease ends: `continue` = the running sub-task goes on, `hold` = hold it. The supervision (completion hold, arrival stop, stuck check) keeps working either way |
| `gateway.ledger_dir` | `""` | the gateway's audit trail: `ledger.jsonl` (leases, wakes, decisions; in `shadow` also the oneshot decision) and each wake's frames |

## `console`

| Key | Default | Meaning |
|---|---|---|
| `host` / `port` | `127.0.0.1` / `8800` | the operator UI; it can send e-stops and has no login: keep it on loopback or a trusted network |
| `stream_url` | the profile's hub | `ws://host:port` of the hub (`--stream` overrides) |
| `session_dir` / `session_index` | `""` / `-1` | review a recording offline instead (`--session`); which client session in it |
| `task_mode` | `passthrough` | operator text: `passthrough` = a `set_goal` command on `control.command`, `event` = a `user_input` event on `system.event` for Cognition-Sys2 |
| `poll_s` | `0.1` | UI refresh |
| `speech.tts_enabled` | `false` | speak Cognition-Sys2's `say` events on the host |
| `speech.voice_input` | `asr` | `asr`: transcribe, then send text; `audio`: send the recording to Cognition-Sys2 (an omni model, `event` mode) |
| `speech.api_key_env` / `speech.base_url` | `APEXIO_SPEECH_API_KEY` / `""` | the speech key (ASR and TTS) / OpenAI-compatible ASR endpoint |
| `speech.asr_model` / `speech.tts_url` / `speech.tts_model` / `speech.tts_voice` | `""` / `""` / `""` / `""` | ASR model, streaming TTS endpoint URL, TTS model, and voice name |

## The same setting in the other config files

A robot is described in three files besides the profile: the PerAction embodiment
(`apexio_peraction/configs/embodiment/<name>.yaml`), the run's model / serve settings, and a robot client config
(`examples/clients/ros/configs/*.yaml`). Where they say the same thing under another key:

| Setting | Profile (`control.*`) | Embodiment / model / serve | ROS client |
|---|---|---|---|
| state and action fields | `layout.state_fields` / `layout.model_action_fields` | `state` / `action` | `state` / `action` |
| action fields nothing drives | `layout.unactuated` | — | `unactuated` |
| actions per reply | `policy.actions_per_chunk` | — (the model plans `layout.action_horizon` actions a chunk; serve's `inference.inference_horizon` of them are used before it plans again) | `chunk` (`backend: policy`) |
| control rate | `policy.control_fps` | `data.target_fps` (the rate the model was trained at) | `rate_hz` |
| policy server address | `policy.url` (`host:port`) | `server.host` / `server.port` | `server` (`host:port`) |
