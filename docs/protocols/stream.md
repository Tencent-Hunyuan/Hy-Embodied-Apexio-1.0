# Stream protocol (schema 4.0)

The stream is the only way `control`, `trigger`, `cognition_sys2`, `console` and plugins talk to each other. The hub is
its own process, `apexio hub` (`hub.host` / `hub.port`, default `127.0.0.1:9100`): it mirrors the stream that
`apexio control` owns (`control.stream_port`, loopback only, default 9101) and forwards writes to it, so fan-out,
authentication and recording cost the control process nothing per subscriber. A write reaches subscribers when
control's copy comes back through the mirror.

## Connection

One WebSocket, binary frames, each a msgpack map (`apexio.stream.serialization`).

| Client sends | Meaning |
|---|---|
| `{"op": "sub", "id": n, "patterns": ["policy.*", ...], "since": "now" \| "start", "token": "..."}` | subscribe; the reply carries `{"channels": [...], "schema": [4, 0]}` |
| `{"op": "put", "id": n, "ch": name, "step": int, "value": v}` | write one item (`id` optional: without it there is no reply) |
| `{"op": "stats", "id": n}` | channel statistics |

| Hub sends | Meaning |
|---|---|
| `{"op": "reply", "id": n, "ok": bool, "result": ..., "error": "..."}` | RPC result |
| `{"op": "item", "ch": name, "step": int, "timestamp_ns": int, "value": v, "seed": bool}` | an item of a subscribed channel; `seed` = the latest value of a state channel sent on subscribe |
| `{"op": "gap", "ch": name}` | this connection fell behind and items were skipped (the stream never applies back pressure) |

* A client must agree on the schema **major**; `RemoteStream` refuses a hub of another major.
* `since: "now"` still seeds the latest `control.goal`, `control.lane`, `cognition_sys2.task` and `meta.*`.
* Writes are limited to `system.event`, `control.command`, `cognition_sys2.task`, `diagnostics.trace`, `trigger.signal`,
  `trigger.surprise`, `diagnostics.health`, `meta.trigger_config`, `meta.run.*` and `ext.*`. The hub stamps `timestamp_ns`
  with its own clock; `step: -1` is replaced by the current head step (devices that do not know the robot's control step).
* With `hub.tokens` (`{token: [issuer, ...]}`) a connection is served only after a `sub` that presents one of the
  tokens: before it every request is answered `unauthorized` and nothing is read or written, and a `sub` with a
  wrong token closes the connection. A `control.command` must also come from a connection whose token lists its `issuer`; a
  token with an empty list reads, and writes the other writable channels. Tokens are optional, on loopback and off
  it (a hub off loopback without them logs a warning). `RemoteStream` sends `APEXIO_STREAM_TOKEN`, and does not retry a refused token.

## Values

Dataclasses travel as maps with `"__dc__": "<TypeName>"` plus their fields; numpy arrays as
`{"__nd__": true, "d": dtype, "s": shape, "b": bytes}` (`apexio/wire/array_codec.py`, the policy protocol's encoding too).
Plain maps, lists, strings and numbers travel as they are, which is what plugins writing `ext.*` use.

## Channels

| Channel | Value | Writer |
|---|---|---|
| `obs.state` | `ObsState` (state vector of the request head, `source` = lane that plays from this step) | control |
| `obs.frame` | `ObsFrame` (every frame the robot client reported) | control |
| `obs.image.<camera>` | `ObsImage` (`camera`, JPEG) | control |
| `policy.output` | `PolicyOutput` (chunk, progress, realized state) | control |
| `policy.predicted_state` | `PolicyOutput` with `predicted_state` (`StateSequence`, the deferred Stage 2 prediction rollout) | control |
| `policy.vision` | `VisionFeature` (`realized` now, `pred` for `target_step`) — what the trigger compares | control |
| `policy.vision_prediction` / `policy.vision_intent` | `VisionFeature`, the vision prediction the trigger does not read | control |
| `control.goal` / `control.lane` / `control.action` | `GoalRecord` / `LaneRecord` (`issuer`: who changed it, as `Command.issuer`; `client` for a robot client RPC) / `ActionRecord` (`num_actions` sent) | control |
| `trigger.signal` | `{progress, state_error, vision_error}` every new value | trigger |
| `trigger.surprise` | a surprise candidate before cooldown and gate | trigger |
| `system.event` | `Event` (`kind`: `review`, `user_input`, `say`, `presence`; `payload.source` names a plugin) | trigger, control, cognition_sys2, console, plugins |
| `control.command` | `Command` (`issuer`: `operator`, `cognition_sys2`, plugin issuers) | cognition_sys2, console, plugins |
| `control.report` | `Report` (outcome of a command) | control |
| `cognition_sys2.task` | `TaskRecord` | cognition_sys2 |
| `meta.session`, `meta.skills.{instructions,descriptions,done_images,arrivals}` | dicts describing the session and the skills | control |
| `meta.policy_capabilities` | the policy handshake and the trigger `signals` it supports | control |
| `meta.trigger_config` | the trigger thresholds and enabled `signals` (the console can override thresholds) | trigger, console |
| `meta.run.<role>` | code and config a process started with | every process |
| `diagnostics.trace` / `diagnostics.health` / `diagnostics.telemetry` | `TraceRecord` / `HealthRecord` / `Telemetry` | every process |
| `ext.<plugin>.*` | anything the plugin defines | plugins |

## Commands

A `control.command` item is `Command(id, issuer, kind, args, based_on_step=None, ttl_s=None)`; control answers every one
with a `control.report` item: `Report(cmd_id, status, detail, timeout_s)`, `status` `ok` | `rejected` | `preparing`
(not final: a skill's start or end pose is being restored, `timeout_s` left).

| `kind` | `args` | Effect |
|---|---|---|
| `set_goal` | `instruction`, `skill_id` (required when skills are configured), `epoch` (optional: rejected unless it is the current goal epoch) | restore the skill's `start_pose` (`preparing`), then latch the goal |
| `clear_goal` | `epoch` (optional) | clear the goal |
| `finish` | `skill_id` | restore the skill's `end_pose` (`preparing`), then hold |
| `hold` / `release` | — | play the hold lane / back to the policy |
| `estop` / `estop_release` | — | hold and reject every command but `estop_release`; releasing never resumes motion |

* The issuer must be listed in the authority file (`control.authority`, default `apexio/control/authority.yaml`) with
  that kind: `operator` (priority 30: goals, hold / release, e-stop) and `cognition_sys2` (20: goals, hold / release,
  finish). A plugin that sends commands needs its own issuer there, with a lower priority, and a hub token for it.
* A lower-priority issuer cannot move the robot out of a lane a higher one selected (Cognition-Sys2 cannot release
  an operator's hold).
* `ttl_s`: rejected when older than that on arrival. `based_on_step`: a goal command decided on a step before the last
  goal change is rejected as superseded (the operator, `bypass_supersede`, is exempt).
* A command id is answered once; resending the same command gets the same report, reusing an id with other content is
  rejected.

## Recordings

`hub.recording.dir` writes one `<channel>.mpk` per channel and `session.json` with `format` = schema major (`4`). A
reader reads only its own major and refuses any other. Adding a channel, a type or a field with a default bumps minor
(older readers ignore what they do not know); renaming or removing one bumps major.
