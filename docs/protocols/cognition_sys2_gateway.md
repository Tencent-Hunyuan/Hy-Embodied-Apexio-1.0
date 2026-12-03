# Cognition-Sys2 gateway (version 1)

`apexio cognition-sys2` keeps every deterministic part of the robot's supervision on the robot side: the task state,
the completion-candidate hold, the navigation arrival stop, the stuck check, the command / report bookkeeping and the
drop of decisions the state has overtaken. What it asks a model for is one `Decision` per wake. With
`cognition_sys2.mode`:

| `mode` | Who decides | Gateway |
|---|---|---|
| `oneshot` (default) | the OpenAI-compatible model of `cognition_sys2.model` | off |
| `external` | an external Cognition-Sys2: the client holding the gateway's lease (any agent that speaks this protocol) | on |
| `shadow` | `oneshot` drives the robot; the external Cognition-Sys2 gets the same wakes, its decisions are recorded, never executed | on |

Run it on the robot-side machine (next to the hub), so that camera frames stay there; only wakes, the frames a wake
carries and decisions cross the network. A client on another machine reaches the gateway through an SSH tunnel
(`ssh -N -L 9300:127.0.0.1:9300 ROBOT_SIDE_HOST`).

## Transport

One WebSocket, text frames, one JSON object each. The gateway listens on `cognition_sys2.gateway.host` /
`cognition_sys2.gateway.port` (default `127.0.0.1:9300`). With a token in the environment variable
`cognition_sys2.gateway.token_env` (default `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN`) a `hello` must carry it; without one any client
may take the lease. It pings every 5 s; a connection that does not
answer within 10 s is closed.

## Lease

One client at a time. The first message of a connection must be, within 5 s:

```json
{"op": "hello", "version": 1, "token": "...", "client_id": "my-agent"}
```

| Reply | Then |
|---|---|
| `{"op": "welcome", "version": 1, "lease_id", "mode": "external" \| "shadow", "prompt", "status"}` | the connection holds the lease; an open wake is sent again (`"redelivery": true`) |
| `{"op": "error", "code": "unauthorized" \| "busy" \| "bad_hello" \| "version", "message"}` | the gateway closes the connection |

`prompt` is the client's instructions: the cognition_sys2 protocol of `cognition_sys2/oneshot.py` (actions, events,
completion evidence), the profile's `notes`, and the tool rules below. `status` is the `status` result.

When the lease ends (close, missed pings), `cognition_sys2.gateway.on_lease_loss` applies: `continue` (default) changes
nothing, the running sub-task goes on and the supervision rules keep working; `hold` sends a `hold` when a task is
active and the policy drives the robot. No sub-task starts while no client holds the lease: wakes wait for one, up to
`decision_timeout_s`.

## Wakes

```json
{"op": "wake", "wake_id": "...", "t_ns": 0, "redelivery": false, "context": {...}, "pictures": [...]}
{"op": "wake_cancelled", "wake_id": "...", "reason": "state_changed" | "superseded" | "timeout" | "shutdown"}
```

* `context` is the JSON the oneshot model gets: `event` (`kind`, `text`, `facts`), `task`, `last_task`, `subtask`,
  `control`, `skills`, `skill_descriptions`, `recent`, and when they apply `episode_log`, `current_skill`, `arrival`,
  `already_at`. The event kinds and reasons are the cognition_sys2 protocol's.
* `pictures` are content parts, in order: `{"type": "text", "text"}`, `{"type": "image_url", "image_url": {"url":
  "data:image/jpeg;base64,..."}}` and, from an omni console only, `{"type": "input_audio", "input_audio": {"data",
  "format"}}`. The latest frame of every camera, the trigger's keyframes in place of the head frame, and the
  reference "done" images.
* At most one wake is open. It stays open until it is decided, or cancelled: the state it was built on changed (an
  operator command, a goal change, a pause), a newer wake replaced it (`shadow` only), `decision_timeout_s` passed,
  or the cognition_sys2 stops. After a timeout the cognition_sys2 looks again 10 s later.
* A wake is sent again, with the same `wake_id`, to the next connection that takes the lease. A client deduplicates by
  `wake_id`; `decide` is idempotent per `wake_id`.

## Requests

`{"op": ..., "id": n, ...}`, answered by `{"op": "reply", "id": n, "ok": true, "result"}` or
`{"op": "reply", "id": n, "ok": false, "error": {"code", "message"}}`. Only the lease holder sends them: the gateway
keeps one connection, and a second client is refused at `hello` (`busy`).

### `decide`

```json
{"op": "decide", "id": 1, "wake_id": "...",
 "decision": {"action": "set_goal", "skill": "wipe_stains", "task": "", "message": "starting to wipe the counter", "review_after_s": 0}}
```

`decision` has the fields and limits of the oneshot JSON decision (`action` one of `continue reply set_goal resume
idle hold complete`; `review_after_s` 0..300).

| Result | Meaning | Wake |
|---|---|---|
| `ok: true`, `status: "applied"` | carried out; `decision` is what was applied, after the supervision rules (an arrived navigation's `resume` becomes `continue`, say) | closed |
| `ok: true`, `status: "dropped"` | the state changed before it could apply; nothing was sent | closed |
| `ok: true`, `status: "failed"` | it was refused while applying (`detail`); nothing was sent; the cognition_sys2 looks again 10 s later | closed |
| `ok: true`, `status: "shadow"` | `shadow` mode: recorded, not executed | closed |
| `ok: true`, `"duplicate": true` | this wake was decided before: the first result again | — |
| `ok: false`, `invalid_decision` / `rejected` | malformed, or refused before applying (an unknown skill, an action that needs a live task); decide again | open |
| `ok: false`, `no_such_wake` | not the open wake and not a recently decided one | — |
| `ok: false`, `unknown` | accepted, but the outcome did not arrive within 10 s; ask again with the same `wake_id` | — |

`continue` is a decision: answer every wake.

### `status`

Result: `{"mode", "session_id", "open_wake_id", "task", "last_task", "subtask", "control", "skills",
"skill_descriptions", "arrival", "already_at"}` (the `context` fields, without an event).

### `observe`

`{"op": "observe", "id": 2, "cams": ["head"]}` (`cams` optional: every camera). Result: `{"t_ns", "parts"}`, the
latest frame of each camera as content parts, labelled with its age.

### `instruct`

`{"op": "instruct", "id": 3, "text": "put the cup to the right of the sink"}` writes the text as an operator `user_input` event, the
same event the console's text box writes in `task_mode: event`; it arrives back as a wake. Result: `{"event_id"}`.
Empty text is `invalid_text` (clearing a goal stays with the console).

## Tool rules sent to the client

The `prompt` ends with these rules (`cognition_sys2/gateway.py`, `TOOL_RULES`): every wake is answered with exactly
one `apexio_decide` carrying the decision fields; `apexio_status` / `apexio_observe` look again before deciding;
a `rejected` decide may be corrected and sent again; no decision without a wake.

## Ledger

With `cognition_sys2.gateway.ledger_dir`, the gateway appends one JSON line per lease change, wake, cancellation, rejected
or closed decision and `instruct` to `ledger.jsonl`, and keeps each wake's frames as `wakes/<wake_id>/<n>.jpg`. In
`shadow` mode a `oneshot` line with the same `wake_id` carries the decision that drove the robot, so the two
Cognition-Sys2s can be compared offline. The `oneshot` line holds the decision as applied, after the supervision rules (a
`resume` on a completion candidate gets a review time, say); the shadow client's `decision` line holds what it sent:
compare their actions and skills, not every field.

## Trying it without a robot

`python tools/run_mock_body.py --auto` runs the cognition_sys2 with `mode=external` on an
in-memory stream with control's command path over a policy stub: it sends one instruction, raises a completion
candidate 3 s into every sub-task and prints every say, command, report and goal change. Its head camera is a flat
grey frame; `--image FILE` shows a picture of a scene instead, which a multimodal client needs before it acts.

## Clients

[integrations/dsh](../../integrations/dsh/README.md) makes a DeepSeek Harness session the external Cognition-Sys2: its
Agent gets each wake as a message with the frames and answers with the tools above.
