# Extend Apexio

[中文](extend_zh.md)

The agent guide for connecting Apexio to other things: another tool or benchmark (G), another policy (H), other
reasoning models (I), plugins and wake rules (J). Read [AGENT_README](README.md) first: its operating rules
and stops hold here, and its [Pick the guide](README.md#pick-the-guide) table says what to ask first per
route.

Each route here runs in three phases, each ending in a
[phase report](README.md#phases-and-their-reports) that the user confirms: **plan** (what that table says
to ask first, and the route's inputs; ends at **STOP (plan)**), **build** (the route's steps, with the stops they
meet), and **check** (every item of the route's Must check, with its value).

## G. Wrap PerAction for another tool

**Layers**: the robot client is the tool's environment loop, which calls a policy object; the adapter is that object,
speaking the policy protocol. Template: `examples/benchmarks/robotwin/xpolicylab/ApexioPerAction/model.py` (about 150
lines). It touches only the public surface, so nothing in apexio changes. The adapter:

1. starts `python -m apexio_peraction.cli serve core --checkpoint-dir ... --host 127.0.0.1 --port <free>` as a child process
   that dies with the parent (`PR_SET_PDEATHSIG`), and retries the connection until the port binds;
2. checks the handshake against the tool's robot (dims and camera keys) and fails loudly on a mismatch;
3. sends `reset` per episode, and per step one `obs` with the tool's images fitted to `image_size`, the bare
   instruction, and the state concatenated in the embodiment's order;
4. splits each returned action back into the tool's action format.

The checkpoint must be trained on the tool's robot and action space
([route D](post_train.md#d-post-train-on-a-new-robot)): the RoboTwin checkpoint fits only aloha-agilex 14-D absolute
joints. Parallel environments need one server each. A non-Python tool speaks the protocol directly: msgpack frames,
arrays as `{"__nd__": true, "d", "s", "b"}` (`apexio/wire/array_codec.py`).

**Done when** the tool's own wiring or debug mode passes, then one short episode runs end to end.

### Review

Often wrong:

* The tool's observation keys mapped to the wrong camera, or BGR frames.
* State concatenated or actions split in a different order than the embodiment's fields.
* The tool's gripper convention or action type (absolute vs delta, joint vs end-effector) differs from the training
  data's.
* The tool never calls the adapter's `reset` at episode boundaries.
* A handshake mismatch that is only logged, not raised.
* A server orphaned on the GPU when the tool is killed.
* Several environments sharing one server.

Must check:

- [ ] The adapter raises on a handshake that does not fit the tool's robot (try a wrong checkpoint once).
- [ ] Save one frame as sent: right camera, RGB.
- [ ] The first action of an episode is close to the current state
  ([route E](deploy.md#e-drive-a-robot-with-peraction-only)).
- [ ] `kill -9` the tool's process during an episode: `nvidia-smi` shows no `apexio-peraction serve core` left.
- [ ] `reset` is sent once per episode (count it in the log).
- [ ] The replan count and denoise steps match the protocol of the numbers being compared against.
- [ ] A tool that runs in real time (a real robot, an asynchronous simulator) gets the timing checks of
  [When it runs but works badly](troubleshoot.md#when-it-runs-but-works-badly), sections 3 and 4; a simulator that
  pauses for the policy does not need them.

## H. Put another policy behind Apexio

Source of truth: [docs/guides/extending.md](../guides/extending.md#another-world-model) and
[docs/protocols/policy.md](../protocols/policy.md). Write a WebSocket server that answers `ping` with
`{"type": "pong", **handshake_payload(capabilities=[], action_dim=..., state_dim=..., gripper_dims=...)}`,
`reset` with `{"type": "reset_ack"}`, and `obs` with `{"type": "action", "actions": count x action_dim}`.
`fake_policy_server` in `tests/apexio/conftest.py` is a working 40-line example. Point
`control.policy.url` at it.

With `capabilities: []` the trigger has no predictions to compare, so the cognition_sys2 wakes only on its clock:
set `cognition_sys2.period_s`. Each capability the server adds (`progress`, `predicted_state`, `vision_realized` with
`vision_intent` or `vision_prediction`) enables the matching trigger signal (table in the policy protocol doc).

**Done when** control starts, logs `meta.policy_capabilities`, and the robot client receives chunks.

### Review

Often wrong:

* A reply with other than exactly `control.policy.actions_per_chunk` (15) actions of `model_action_dim` finite
  values: control raises.
* Grippers outside model units. Control sends state and expects actions with grippers 0 open .. 1 closed and
  converts robot units itself.
* State read in an order other than `control.layout.state_fields`.
* Images assumed to be one size: without `image_size` in the handshake they arrive as the robot sends them.
* A capability declared that the replies do not carry.
* `reset` ignored. Control sends it when the goal changes.
* A second connection accepted while the first is open, where the protocol answers `busy`.

Must check:

- [ ] A `tests/apexio/test_control_cli.py`-style run: the server, control and a zero client; the client gets chunks
  and `apexio inspect --url ... tail policy.output` shows them.
- [ ] The handshake's `layout` (and the optional `state_fields` / `action_fields` / `cameras`) passes control's check.
- [ ] Every declared capability appears in the replies' `aux`.
- [ ] Inference latency fits in the control period at the robot's rate.

## I. Change the reasoning models

Profile overrides only ([docs/reference/profile.md](../reference/profile.md#cognition_sys2)):
`cognition_sys2.model=... cognition_sys2.base_url=http://HOST:PORT/v1 cognition_sys2.api_key_env=MY_KEY_VAR`
(any OpenAI-compatible API, or a self-hosted vLLM; `cognition_sys2.reasoning_effort=""` for models without it). The
gate model is `trigger.gate.enabled=true trigger.gate.base_url=... trigger.gate.model=...`. The G2 profile's comments list
alternatives. `APEXIO_CALL_RECORD_DIR=DIR` journals every call (request, output, latency) for comparing models.

To let an external agent decide instead ([docs/protocols/cognition_sys2_gateway.md](../protocols/cognition_sys2_gateway.md)): run `apexio cognition-sys2`
on the robot-side machine with `cognition_sys2.mode=shadow` first (the oneshot model drives, the agent's decisions are
only recorded, `cognition_sys2.gateway.ledger_dir` keeps both), then `mode=external`. The switch to `external` is a
**STOP (first motion)**: from then on the agent decides which skill runs on the robot. Show the shadow session's
comparison (a decision for every wake, where it differs from the oneshot model's and why) and ask; on a real robot the
first task under `external` is watched from the e-stop. A gateway token, if you want one, goes in
`APEXIO_COGNITION_SYS2_GATEWAY_TOKEN`. Without a robot, `tools/run_mock_body.py --auto` is a body to try the agent on; give a
multimodal model a picture of a scene (`--image examples/robots/agibot_g2/skills/navigate_to_sink.jpg`), or it sees a grey
frame and holds every wake. The demo body runs `external` only, with no hub or console: the checks below of shadow,
the console and losing the lease need route F's loop, with the robot, a
[recorded body](deploy.md#without-the-robot-a-recorded-body), or a stub policy (`fake_policy_server` of
`tests/apexio/conftest.py`) and a client that sends a scene picture.

A DeepSeek Harness session as the external Cognition-Sys2: [integrations/dsh](../../integrations/dsh/README.md), a DSH plugin that
binds one session to the gateway (its install, the session, the model route, the token and the tunnel are in its
README). Another harness follows the minimal client of [docs/architecture/overview.md](../architecture/overview.md#connecting-one): the
welcome's `prompt` as its instructions, each wake a new turn, `apexio_decide` / `apexio_observe` / `apexio_status` as
its tools.

### Review

Often wrong:

* The key written into the profile, or the env var named by `api_key_env` not set in the process that runs the
  component.
* A text-only model: trigger events carry keyframes, so the cognition_sys2 and the gate must be multimodal.
* `reasoning_effort` set for a model that rejects it.
* A model slower than `timeout_s` (30 s; the gate's `gate.timeout_s` 5 s): a gate that times out counts as `unsure`
  and lets every event through.
* `mode=external` with the cognition_sys2 on another machine than the hub: wakes then fetch every camera frame over
  the network. Run it next to the hub and tunnel the gateway port instead.
* The gateway bound off loopback: anyone who reaches it drives the robot's sub-tasks (`APEXIO_COGNITION_SYS2_GATEWAY_TOKEN`, if set,
  is checked). Keep `gateway.host` on loopback and use `ssh -L`.
* The agent's model takes no images, or the harness's route to it does not pass them: the wakes' frames turn into
  text placeholders and the agent decides blind.
* `gateway.port` taken by another process (a Cognition-Sys2 gateway or a bridge someone else runs): pick a free port, do not
  stop theirs.
* `decision_timeout_s` below the agent's slowest turn (a harness turn with a tool call: 5 to 11 s measured): every
  wake times out.

Must check:

- [ ] With `APEXIO_CALL_RECORD_DIR` set, one wake produces a journal line with a parsed decision and no error.
- [ ] An instruction from the console (`task_mode: event`; from its page, or `{"op": "input", "text": ...}` on its
  `/ws`) yields a `cognition_sys2.task` and a `command` that control answers with a `report`.
- [ ] Latency per call in the journal is well below `timeout_s`.
- [ ] External Cognition-Sys2: in `shadow` mode over a session, `ledger.jsonl` holds a `decision` line for nearly every
  `wake`; compare its actions with the `oneshot` lines before switching to `external`.
- [ ] External Cognition-Sys2: stopping the agent during a task leaves the robot running its sub-task (`on_lease_loss:
  continue`) or held (`hold`), and the console shows `Decision failed: DecisionTimeoutError` after `decision_timeout_s`.
- [ ] External Cognition-Sys2: a wake's frames reach the agent as images (its session or log shows them), and a decision the
  gateway refuses comes back `rejected` and is corrected on the same wake (a real model rarely invents a skill; an
  `idle` with no task is refused too; `integrations/dsh`'s `test/e2e.mjs` sends an unknown skill).

## J. Add a plugin or a wake rule

Source of truth: [docs/guides/extending.md](../guides/extending.md#plugins-and-devices). A plugin is a separate process on the
hub (`apexio.stream.transport.RemoteStream`; `examples/plugins/alert.py`) or any WebSocket device
(`examples/plugins/esp32_door/`). Raw data goes to `ext.<plugin>.*`; to wake the cognition_sys2, write an `event`
with `payload.source` set to the plugin name. A hub with `hub.tokens` serves a plugin only after it subscribed with
one of them (a token with an empty issuer list for a plugin that sends no command). A plugin that sends `command`s
needs its own issuer in a copy of `apexio/control/authority.yaml` (lower priority than `operator` and
`cognition_sys2`) and a hub token that lists it. A new wake
rule follows the same path: subscribe to `policy.*`, `obs.state` or `ext.*`, decide, write an `event`.

A plugin needs a running hub: route F's ([deploy, route F](deploy.md#f-connect-a-robot-to-the-full-apexio-loop)), with
the robot or with a [recorded body](deploy.md#without-the-robot-a-recorded-body).

* **A process on the hub**: `python examples/plugins/alert.py --stream ws://HUB:9100` (the hub's port; with
  `hub.tokens`, its token in `APEXIO_STREAM_TOKEN`). Run it where it reaches the hub, check its listening sockets as
  for the other components (it opens none), and stop only what you started.
* **A device** (`examples/plugins/esp32_door/`): flashing it is the device's own toolchain (Arduino IDE or
  `arduino-cli`, the board package, the libraries the sketch names) and the user's hands (the reed switch, the board
  on USB). Its Wi-Fi password and hub token are compiled into the firmware: the user types them into their copy, they
  never go into the repository. The device reaches the hub over the LAN, so the hub listens off loopback: a
  **STOP (destructive)** that names the address, with `hub.tokens` set first.
* **A plugin that commands**: an issuer allowed `set_goal` or `release` moves the robot. Its first command is behind
  **STOP (publish)** and the first goal it starts behind **STOP (first motion)**, like the policy's.

### Review

Often wrong:

* Subscribing to `*` or `obs.image.*` when the plugin needs sparse channels: it costs the hub work on every frame.
* An `event` without `payload.source`, or with a name other than the plugin's.
* A device that does not know the robot's step writes a made-up step instead of `step: -1`.
* A commanding plugin given an issuer priority at or above `operator` or `cognition_sys2`.
* Treating a token with an empty issuer list as harmless: its holder reads every channel and can write `event`
  (the cognition_sys2 acts on those) and `ext.*`.

Must check (each for the plugins it applies to: the writes for a plugin that writes, the tokens for a hub with
`hub.tokens`, the command for a plugin that commands; `alert.py` only reads: on a hub without tokens its checks are
the last two):

- [ ] `apexio inspect --url ws://HUB:9100 tail event -f` (and `tail ext.<plugin>.<x> -f`) shows the plugin's writes.
- [ ] Without a token the hub answers `unauthorized`; a command sent with a token that does not list the plugin's
      issuer gets `not permitted`; with the plugin's token, `ok`.
- [ ] Killing the plugin leaves control's timeline unchanged.
- [ ] The plugin does what it is for, once: the alert forwarder prints a line for an e-stop sent from the console and
      for a component stopped on purpose; the door sensor's open writes `ext.door.state` and an `event` that wakes the
      cognition_sys2.

