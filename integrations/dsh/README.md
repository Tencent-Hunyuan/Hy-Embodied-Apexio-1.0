# @apexio/dsh

[中文](README_zh.md)

A [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (DSH) plugin that makes one DSH session the
robot's Cognition-Sys2: every wake of the robot side's Cognition-Sys2 gateway
([docs/protocols/cognition_sys2_gateway.md](../../docs/protocols/cognition_sys2_gateway.md)) arrives
in that session as a message with the camera frames, and the session's Agent answers it with `apexio_decide`. The
supervision (task state, completion check, arrival stop, stuck check, dropping stale decisions) stays on the robot
side; the Agent decides which skill runs next, never how the joints move.

## What it does

- **Connection**: one WebSocket to `gatewayUrl`, a `hello` (token, `version: 1`, `client_id: dsh:<host>/<sessionId>`),
  and the lease once the `welcome` arrives. It reconnects after 1, 2, 5, 10, 30 s; `busy` (another client holds the
  lease) and `unauthorized` are logged and retried.
- **Wakes**: delivered as a follow-up when the bound Agent is idle, as a steer while it runs, through one serial
  queue; deduplicated by `wake_id`, and a `redelivery` is marked as one. After a Host restart a wake still queued in
  the session is delivered once more.
- **Frames**: `image_url` data URLs (PNG, JPEG, WebP, GIF) go into DSH's attachment store as image blocks;
  `input_audio` becomes a line of text; a frame the store refuses becomes a text note and the wake still arrives.
- **Cancellation**: `wake_cancelled` is injected as a note (it does not wake the Agent) and closes the open wake.
- **Prompt**: the `welcome`'s `prompt` (the protocol, the site notes, the tool rules) becomes a system-prompt section
  of the bound Agent only; without a system-prompt service it is prefixed to the first wake.
- **Tools**, registered on the bound Agent only:
  - `apexio_decide`: `action` (`continue reply set_goal resume idle hold complete`), `skill`, `task`, `message`,
    `review_after_s` (0..300); `wake_id` defaults to the open wake.
  - `apexio_status`: the task, sub-task and control state.
  - `apexio_observe`: the latest camera frames, `cams` optional (`["head"]`).

  A tool returns the gateway's `result`; a gateway error fails the tool with `code: message`
  (`rejected: unknown skill: ...`), and the Agent corrects and decides again.
- **What you type** (`relayUserMessages`, on by default): a message you type yourself in the bound session (source
  `user`) goes to the robot as an operator instruction (`instruct`) when the Agent reads it, and comes back as a
  `user_input` wake. The plugin's own wakes, scheduled jobs and sub-agent prompts are not relayed.

## Install

Needs Node.js 24.9 or newer, DSH `>=0.2.2-rc.1 <0.3.0` (tested on 0.2.2-rc.1 and 0.2.2-rc.5) and `pnpm` on `PATH`
for `dsh plugin` (`corepack enable pnpm`). The plugin has no npm dependencies of its own; it uses the
`@deepseek-ai/*` packages of the DSH that loads it.

```bash
npm install -g @deepseek-ai/dsh@0.2.2-rc.5      # or any DSH in the range above
dsh plugin --profile web add file:/ABSOLUTE/PATH/TO/integrations/dsh
```

`file:` copies the directory into the profile: run the same `add` again after changing the plugin. In the Web UI the
Plugins page shows the bundle; the Agent can also install it with its plugin manager tool (`install_bundle`, the
directory as target). `corepack enable pnpm` writes into Node's own `bin`; `corepack enable --install-directory DIR
pnpm` with `DIR` on `PATH` keeps it elsewhere.

Run the profile with `dsh --profile web --host 127.0.0.1 --port 3080 --no-open` (those are the defaults but
`--no-open`); it prints the Web UI's URL with its access token. To try it without touching your own DSH, point
`DSH_HOME` (default `~/.dsh`) and `DSH_AGENTS_HOME` (default `~/.agents`, which DSH reads too) at scratch directories
for both `dsh plugin` and `dsh`.

## Configure

1. **The session.** Make a session for the robot and get its id (run `echo $DSH_SESSION_ID` in it), or let the
   plugin make one: give a `sessionId` that does not exist yet (`session-` and a UUID) and set `workspace` to a
   directory; the plugin then creates the session there, titled "Apexio robot". With `workspace` empty it never
   creates one. Use an empty directory: the bound Agent is an ordinary DSH Agent with its file and shell tools in
   that workspace.
2. **The plugin's row** in the profile's `cordis.patch.yml` (`$DSH_HOME/profiles/<profile>/cordis.patch.yml`,
   `DSH_HOME` defaults to `~/.dsh`), with the whole `config`:

   ```yaml
   - id: apexio-dsh
     config:
       gatewayUrl: ws://127.0.0.1:9300
       sessionId: <the robot session's id>
       relayUserMessages: true
       workspace: ''
   ```

   With an empty `sessionId` the plugin does not connect and says so in the log.
3. **The model.** The bound Agent's model must take images (wakes carry camera frames) and call tools. Any route of
   `@deepseek-ai/dsh-llm-pi-ai` does; the key stays in an environment variable or DSH's credentials file, never in
   the patch. An OpenAI-compatible endpoint, as an example:

   ```yaml
   - id: llm-pi-ai
     config:
       providers:
         my-gateway:
           apiKeyEnv: MY_GATEWAY_API_KEY
           api: openai-responses        # Azure OpenAI's /openai/v1 refuses tools with reasoning on chat completions
           baseURL: https://HOST/openai/v1
           models:
             - {id: MODEL, input: [text, image]}
   - id: agent-default-model
     config: {provider: my-gateway, model: MODEL}
   ```

   A DSH turn with a tool call took 5 to 11 s with gpt-6-astra: keep the robot side's
   `cognition_sys2.gateway.decision_timeout_s` (60 s by default) well above the slowest turn, or every wake times out.

4. **The token.** The robot side reads the gateway token from `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN`; the plugin resolves the DSH
   credential of the same name. Either write it into `~/.dsh/.credentials.yaml` (mode 600, read on change):

   ```yaml
   version: 1
   refs:
     APEXIO_COGNITION_SYS2_GATEWAY_TOKEN: <the same random string as the robot side>
   ```

   or put `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN=...` into `~/.dsh/.env`, or export it before starting DSH (both read at start). The
   plugin does not connect without a token: set one on the robot side too, or the gateway lets any client take the
   lease.

## SSH tunnel

The gateway runs on the robot side (next to the hub) and listens on `127.0.0.1` only. On the machine that runs DSH:

```bash
ssh -N -L 9300:127.0.0.1:9300 ROBOT_SIDE_HOST
```

and keep `gatewayUrl: ws://127.0.0.1:9300`. The plugin reconnects when the tunnel drops; one client holds the lease at
a time.

## From shadow to external

On the robot side, `cognition_sys2.mode`:

1. `shadow`: the oneshot model drives the robot; this plugin gets the same wakes and its decisions are only recorded
   (the tool returns `status: "shadow"`, the wake says `mode: shadow`). With `cognition_sys2.gateway.ledger_dir` set,
   `ledger.jsonl` holds both decisions of every wake for comparing them offline.
2. `external`, after that comparison and the user's yes: restart the cognition_sys2; from then on only this
   plugin's decisions run. No sub-task starts while no client holds the lease (a wake waits up to
   `decision_timeout_s`); a lost lease follows `on_lease_loss` (`continue` / `hold`).

The plugin needs no change between the two: the gateway tells the mode in its `welcome`.

## Try it without a robot

```bash
APEXIO_COGNITION_SYS2_GATEWAY_TOKEN=... python tools/run_mock_body.py --port 9300 --auto \
    --image examples/robots/agibot_g2/skills/navigate_to_sink.jpg
```

is a body with two skills, an instruction at start and a completion candidate in every sub-task. Without `--image`
its camera is a flat grey frame, and a multimodal model holds every wake because it cannot see the counter. The
picture never changes, so a careful model keeps a wiping sub-task running instead of completing it: that is the
supervision working, not a fault.

## Test

```bash
mkdir -p ~/dsh-test && npm install --prefix ~/dsh-test @deepseek-ai/dsh@0.2.2-rc.5
DSH_ROOT=~/dsh-test node --import ./test/dsh-resolve.mjs --test 'test/*.test.mjs'
APEXIO_COGNITION_SYS2_GATEWAY_TOKEN=... DSH_ROOT=~/dsh-test node --import ./test/dsh-resolve.mjs test/e2e.mjs ws://127.0.0.1:9300
```

`DSH_ROOT` is a directory whose `node_modules` holds DSH's `@deepseek-ai/*` packages (an npm install, a checkout, or
the `dsh/` directory extracted from a desktop app's `app.asar`); `test/dsh-resolve.mjs` resolves the plugin's peers
from it. `test/e2e.mjs` (not part of the `--test` run) runs the real plugin against a live gateway (`tools/run_mock_body.py --auto` without
`--image`) with a stand-in Agent and scripted decisions.

## Known limitations

- Every wake's frames go into DSH's attachment store, which never deletes: a long run fills the disk.
- A bound session that was deleted or cannot be resumed fails wake delivery in the Host log only, in no session.
- The `wake_id` deduplication is in memory (the last 256); after a Host restart a wake the Agent read but did not
  decide arrives again as a redelivery (`decide` is idempotent per `wake_id`: a repeat returns `duplicate`).
- With a model that takes no images DSH replaces the frames with text placeholders: the Agent no longer sees the robot.
- DSH reports an optional plugin that fails to load or waits for a service only as a warning, and a `web` profile
  prints no plugin log: when no wake arrives, check that the session was created (with `workspace` set) and that the
  robot side's ledger shows a lease.
