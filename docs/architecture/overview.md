# Architecture, and an external agent as the robot's Cognition-Sys2

[中文（带图）](overview_zh.md)

Apexio runs a robot as two decoupled loops. An always-on fast loop (≥ 15 Hz) drives the body: the **PerAction core**
(`apexio-peraction serve core`) turns camera frames, proprioceptive state and cached **Cognition-Sys1** goal tokens into action
chunks, while forecasting the physical consequences of the committed actions. An on-demand slow loop deliberates only
when something happens: the **Event Trigger** (`apexio trigger`) compares those predictions against reality and tracks
subgoal progress and navigation arrival; when they depart (contact, blocked motion, a person entering the scene, or a
subgoal that looks done) it wakes **Cognition-Sys2** (`apexio cognition-sys2`), which decides what the body does next.
Between wakes no Cognition-Sys2 model is called and the body keeps executing.
In the *Hy-Embodied-Apexio-1.0* technical report, both deliberative planning (**Cognition-Sys2**)
and scene-grounded goal encoding (**Cognition-Sys1**) sit inside the **on-demand Cognition tier** behind a **Trigger
Router**, above the **always-on PerAction core**; the full report-to-code mapping is in
[peraction.md](peraction.md#in-the-technical-report).

Cognition-Sys2 is split in two: the **supervision** (task state and the rules that protect the robot) stays on the
robot side, and the **decider** (one decision per wake) is replaceable. An external agent or harness can be the
decider: it then gets a continuous perception–action body over one WebSocket.

## Processes

```mermaid
flowchart LR
  subgraph robot["Robot"]
    RC["robot client<br/>ROS / vendor SDK"]
  end
  subgraph side["Robot-side GPU machine"]
    C["apexio control<br/>lanes: policy / prepare / hold"]
    P["apexio-peraction serve core<br/>actions + predicted future"]
    H["apexio hub<br/>stream fan-out, recording"]
    T["apexio trigger<br/>prediction vs reality"]
    RB["apexio cognition-sys2<br/>supervision + decider"]
  end
  subgraph any["Anywhere on the network"]
    CON["apexio console<br/>operator UI"]
    PL["plugins / devices"]
    M["the decider<br/>an LLM API, or your agent"]
  end
  RC <-->|"Robot Protocol v2 :9000<br/>frames, state / action chunks"| C
  C <-->|"Policy Protocol :8848"| P
  C <-->|"control's stream :9101<br/>loopback"| H
  H <--> T
  H <--> RB
  H <--> CON
  H <--> PL
  RB <-->|"OpenAI API (oneshot)<br/>or Cognition-Sys2 gateway :9300"| M
```

| Process | What it does | Contract |
|---|---|---|
| `apexio control` | serves the robot client every step; picks the lane that answers (policy, the prepare lane that moves to a skill's start / end pose, or hold); executes commands; owns the stream | [Robot Protocol v2](../protocols/robot.md), [policy protocol](../protocols/policy.md) |
| `apexio-peraction serve core` | an action chunk per request, with progress, the realized vision features and the predicted future (state and vision) | [policy protocol](../protocols/policy.md) |
| `apexio hub` | mirrors control's stream to every other process, takes their writes (events, commands), records sessions | [stream protocol](../protocols/stream.md) |
| `apexio trigger` | pairs predictions with what happened; writes a `review` event on a deviation, a completion candidate or a scene change | `system.event` on the stream |
| `apexio cognition-sys2` | turns events into at most one command per decision, under the supervision rules | `control.command` / `control.report` on the stream; [Cognition-Sys2 gateway](../protocols/cognition_sys2_gateway.md) |
| `apexio console` | the operator's timeline, instructions, hold and e-stop | the stream |

Every process except control and the policy server meets the others only through the stream (`tests/test_layering.py`
enforces it). One profile configures all of them ([profile.md](../reference/profile.md)).

## The two loops

```mermaid
sequenceDiagram
  participant R as robot client
  participant C as control
  participant P as PerAction
  participant T as trigger
  participant B as Cognition-Sys2
  participant M as decider
  loop every control step (15 Hz on the G2)
    R->>C: predict: the frames since the last request
    C->>P: images, state, the current skill's instruction
    P-->>C: action chunk, progress, predicted state and vision
    C-->>R: the chunk of the selected lane
    C--)T: obs.*, policy.* (through the hub)
  end
  Note over T: measured vs predicted: a deviation,<br/>a completion candidate, a scene change
  T--)B: event review, with keyframes
  B->>M: wake: context and pictures
  M-->>B: decision
  B--)C: command (set_goal / hold / release / finish ...)
  C--)B: report
```

The fast loop never waits for the slow one. A command changes what the fast loop does from its next step on: a new
skill (control first moves to the skill's start pose on the prepare lane), a hold, a release, an end pose. If the
policy server does not answer in time, control answers the robot with hold.

## The Cognition-Sys2: supervision and a replaceable decider

```mermaid
flowchart TB
  subgraph RB["apexio cognition-sys2 (robot side)"]
    S["supervision<br/>task state · hold on a completion candidate · navigation arrival stop<br/>stuck check · drop decisions the state has overtaken · one command at a time"]
    S -->|"context + pictures"| DEC{{"decider"}}
    DEC -->|"Decision"| S
  end
  DEC -.->|"mode=oneshot"| LLM["OpenAI-compatible model<br/>cognition_sys2.model"]
  DEC -.->|"mode=external"| GW["Cognition-Sys2 gateway :9300"]
  DEC -.->|"mode=shadow"| SH["oneshot drives,<br/>the gateway's client decides for the record"]
  GW <-->|"WebSocket, JSON"| AG["your agent / harness<br/>(holds the lease)"]
  S -->|"command"| HUB["hub → control"]
```

`cognition_sys2.mode` selects who decides: `oneshot` (default, one call to `cognition_sys2.model` per wake),
`external` (whatever holds the gateway's lease) or `shadow` (oneshot drives, the external client gets the same wakes
and its decisions are only recorded in `cognition_sys2.gateway.ledger_dir`, to compare the two). The supervision is the same
in all three: a decider can only choose among the profile's skills and seven actions, and the robot-side rules apply to
whatever it chooses.

## An external agent as Cognition-Sys2

```mermaid
flowchart LR
  subgraph body["Apexio, the body: always running on the robot side"]
    X["run the current skill<br/>(PerAction, every step)"] --> S["sense the world<br/>(cameras, state vs prediction)"]
    S --> T["trigger finds an event<br/>(departure, likely completion, someone enters)"]
    R["supervision rules<br/>(validate, hold still first, drop stale decisions)"] -- "commands" --> X
  end
  subgraph agent["your agent / harness: Cognition-Sys2"]
    D["think, then decide<br/>(one decision per wake)"]
  end
  T -- "perceive: wake<br/>(event, context, pictures)" --> D
  D -- "act: decide<br/>(one of 7 actions, catalog skills only)" --> R
  R -. "feedback: applied / dropped / failed" .-> D
  D -. "look again: observe / status" .-> S
```

To the agent the gateway is a body it perceives and acts through:

| Embodied loop | Gateway message | |
|---|---|---|
| perceive, pushed | `wake` | the event that woke it (`context.event`: `user_input`, `review` with `facts.reason` `surprise` / `progress` / `watch` / `arrived` / `stuck` / `follow_up`, ...), the task, the running skill, the control lane, the skill catalog, recent decisions and their outcomes, and `pictures`: the latest frame of every camera, the trigger's keyframes, the reference "done" images |
| perceive, pulled | `observe`, `status` | the latest frames of any camera; the task / skill / control state, any time |
| act | `decide` | one decision per wake: `set_goal` (start or switch to a catalog skill), `resume`, `hold`, `idle`, `complete`, `reply`, `continue`; `message` is said to the operator, `review_after_s` asks for another look later |
| be told | `instruct` | puts the agent's text in as the operator's words; it comes back as a `user_input` wake |
| feedback | `decide` result | `applied` (with what was applied after the supervision rules), `dropped` (the state moved on while it thought), `failed`, or `rejected` (decide again) |

It is continuous: the body runs whether or not the agent is thinking, and wakes it only when there is something to
decide, or when the agent asked to look again (`review_after_s`). At most one wake is open; a wake whose state has
changed is cancelled (`wake_cancelled`). The connection holds a lease: if the agent goes away, the running skill goes
on (`on_lease_loss: continue`, or `hold`), no new skill starts, and an open wake is sent again to the next client that
connects.

```mermaid
sequenceDiagram
  participant A as your agent
  participant G as Cognition-Sys2 gateway
  participant B as Cognition-Sys2
  A->>G: hello (version 1, client_id)
  G-->>A: welcome: prompt (the protocol), status
  B->>G: an event: open a wake
  G-->>A: wake (wake_id, context, pictures)
  opt look again first
    A->>G: observe / status
    G-->>A: latest frames / state
  end
  A->>G: decide (wake_id, decision)
  G->>B: the decision
  B-->>G: applied / dropped / failed
  G-->>A: reply (status, the applied decision)
  Note over G,A: the state changed before a decision:<br/>wake_cancelled, wait for the next wake
```

### Connecting one

1. Run the Cognition-Sys2 next to the hub, in shadow mode first:

   ```bash
   apexio cognition-sys2 --profile examples/robots/agibot_g2/profile.yaml cognition_sys2.mode=shadow \
       cognition_sys2.gateway.ledger_dir=/tmp/cognition_sys2_ledger
   ```

   Without a robot, `python tools/run_mock_body.py --auto` is a body to try the agent on (two skills, a stub
   policy, an instruction at start and a completion candidate in every sub-task).
2. Connect the agent to `ws://ROBOT_SIDE_HOST:9300` (from another machine: `ssh -N -L 9300:127.0.0.1:9300
   ROBOT_SIDE_HOST`). Give it the welcome's `prompt` as its instructions. If `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN` is set on the robot
   side, the `hello` carries it.
3. Compare its decisions with the oneshot model's in `ledger.jsonl`, then restart with `cognition_sys2.mode=external`:
   from then on the agent drives.

A minimal client, run against `tools/run_mock_body.py --auto` (replace `decide` with your agent):

```python
import json
import os

from websockets.sync.client import connect


def decide(context, pictures, refused=""):
    """Your agent: one decision for this wake (the welcome's ``prompt`` explains the fields)."""
    event = context["event"]
    if event["kind"] == "user_input" and not context["task"]:
        skill = next(iter(context["skills"]))
        return {"action": "set_goal", "skill": skill, "task": event["facts"].get("utterance", ""),
                "message": "starting " + skill, "review_after_s": 0}
    if event["facts"].get("reason") == "progress":
        return {"action": "complete", "skill": "", "task": "", "message": "done", "review_after_s": 0}
    return {"action": "continue", "skill": "", "task": "", "message": "", "review_after_s": 0}


conn = connect(os.environ.get("APEXIO_COGNITION_SYS2_GATEWAY_URL", "ws://127.0.0.1:9300"))
conn.send(json.dumps({"op": "hello", "version": 1, "client_id": "my-agent",
                      "token": os.environ.get("APEXIO_COGNITION_SYS2_GATEWAY_TOKEN", "")}))
welcome = json.loads(conn.recv())
assert welcome["op"] == "welcome", welcome  # welcome["prompt"]: the protocol, for your agent's instructions
pending, n = {}, 0


def answer(wake, decision):
    global n
    n += 1
    pending[n] = wake
    conn.send(json.dumps({"op": "decide", "id": n, "wake_id": wake["wake_id"], "decision": decision}))


for raw in conn:  # runs as long as the body does: one wake per event, nothing in between
    msg = json.loads(raw)
    if msg["op"] == "wake":
        answer(msg, decide(msg["context"], msg["pictures"]))
    elif msg["op"] == "reply":
        wake = pending.pop(msg["id"], None)
        if not msg["ok"] and msg["error"]["code"] in ("rejected", "invalid_decision"):  # the wake is still open
            answer(wake, decide(wake["context"], wake["pictures"], refused=msg["error"]["message"]))
        else:
            print(wake["context"]["event"]["kind"], "->", msg.get("result") or msg.get("error"), flush=True)
```

A run of it goes like this:

1. The operator's instruction arrives as a `user_input` wake; the agent answers `set_goal`.
2. When the sub-task looks done, the supervision holds the robot first and sends a `review` (`progress`) wake; the
   agent answers `complete`.
3. Control moves to the skill's end pose, then clears the goal.

In a tool-calling harness the same three requests are the agent's tools, named in the welcome's prompt:
`apexio_decide` (answer the wake), `apexio_observe` and `apexio_status` (look again before answering); each
`wake` becomes a new turn of the agent. A decision that would take a while is fine: the body keeps running the
current skill, and a wake the world has overtaken is cancelled rather than applied late
(`cognition_sys2.gateway.decision_timeout_s`, 60 s by default, closes it if no decision comes).

### What stays with the body

The agent decides what to do, never how the joints move. It cannot invent a skill, bypass the operator (an
operator's hold outranks the Cognition-Sys2), or start a sub-task without a live task. The supervision holds the
robot before asking about a completion candidate, stops a navigation that has arrived, reports a stuck one, drops a
decision the state has overtaken and pauses the task when a command gets no report. The full message reference is in
[cognition_sys2_gateway.md](../protocols/cognition_sys2_gateway.md); the decision semantics (events, actions, completion evidence) are the prompt the
welcome carries.

## Diagram sources

The diagrams on this page are Mermaid, rendered by GitHub. The [Chinese page](overview_zh.md) shows PNGs of the same
diagrams from `docs/images/architecture/`: 1, 3 and 4 are hand-drawn SVGs, 2 and 5 Mermaid (`.mmd`). A change to a
diagram here changes its source there, and the PNG is rendered again: `mmdc -i X.mmd -o X.png -s 2 -b white -t default`
for Mermaid, `rsvg-convert -z 2 -b white -o X.png X.svg` (with a CJK font such as Noto Sans CJK SC installed) for an
SVG.
