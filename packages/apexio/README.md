# apexio

The robot-side runtime of Hy-Embodied-Apexio-1.0: Cognition-Sys2 wakes up on demand when the always-on PerAction core's
consequence prediction departs from reality or a subgoal completes. This package has no torch dependency; the PerAction
model itself lives in `apexio-peraction`, or any server that speaks the [policy protocol](../../docs/protocols/policy.md).

```bash
pip install -e packages/apexio
```

| Command | Does |
|---|---|
| `apexio control --profile P` | the Robot Protocol v2 front end for the robot client, the PerAction client, hold / prepare lanes, command execution |
| `apexio hub --profile P` | the stream hub every other process connects to: fan-out, tokens, recording |
| `apexio trigger --profile P` | Event Trigger: compares predictions with reality, checks subgoal progress and navigation arrival, raises events |
| `apexio cognition-sys2 --profile P` | Cognition-Sys2: one decision per event from an OpenAI-compatible VLM, or from an external one over the gateway |
| `apexio console --profile P` | the operator UI (timeline, cameras, instructions, hold / e-stop) |
| `apexio inspect ...` | recordings and live hubs from the terminal |

One profile configures all of them, one section each: [docs/reference/profile.md](../../docs/reference/profile.md), with
[examples/robots/agibot_g2/profile.yaml](../../examples/robots/agibot_g2/profile.yaml) as the worked example.

| Module | Contents |
|---|---|
| `apexio.wire` | Robot Protocol v2 (robot client <-> control) and Policy Protocol v3 (control <-> PerAction server) |
| `apexio.stream` | channels, the hub's WebSocket transport, recordings, diagnostics |
| `apexio.control`, `apexio.hub`, `apexio.trigger`, `apexio.cognition_sys2`, `apexio.console` | the five processes |

The contracts (Robot Protocol v2, Policy Protocol v3, stream schema) and what may be imported from outside are in
[docs/guides/extending.md](../../docs/guides/extending.md#compatibility-promises).
