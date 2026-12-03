# Extending Apexio

Apexio has no plugin loader. Extensions are separate processes on the stream hub, or servers that speak the policy
protocol. Nothing is loaded into the control process, so an extension that crashes or stalls cannot touch the control
loop.

## Plugins and devices

A plugin connects to the hub ([stream protocol](../protocols/stream.md)). A hub with `hub.tokens` serves a plugin only
after it subscribed with one of them (`APEXIO_STREAM_TOKEN` for `RemoteStream`); give a plugin that sends no command
its own token with an empty issuer list. Whoever holds any token reads every channel and can write `event` (the
cognition_sys2 acts on those) and `ext.*`: hand tokens out accordingly.

* raw device data goes to `ext.<plugin>.*` (plain maps or numbers; `step: -1` lets the hub stamp the robot step);
* to wake the cognition_sys2, write an `event` with `payload.source` = the plugin name; the cognition_sys2 is told
  such events are external and acts only if the images support them;
* a `command` needs an issuer allowed by the plugin's token and listed in the authority file (copy
  `apexio/control/authority.yaml`, add the plugin's issuer with a lower priority than `operator` and `cognition_sys2`,
  point `control.authority` at it); the kinds, their arguments and the reports are in
  [the stream protocol](../protocols/stream.md#commands).

Subscribe only to what you need. The hub (`apexio hub`) is its own process, so subscribers never load the control
process, but a subscriber of `*` or `obs.image.*` still costs the hub work on every frame.

Examples: [`examples/plugins/esp32_door`](../../examples/plugins/esp32_door) (a door sensor on an ESP32 posts an event),
[`examples/plugins/alert.py`](../../examples/plugins/alert.py) (forwards e-stops and silent components).

New wake rules follow the same path: subscribe to `policy.*`, `obs.state` or `ext.*`, decide, write an `event`.

## An external Cognition-Sys2

The cognition_sys2's decisions can come from outside the process: with `cognition_sys2.mode=external` (or `shadow`)
it serves the [Cognition-Sys2 gateway](../protocols/cognition_sys2_gateway.md), and whatever holds its lease decides each
wake with one `decide`. The task state and the supervision rules stay in the cognition_sys2, so the client only chooses
among the catalog skills and the protocol's actions. Any agent framework can be the external Cognition-Sys2 by
implementing those few messages; a walk-through with a minimal client is in
[architecture/overview.md](../architecture/overview.md#an-external-agent-as-cognition-sys2).

## Another world model

`apexio control` only knows `control.policy.url` and the [policy protocol](../protocols/policy.md). A server that
implements it and reports its capabilities in the handshake replaces PerAction; the trigger enables the signals those
capabilities support. The minimum is a `pong` with the robot's layout and `"capabilities": []`, and `actions` in every
`action` reply: control then asks for nothing else and the trigger wakes the cognition_sys2 only on its clock.

## A new robot

Write a profile: `control.layout` (state and action fields, cameras, gripper units, base pose, body `parts` that
`skills.<id>.free` can release, `unactuated` fields the client does not drive) and `control.skills`
([every key](../reference/profile.md#controllayout)). Control knows no field names beyond the profile.
Describe the body for PerAction in `apexio_peraction/configs/embodiment/<name>.yaml`, the file named as its `name` (cameras with their LeRobot video
keys, state / action fields, grippers, masked fields, the conventions into the pretraining frame, pose100 slots) and
post-train on its LeRobot v3 data ([PerAction architecture](../architecture/peraction.md)); no code changes. The embodiment
and the profile's `control.layout` name the same fields in the same order and the same cameras (`policy_name` is
`<camera>_camera`); `apexio control` checks them against the server's handshake and refuses to start on a mismatch. A robot without a
camera named `head` sets `trigger.keyframe_cams` (the first one is the camera the gate watches).

## Compatibility promises

| Contract | Version | Policy |
|---|---|---|
| Robot Protocol (v2) | `v2` | frozen; optional fields only; a breaking change becomes v3 alongside v2 |
| Policy Protocol (v3) | `protocol_version` 3 + capabilities | additions only |
| stream | `major.minor` | additions bump minor; renames / removals bump major; peers and recordings must share the major; a major bump ships a recording converter as a tool |
| checkpoint | `format_version` 4 (safetensors metadata, checked on load) | a breaking change ships a converter as a tool; the loader has no compatibility branches |
| profile | unknown keys are errors | a renamed key fails loudly instead of falling back to a default |
| Python API | CLI, the four contracts (`apexio.wire`), `apexio.stream` (`RemoteStream`, the value types), `apexio.motion` (a minimum-jerk path to a pose), `PerActionCore`, `PerActionConfig`, `PerActionInferenceEngine` | everything else is internal; 0.x minor versions may break. `examples/` stays inside this (`tests/test_layering.py`) |
