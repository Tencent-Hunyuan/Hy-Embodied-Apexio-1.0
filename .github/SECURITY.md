# Security

Apexio moves a robot. Read this before putting any of its ports on a network.

## What listens, and who may talk to it

| Listener | Default bind | Authentication | Who reaches it can |
|---|---|---|---|
| `apexio control`, Robot Protocol v2 (`control.port`, 9000) | `127.0.0.1` (`control.host`) | none | act as the robot client: send observations, set and clear goals |
| `apexio control`, health (`control.health_port`) | `control.host` | none | read `livez` / `readyz` and `/info` (layout, skills, policy info) |
| `apexio control`, its own stream (`control.stream_port`, 9101) | `127.0.0.1` | none | everything the hub can; loopback only, by design |
| `apexio hub` (`hub.port`, 9100) | `127.0.0.1` | optional `hub.tokens` | read every channel (camera frames included); write events; write the commands its token lists |
| `apexio console` (`console.port`) | `127.0.0.1` | none | everything an operator can: instructions, hold, e-stop and its release |
| `apexio cognition-sys2`, gateway (`cognition_sys2.gateway.port`, 9300) | `127.0.0.1` | optional token (`APEXIO_COGNITION_SYS2_GATEWAY_TOKEN`) | decide the robot's sub-tasks |
| `apexio-peraction serve core` (`--port`, 8848) | `127.0.0.1` unless `--host` | none | drive the policy; read `/info` & `/frames/*`; one WebSocket client at a time |
| `apexio-peraction serve cognition-sys1` (`--port`, 8849) | `127.0.0.1` unless `--host` | none | submit images/instructions for Cognition-Sys1 goal-token encoding |

What follows from the table:

* Apexio is built for a robot's own development network, where everyone on it is a developer: nothing asks for a
  token by default. The hub and the Cognition-Sys2 gateway check tokens only when you configure them.
* The wire port, the console and the policy server have no authentication. Keep them on loopback or on the robot's
  own network segment; reach a console elsewhere through an SSH tunnel.
* A hub token is a capability, not an identity. Any token lets its holder read the cameras and write `event`s, and the
  cognition_sys2 acts on a `user_input` event as on the operator's words. Give a device its own token with an empty
  issuer list, and treat every token as able to start a task.
* Tokens and API keys come from environment variables (`APEXIO_STREAM_TOKEN`, `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN`, the `*_api_key_env`
  profile keys). None of the listeners uses TLS: a token sent over an untrusted network can be read on the way.
* The software limits are a second line, not the first: `control.layout.limits` bounds the velocities a policy may
  command, a policy that does not answer in time gets a hold, an e-stop command latches until released. None of this
  replaces the robot's own hardware e-stop and the limits of its controller.
* Recordings (`hub.recording.dir`) hold camera frames and, with `APEXIO_CALL_RECORD_DIR`, every model request including images
  and the operator's audio. Treat them as you treat the cameras.

## Reporting a vulnerability

Report it privately to the maintainers through GitHub's
[private vulnerability reporting](https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0/security/advisories/new), not in
a public issue. Say what you reached, from where, and with which profile. A report that could move a robot gets an
answer first.
