# Policy protocol (version 3)

Between `apexio control` and a policy server (`apexio-peraction serve core`, or any world-action model that implements it). One
WebSocket; msgpack binary frames. The shared implementation is `apexio/wire/policy/`.

Arrays travel in the one array encoding apexio uses off the robot link (`apexio/wire/array_codec.py`, the stream's too):
`{"__nd__": true, "d": "<f2", "s": [N, C], "b": raw bytes}`, `d` a numpy dtype string, `b` the C-order bytes.

## Messages

Only `actions` are required. A client asks for `aux` only when the server declares some capability, and for the
Stage 2 consequence prediction (`"prediction": true`) only when it declares `predicted_state` or `vision_prediction`; a
reply carries what the server has, and `apexio control` uses what is there.

Client -> server:

```text
{"type": "ping"}                                                  handshake
{"type": "reset"}                                                 a new subgoal (Cognition-Sys1 re-reads the start frame)
{"type": "obs",
 "images": {"head_camera": img, ...},           one "<camera>_camera" per checkpoint camera; img = HxWx3 uint8 array, or JPEG / PNG bytes
 "instruction": "move to sink",
 "state":  [float] * state_dim,                                   grippers in model units (0 open .. 1 closed)
 "count":  15,                                                    actions in this reply (at most one chunk)
 "aux":    {"tag": step, "prediction": true, "intent"?: false, "defer_prediction"?: true}}  optional: ask for predictions
{"type": "prediction", "tag": step, "actions": [[float] * action_dim] * count}              committed action chunk for Stage 2 Prediction Expert
```

Server -> client:

```text
{"type": "pong", ...handshake}
{"type": "reset_ack"}
{"type": "prediction_ack"}                                        sent immediately before the Stage 2 GPU rollout runs
{"type": "action", "actions": [[float] * action_dim] * count, "step": int, "latency_ms": float,
 "aux":            {"tag", "progress", "state", "field_ids", "vision_realized", "vision_intent"?},
 "aux_prediction": {"tag", "state", "vision"}}                    the Stage 2 prediction rollout of the previous aux request
{"type": "error", "code": "obs_validation_error" | "unknown_message_type" | "internal_error" | "busy", "message": str}
```

Images of any size are accepted: the server center-crops each to its model's aspect and resizes it (`fit_image`).
A client that sends them already fitted to the handshake's `image_size` (as `apexio control` does) sends ~0.4 MB per
G2 request instead of ~2.8 MB, and the server's resize is then the identity: the outputs are the same.

The aux arrays are fp16. `aux.state` is the current state in the model's normalised frame; `aux.vision_realized` the
current-frame vision features (`[N, C]`, `field_ids` gives each row's camera); `aux.vision_intent` the features
predicted `future_steps` ahead by the optional `QueryDecoder`. The Stage 2 prediction rollout runs on the server right
after a reply is sent and comes back with the next reply: `aux_prediction.state` is the predicted state for the next
`horizon` steps, `aux_prediction.vision` the Prediction Expert vision prediction.

A server serves one client at a time (the episode state is the server's): a second connection gets `busy` and is
closed until the first one leaves.

An episode is one instruction from its first frame on: Cognition-Sys1 reads the instruction and that frame once. A new
episode starts with `reset`, with an `obs` whose `instruction` differs from the previous one, and with a new connection;
a rollout still owed to the episode before (`aux_prediction`) is dropped.

## Handshake

```text
{"type": "pong", "protocol_version": 3,
 "capabilities": ["predicted_state", "progress", "state", "vision_intent", "vision_prediction", "vision_realized"],
 "layout": {"action_dim": 32, "state_dim": 56, "gripper_dims": [18, 19],
            "state_gripper_dims": [39, 40],                                  optional from here on
            "state_fields": [["l_hand_pose_root", 9], ...], "action_fields": [["l_hand_pose_root", 9], ...]},
 "cameras": ["head_camera", "left_wrist_camera", "right_wrist_camera"],
 "image_size": [192, 256], "frame_offsets": [0, 15],
 "control_fps": 15.0, "embodiment": "agibot_g2_eef"}
```

`apexio control` refuses to start when the protocol version, the dims or the gripper dims differ from the robot
profile's `control.layout`, and so does any optional item the server reports that differs: the field names and dims
in order (`state_fields` / `model_action_fields`), the state gripper dims (`gripper.state_indices`) and the camera
keys (`cameras.<cam>.policy_name`), the control rate (`control.policy.control_fps`) and the step the vision
prediction is for (`control.policy.future_steps` = `frame_offsets[1]`). PerAction reports them all from the
checkpoint; an item a server does not report is logged and not checked. It then
publishes `meta.policy_capabilities` with the trigger signals the capabilities support under its own settings
(`control.policy.prediction`, `control.policy.vision_predictor`):

| Trigger signal | Needs |
|---|---|
| `progress` (completion candidate) | `progress` |
| `state` (measured vs predicted state) | `predicted_state`, with `prediction: true` |
| `vision` (current vs predicted features) | `vision_realized` and `vision_prediction` (`vision_predictor: prediction`, `prediction: true`) or `vision_intent` (`vision_predictor: intent_decoder`) |

A server that predicts nothing still drives the robot; the trigger then wakes Cognition-Sys2 only on progress or
on its clock (`cognition_sys2.period_s`).

## Server info

`GET /info` is plain HTTP on the server's own port (`curl http://HOST:PORT/info`; `apexio.wire.policy.fetch_info`).
It is not a protocol message and takes no client slot: it answers while another client is being served, so a robot
client or an agent on another machine can read what the server serves without the training host's files. A server
without it answers the plain request with an error status, which `fetch_info` returns as `None`. `apexio-peraction serve core`
answers with JSON:

```text
{"info_version": 1, "server": "apexio-peraction serve core", "versions": {...},
 "handshake":     the pong body (no readiness token),
 "checkpoint":    {"run": "<run dir name>", "file": "checkpoint_step_N.safetensors", "step": N},
 "inference":     {"num_denoise_steps", "inference_horizon", "compile", "chunk"},
 "embodiment":    {"name", "state" / "action": [[field, dim, kind]], "grippers", "invert", "relative",
                   "flip_rotation", "masked_state", "cameras": {name: {"video", "merge", "pretrain"}}, "conventions"},
 "normalization": {"frame", "state": {field: {"mean", "std", "min", "max", "q01", "q99"}}},
 "data":          the run's deploy_info.json, or null for a run trained before it existed}
```

Training writes it; `apexio-peraction data export-deploy-info` writes it into an older run directory. Paths are reduced
to names.

Only additions are allowed within version 3: new optional message fields and new capabilities. A version mismatch is
refused at the handshake.
