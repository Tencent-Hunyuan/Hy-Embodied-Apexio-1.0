"""Policy protocol (version 3): apexio control <-> a policy server (PerAction, or any model that speaks it).

One WebSocket, msgpack binary frames, arrays in the ``apexio.wire.array_codec`` encoding. Client -> server:
``{"type": "obs", "images": {camera: HxWx3 uint8 array or JPEG / PNG bytes}, "instruction": str, "state": [float],
"count": n, "aux": {"tag": step, "prediction": bool, "intent"?: bool, "defer_prediction"?: bool}}``,
``{"type": "prediction", "tag": step, "actions": [[float]]}`` (committed action chunk for Stage 2 Prediction Expert),
``{"type": "reset"}``, ``{"type": "ping"}``. Server -> client:
``action`` (``actions``: n x action_dim; ``aux`` when asked; ``aux_prediction``: the deferred Stage 2 consequence
prediction of the previous ``aux`` request), ``prediction_ack``, ``reset_ack``, ``pong`` (the handshake,
``handshake_payload``), ``error`` (``code``, ``message``).
"""

from apexio.wire.policy.client import PolicyClient, fetch_info
from apexio.wire.policy.protocol import (
    CAPABILITIES,
    ERR_BUSY,
    ERR_INTERNAL,
    ERR_OBS_VALIDATION,
    ERR_UNKNOWN_TYPE,
    INFO_PATH,
    MSG_ACTION,
    MSG_ERROR,
    MSG_OBS,
    MSG_PING,
    MSG_PONG,
    MSG_PREDICTION,
    MSG_PREDICTION_ACK,
    MSG_RESET,
    MSG_RESET_ACK,
    PROTOCOL_VERSION,
    VISION_PREDICTORS,
)
from apexio.wire.policy.schema import (
    aux_payload,
    check_handshake,
    fit_image,
    handshake_payload,
    public_handshake,
    trigger_signals,
)

__all__ = [
    "CAPABILITIES",
    "ERR_BUSY",
    "ERR_INTERNAL",
    "ERR_OBS_VALIDATION",
    "ERR_UNKNOWN_TYPE",
    "INFO_PATH",
    "MSG_ACTION",
    "MSG_ERROR",
    "MSG_OBS",
    "MSG_PING",
    "MSG_PONG",
    "MSG_PREDICTION",
    "MSG_PREDICTION_ACK",
    "MSG_RESET",
    "MSG_RESET_ACK",
    "PROTOCOL_VERSION",
    "PolicyClient",
    "VISION_PREDICTORS",
    "aux_payload",
    "check_handshake",
    "fetch_info",
    "fit_image",
    "handshake_payload",
    "public_handshake",
    "trigger_signals",
]
