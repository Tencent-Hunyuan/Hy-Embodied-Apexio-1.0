"""Policy protocol constants (version 3): apexio control <-> a policy server."""

from __future__ import annotations

PROTOCOL_VERSION = 3
INFO_PATH = "/info"  # plain HTTP GET on the server's port: what it serves beyond the handshake (no client slot)

# message types ("type"); client -> server
MSG_OBS, MSG_PREDICTION, MSG_RESET, MSG_PING = "obs", "prediction", "reset", "ping"
# server -> client
MSG_ACTION, MSG_PREDICTION_ACK, MSG_RESET_ACK, MSG_PONG, MSG_ERROR = (
    "action",
    "prediction_ack",
    "reset_ack",
    "pong",
    "error",
)

ERR_UNKNOWN_TYPE, ERR_OBS_VALIDATION, ERR_INTERNAL = "unknown_message_type", "obs_validation_error", "internal_error"
ERR_BUSY = "busy"  # the server already serves a client: one policy episode state per server

# What a server can return besides actions. predicted_state / vision_prediction come with the deferred Stage 2 rollout.
CAPABILITIES = (
    "progress",
    "state",
    "vision_realized",
    "vision_intent",
    "predicted_state",
    "vision_prediction",
)

VISION_PREDICTORS = ("prediction", "intent_decoder")
