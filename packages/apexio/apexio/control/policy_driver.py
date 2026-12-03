"""``RemotePolicyDriver``: Robot Protocol v2 policy adapter over an already-listening policy server (Policy Protocol v3)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from apexio.control.layout import Layout
from apexio.errors import ControlError
from apexio.wire import policy as protocol
from apexio.wire.robot.protocol import CAP_CLEAR_GOAL, CAP_SET_GOAL
from apexio.wire.robot.schema import ActionChunk, ControlResponse, ServerMetadata

logger = logging.getLogger(__name__)

VISION_PREDICTORS = protocol.VISION_PREDICTORS
PREDICTION_CAPS = frozenset({"predicted_state", "vision_prediction"})
RECONNECT_EVERY_S = 1.0


class PolicyUnavailableError(ControlError, RuntimeError):
    """A predict got no usable reply (timeout, lost connection, error or malformed reply). The connection is closed;
    the next predict reconnects. Control answers the robot with hold meanwhile."""


class RemotePolicyDriver:
    def __init__(
        self,
        url: str,
        layout: Layout,
        *,
        actions_per_chunk: int = 15,
        control_fps: float = 15.0,
        future_steps: int = 15,
        vision_predictor: str = "prediction",
        prediction: bool = True,
        defer_prediction: bool = False,
        wire_image_format: str = "raw",
        request_timeout_s: float = 3.0,
    ) -> None:
        if vision_predictor not in VISION_PREDICTORS:
            raise ValueError(f"vision_predictor must be one of {VISION_PREDICTORS}, got {vision_predictor!r}")
        if vision_predictor == "prediction" and not prediction:
            raise ValueError("vision_predictor=prediction needs the Stage 2 prediction rollout")
        if (
            int(actions_per_chunk) < 1
            or float(control_fps) <= 0
            or int(future_steps) < 1
            or float(request_timeout_s) <= 0
        ):
            raise ValueError("actions_per_chunk / control_fps / future_steps / request_timeout_s must be positive")
        self.layout, self.url, self.request_timeout_s = layout, url, float(request_timeout_s)
        self.horizon, self.control_fps, self.future_steps = (
            int(actions_per_chunk),
            float(control_fps),
            int(future_steps),
        )
        self._client, self.handshake = self._connect()
        self._retry_at = 0.0
        self._image_size = self.handshake.get("image_size")
        self._caps = frozenset(self.handshake["capabilities"])
        self.vision_predictor = vision_predictor
        self.prediction = bool(prediction) and bool(self._caps & PREDICTION_CAPS)
        self.defer_prediction = bool(defer_prediction)
        self._field_ids: np.ndarray | None = None
        self._missing_aux = False
        self._goal_id: str | None = None
        self._goal_text = ""
        self._clear_reason = ""
        self._primed = False
        self._last_step: int | None = None
        self._pending: dict[int, str] = {}
        self._lock = threading.Lock()
        self.capabilities = {
            **protocol.public_handshake(self.handshake),
            "signals": protocol.trigger_signals(
                self._caps, prediction=self.prediction, vision_predictor=vision_predictor
            ),
            "motion_dims": layout.motion_dims,
        }
        self.metadata = ServerMetadata(
            capabilities=(CAP_SET_GOAL, CAP_CLEAR_GOAL),
            model_kind="peraction",
            embodiment=layout.embodiment,
            cameras=tuple(c.name for c in layout.cameras),
            state_schema=layout.state_schema(),
            action_dim=layout.action_dim,
            action_schema=layout.action_schema(),
            control_mode="pose",
            obs_stride=1,
            num_history_groups=1,
            history_length=1,
            policy_action_horizon=self.horizon,
            expected_control_fps=self.control_fps,
            wire_image_format=str(wire_image_format or "raw"),
            camera_image_sizes={},
        )

    def set_goal(self, goal_id: str, goal) -> None:
        text = str(getattr(goal, "language", None) or "").strip()
        if not text:
            self.clear_goal(goal_id=goal_id, reason="empty_goal")
            return
        with self._lock:
            self._primed = self._primed and text == self._goal_text
            self._goal_id, self._goal_text, self._clear_reason = str(goal_id), text, ""
        logger.info("policy goal id=%s instruction=%r", goal_id, text)

    def clear_goal(self, goal_id: str | None = None, reason: str = "manual") -> None:
        del goal_id
        with self._lock:
            self._primed = self._primed and not self._goal_text
            self._goal_id, self._goal_text, self._clear_reason = None, "", str(reason or "manual")
        logger.info("policy goal cleared reason=%s", reason)

    def inject_event(self, event) -> Any:
        del event
        raise RuntimeError("PerAction takes no events; use set_goal")

    def _image(self, rgb: np.ndarray) -> np.ndarray:
        return rgb if self._image_size is None else protocol.fit_image(rgb, *self._image_size)

    def _obs(self, images: dict, instruction: str, state: list, tag: int) -> dict:
        obs: dict[str, Any] = {
            "type": protocol.MSG_OBS,
            "images": images,
            "instruction": instruction,
            "state": state,
            "count": self.horizon,
        }
        if self._caps:
            aux: dict[str, Any] = {"tag": tag, "prediction": self.prediction}
            if self.vision_predictor == "intent_decoder":
                aux["intent"] = True
            if self.prediction and self.defer_prediction:
                aux["defer_prediction"] = True
            obs["aux"] = aux
        return obs

    def warmup(self) -> None:
        blank = {c.policy_name: self._image(np.zeros(c.warmup_shape, dtype=np.uint8)) for c in self.layout.cameras}
        self._send({"type": protocol.MSG_RESET})
        for tag in (0, 1):
            self._send(self._obs(blank, "", [0.0] * self.layout.state_dim, tag))
            if self.prediction and self.defer_prediction:
                self._send(
                    {
                        "type": protocol.MSG_PREDICTION,
                        "tag": tag,
                        "actions": [[0.0] * self.layout.model_action_dim] * self.horizon,
                    }
                )
        self._send({"type": protocol.MSG_RESET})
        with self._lock:
            self._primed = False

    def commit_prediction(self, step: int, committed_actions: np.ndarray) -> None:
        if not (self.prediction and self.defer_prediction):
            return
        with self._lock:
            if self._client is None or step not in self._pending:
                return
            try:
                actions = self.layout.model_actions(committed_actions)
                deadline = time.monotonic() + self.request_timeout_s
                self._send({"type": protocol.MSG_PREDICTION, "tag": int(step), "actions": actions.tolist()}, deadline)
            except Exception as e:
                logger.warning("step %d: commit_prediction failed: %s: %s", step, type(e).__name__, e)
                self._pending.pop(step, None)

    def close(self) -> None:
        self._drop()

    def _connect(self, deadline: float | None = None):
        layout = self.layout

        def left():
            return None if deadline is None else self._left(deadline)

        client = (
            protocol.PolicyClient(self.url)
            if deadline is None
            else protocol.PolicyClient(self.url, open_timeout=self._left(deadline))
        )
        try:
            return client, protocol.check_handshake(
                client.handshake(left()),
                action_dim=layout.model_action_dim,
                state_dim=layout.state_dim,
                gripper_dims=layout.gripper_action,
                state_gripper_dims=layout.gripper_state,
                state_fields=[f[:2] for f in layout.state_fields],
                action_fields=[f[:2] for f in layout.model_action_fields],
                cameras=[c.policy_name for c in layout.cameras],
                control_fps=self.control_fps,
                future_steps=self.future_steps,
            )
        except Exception:
            client.close()
            raise

    @staticmethod
    def _left(deadline: float) -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("policy request deadline passed")
        return left

    def _drop(self) -> None:
        client, self._client = self._client, None
        self._retry_at = time.monotonic() + RECONNECT_EVERY_S
        self._pending.clear()
        with self._lock:
            self._primed = False
        if client is not None:
            try:
                client.close()
            except Exception:
                logger.exception("closing the policy connection failed")

    def _send(self, payload: dict, deadline: float | None = None) -> dict:
        return self._client.send(payload, None if deadline is None else self._left(deadline))

    def _goal_snapshot(self):
        with self._lock:
            text, goal_id, prime = self._goal_text, self._goal_id, not self._primed
            cleared = bool(self._clear_reason) and not text
            diag = {
                "has_goal": bool(text),
                "goal_language": text or None,
                "active_goal_id": goal_id,
                "goal_cleared": cleared,
                "clear_reason": self._clear_reason if cleared else "",
            }
            if cleared:
                self._clear_reason = ""
            return goal_id, text, prime, diag

    def _vision(self, step: int, **parts) -> dict:
        return {
            "step": step,
            "target_step": step + self.future_steps,
            **{k: {"features": v, "field_ids": self._field_ids} for k, v in parts.items()},
        }

    def _prediction(self, pred: dict) -> dict | None:
        step = int(pred["tag"])
        request_id = self._pending.pop(step, None)
        if request_id is None:
            return None
        out: dict = {"request_step": step, "request_id": request_id}
        if "state" in pred:
            state = np.asarray(pred["state"], dtype=np.float32)
            out["predicted_state"] = {"target_steps": [step + 1 + i for i in range(len(state))], "values": state}
        if "vision" in pred and self._field_ids is not None:
            out["vision" if self.vision_predictor == "prediction" else "vision_prediction"] = self._vision(
                step, pred=pred["vision"]
            )
        return out

    def _aux(self, step: int, ax: dict) -> dict:
        if "field_ids" in ax:
            self._field_ids = np.asarray(ax["field_ids"], dtype=np.int64)
        aux: dict = {}
        if "state" in ax:
            aux["realized_state"] = {"steps": [step], "values": np.asarray(ax["state"], dtype=np.float32)[None]}
        if self._field_ids is None:
            return aux
        parts = {k: ax[f"vision_{k}"] for k in ("realized", "intent") if f"vision_{k}" in ax}
        intent = parts.pop("intent", None)
        if intent is not None and self.vision_predictor == "intent_decoder":
            parts["pred"] = intent
        elif intent is not None:
            aux["vision_intent"] = self._vision(step, pred=intent)
        if parts:
            aux["vision"] = self._vision(step, **parts)
        return aux

    def _see_step(self, step: int) -> None:
        with self._lock:
            if self._last_step is not None and step < self._last_step:
                self._primed = False
            self._last_step = step

    def _reconnect(self, deadline: float) -> None:
        self._client, pong = self._connect(deadline)
        if (pong["capabilities"], pong.get("image_size")) != (
            self.handshake["capabilities"],
            self.handshake.get("image_size"),
        ):
            raise ConnectionError("policy server came back with other capabilities / image_size: restart control")
        logger.info("policy server reconnected")

    def _chunk_of(self, reply: dict) -> np.ndarray:
        raw = reply.get("actions")
        if not isinstance(raw, list) or len(raw) != self.horizon:
            raise RuntimeError(f"policy server must return {self.horizon} actions")
        chunk = np.asarray(raw, dtype=np.float32)
        if chunk.shape != (self.horizon, self.layout.model_action_dim) or not np.isfinite(chunk).all():
            raise RuntimeError(
                f"policy actions must be finite ({self.horizon}, {self.layout.model_action_dim}), got {chunk.shape}"
            )
        return chunk

    def _predict_one(self, request):
        if not request.history:
            raise ValueError("predict request has an empty history")
        frame = request.history[-1]
        step = int(frame.step)
        state = self.layout.as_state(frame.state)
        self._see_step(step)
        goal_id, text, prime, diag = self._goal_snapshot()
        images = frame.images or {}
        obs = self._obs(
            {c.policy_name: self._image(self.layout.camera_image(images, c)) for c in self.layout.cameras},
            text,
            self.layout.model_state(state).tolist(),
            step,
        )
        t0 = time.perf_counter()
        if self._client is None and time.monotonic() < self._retry_at:
            raise PolicyUnavailableError(
                f"policy request {request.request_id}: the policy server failed; reconnecting "
                f"within {RECONNECT_EVERY_S:g} s"
            )
        deadline = time.monotonic() + self.request_timeout_s
        try:
            if self._client is None:
                self._reconnect(deadline)
            if prime:
                self._send({"type": protocol.MSG_RESET}, deadline)
                self._pending.clear()
                with self._lock:
                    self._primed = self._goal_text == text
            reply = self._send(obs, deadline)
            elapsed = time.perf_counter() - t0
            chunk = self._chunk_of(reply)
            ax = reply.get("aux") or {}
            if self._caps and not ax and not self._missing_aux:
                self._missing_aux = True
                logger.warning(
                    "policy server declares %s but sent no aux: no predictions for the trigger", sorted(self._caps)
                )
            aux = self._aux(step, ax)
            prediction = self._prediction(reply["aux_prediction"]) if "aux_prediction" in reply else None
        except Exception as e:
            self._drop()
            raise PolicyUnavailableError(f"policy request {request.request_id} failed: {type(e).__name__}: {e}") from e
        if prediction is not None:
            aux["prediction"] = prediction
        if self.prediction:
            self._pending[step] = request.request_id
        clipped = self.layout.clip(chunk)[1]
        if clipped:
            logger.warning(
                "policy request %s: %d action values outside control.layout.limits, clipped",
                request.request_id,
                clipped,
            )
        actions = self.layout.wire_actions(chunk, state, dt=1.0 / self.control_fps)
        logger.info("[predict-timing] req=%s policy=%.1fms task=%r", request.request_id, elapsed * 1000.0, text)
        return ControlResponse(
            request_id=request.request_id,
            chunk=ActionChunk(
                actions=actions,
                start_step=step,
                metadata={"policy_action_horizon": self.horizon, "has_goal": bool(text), "active_goal_id": goal_id},
            ),
            server_timing={"total": elapsed, "policy": elapsed},
            diagnostics={"goal": diag, "progress": ax.get("progress"), "aux": aux, "clipped": clipped},
        )

    def predict(self, requests) -> list:
        return [self._predict_one(request) for request in requests]
