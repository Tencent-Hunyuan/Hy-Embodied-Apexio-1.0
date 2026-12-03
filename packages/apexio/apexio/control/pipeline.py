"""ControlPipeline: Robot Protocol v2 front-end pipeline between the robot client, policy driver, lanes, and stream."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from apexio.control.frames import FrameLog, ImageTap
from apexio.control.goal_state import GoalLatch
from apexio.control.lanes import HoldLane, LaneMux, PartsLock, PolicyLane, PrepareLane
from apexio.control.outputs import PolicyOutputs
from apexio.control.policy_driver import PolicyUnavailableError
from apexio.routing import TaskRouter
from apexio.stream import ActionRecord, Event, ObsState, Stream
from apexio.stream.diagnostics import NULL_TRACER, Tracer
from apexio.wire.robot.protocol import (
    OP_CLEAR_GOAL,
    OP_INJECT_EVENT,
    OP_PREDICT,
    OP_SET_GOAL,
)

Handler = Callable[[str, dict], Any]
logger = logging.getLogger(__name__)


def parse_history(
    payload: Mapping[str, Any], state_dim: int | None = None
) -> tuple[list, tuple[int, ...], tuple[int, ...]]:
    frames = payload.get("history")
    if not frames:
        raise ValueError("predict request has an empty history")
    steps, stamps = [], []
    for i, f in enumerate(frames):
        if "step" not in f or "state" not in f:
            raise ValueError(f"history[{i}] is missing 'step' or 'state'")
        if state_dim is not None and np.size(f["state"]) != state_dim:
            raise ValueError(f"history[{i}] state dim {np.size(f['state'])} != expected {state_dim}")
        steps.append(int(f["step"]))
        stamps.append(int(f.get("timestamp_ns") or 0))
    if any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError(f"predict history: step must be strictly increasing, got {steps}")
    if any(b < a for a, b in zip(stamps, stamps[1:])):
        raise ValueError(f"predict history: timestamp_ns must be non-decreasing, got {stamps}")
    if min(stamps) <= 0:
        raise ValueError(f"predict history: timestamp_ns must be a real client timestamp (> 0), got {stamps}")
    return list(frames), tuple(steps), tuple(stamps)


def policy_history(stream, frames: Sequence) -> list:
    """Drop frames executed on the hold lane from policy history, always keeping the current frame."""
    if len(frames) <= 1 or not stream.has("obs.state"):
        return list(frames)
    ch = stream.channel("obs.state")

    def held(f):
        return getattr(getattr(ch.at(int(f["step"])), "value", None), "source", "") == "hold"

    return [f for f in frames[:-1] if not held(f)] + [frames[-1]]


def _action_record(out: Any, step: int, source: str, selected: str, epoch: int) -> ActionRecord:
    chunk = out.get("chunk") if isinstance(out, Mapping) else None
    raw_list = chunk.get("actions") or () if isinstance(chunk, Mapping) else ()
    actions = None
    if raw_list and isinstance(raw_list[0], Mapping) and raw_list[0].get("raw_action") is not None:
        actions = np.asarray([a["raw_action"] for a in raw_list], dtype=np.float32)
    return ActionRecord(
        source=source,
        selected=selected,
        start_step=int(chunk.get("start_step", step)) if isinstance(chunk, Mapping) else step,
        num_actions=len(raw_list),
        goal_epoch=epoch,
        actions=actions,
    )


class ControlPipeline:
    def __init__(
        self,
        stream: Stream,
        *,
        tracer: Tracer | None = None,
        image_tap: bool = True,
        authority: Any | None = None,
        task_mode: str = "passthrough",
        start_poses: dict | None = None,
        hold_without_goal: bool = False,
        active_parts: dict | None = None,
        end_poses: dict | None = None,
        base_pose: str = "",
        on_action_committed: Callable[[int, np.ndarray], None] | None = None,
    ) -> None:
        self.stream = stream
        self.image_tap = ImageTap(stream) if image_tap else None
        self.frames = FrameLog(stream, self.image_tap)
        self.outputs = PolicyOutputs(stream)
        self.tracer = tracer or NULL_TRACER
        self.goal = GoalLatch()
        self.start_poses = dict(start_poses or {})
        self.end_poses = dict(end_poses or {})
        self.hold_without_goal = bool(hold_without_goal)
        self.parts = PartsLock(stream, active_parts)
        self.base_pose = base_pose
        self.preparation: PrepareLane | None = None
        self._on_action_committed = on_action_committed
        self.task_router = TaskRouter(task_mode="event" if self.start_poses else task_mode, issuer="client")
        self.mux = LaneMux(stream, {"policy": PolicyLane(stream)}, authority=authority)
        self._handler: Handler | None = None
        self._lock = threading.RLock()
        self.control_lock = threading.RLock()
        self._frames_lock = threading.Lock()
        self._session_resets = 0
        self._policy_failures = 0
        self._clipped = 0
        self.session_id = time.time_ns()
        self.stream.put("meta.session", 0, {"id": self.session_id})

    def configure(self, metadata: Any, *, state_fields: Any | None = None) -> None:
        needs_codec = bool(self.start_poses or self.end_poses or self.hold_without_goal or self.parts.active_parts)
        if not state_fields and needs_codec:
            raise ValueError(
                "start / end poses / hold_without_goal / active_parts require state_fields and an absolute action codec"
            )
        if not state_fields:
            logger.warning("no state_fields: hold lane disabled")
            return
        from apexio.control.action_codec import ActionCodec

        try:
            codec = ActionCodec.from_schemas(
                state_fields, metadata.action_schema, horizon=int(metadata.policy_action_horizon)
            )
        except (ValueError, KeyError, TypeError) as e:
            # hold and estop select the hold lane: without it they are refused while the policy keeps driving
            raise ValueError(f"state_fields do not give a hold lane (hold / estop need it): {e}") from e
        self.preparation = PrepareLane(
            self.stream, codec, getattr(metadata, "expected_control_fps", 15) or 15, self.start_poses, self.end_poses
        )
        self.mux.register(self.preparation)
        self.mux.register(HoldLane(self.stream, codec, follow=(self.base_pose,) if self.base_pose else ()))
        logger.info("hold lane ready: action_dim=%d", codec.action_dim)

    def wrap_transport_handler(self, handler: Handler) -> Handler:
        self._handler = handler

        def dispatch(op: str, payload: dict) -> Any:
            if op == OP_PREDICT:
                return self._predict(payload)
            if op == OP_INJECT_EVENT and self.start_poses and payload.get("direct_goal"):
                self._route_client_goal({"goal": {"language": payload.get("utterance")}})
                return {
                    "has_action": False,
                    "goal_latched": False,
                    "response_text": "Task queued for cognition_sys2 skill selection",
                }
            if op == OP_SET_GOAL and self.start_poses and (payload.get("goal") or {}).get("target_state") is not None:
                raise ValueError(
                    "initial-pose skills require cognition_sys2 skill selection, not a raw target_state goal"
                )
            if op == OP_SET_GOAL and self.task_router.task_mode == "event":
                return self._route_client_goal(payload)
            return self.dispatch_rpc(op, payload, issuer="client")

        return dispatch

    def _route_client_goal(self, payload: Mapping[str, Any]) -> dict:
        goal = payload.get("goal") or {}
        text = goal.get("language") if isinstance(goal, Mapping) else None
        r = self.task_router.route(text, self._head_step(), source="client.set_goal")
        if r.via == "control.command":
            return self.dispatch_rpc(
                OP_CLEAR_GOAL, {"goal_id": self.goal.goal_id, "reason": "client:empty_task"}, issuer="client"
            )
        assert isinstance(r.item, Event)
        self.stream.put("system.event", r.item.step, r.item)
        return {"ok": True, "routed": "evt", "event_id": r.item.id}

    def dispatch_rpc(self, op: str, payload: dict, *, issuer: str, cmd_id: str = "") -> Any:
        if self._handler is None:
            raise RuntimeError("ControlPipeline.wrap_transport_handler() has not been called")
        with self._lock:
            if op == OP_SET_GOAL and not str((payload.get("goal") or {}).get("language") or "").strip():
                op, payload = OP_CLEAR_GOAL, {"goal_id": self.goal.goal_id, "reason": "empty_goal"}
            stale = payload.get("goal_id")
            if op == OP_CLEAR_GOAL and stale is not None and str(stale) != str(self.goal.goal_id):
                return {"goal_cleared": False, "goal_id": stale, "reason": "not the current goal"}
            previous_epoch = self.goal.epoch
            result = self._handler(op, payload)
            if isinstance(result, Mapping) and (result.get("ok") is False or result.get("error")):
                raise RuntimeError(str(result.get("error") or "backend rejected operation"))
            self._mirror_goal(op, payload, result, issuer, cmd_id)
            with self.control_lock:
                if (
                    self.goal.epoch != previous_epoch
                    and self.mux.source == "prepare"
                    and self.mux.current.cmd_id != cmd_id
                ):
                    self.mux.select("hold", issuer=self.mux.issuer, reason="goal changed during preparation")
            return result

    def _head_step(self) -> int:
        return self.stream.head_step() or 0

    def _mirror_goal(self, op: str, payload: Mapping[str, Any], result: Any, issuer: str, cmd_id: str = "") -> None:
        step = self._head_step()
        if op == OP_SET_GOAL:
            goal = payload.get("goal") or {}
            text = goal.get("language") if isinstance(goal, Mapping) else None
            self.goal.set(
                str(text or ""),
                str(payload["goal_id"]) if payload.get("goal_id") else None,
                step=step,
                issuer=issuer,
                cmd_id=cmd_id,
            )
            self.goal.publish(self.stream)
        elif op == OP_CLEAR_GOAL:
            self.goal.clear(step=step, issuer=issuer, cmd_id=cmd_id)
            self.goal.publish(self.stream)
        elif op == OP_INJECT_EVENT:
            latched = bool(result.get("goal_latched")) if isinstance(result, Mapping) else False
            if latched:
                self.goal.set(str(payload.get("utterance") or ""), step=step, issuer=issuer, cmd_id=cmd_id)
                self.goal.publish(self.stream)

    def _record_frames(
        self, payload: Mapping[str, Any], frames: list, steps: tuple, stamps: tuple, timestamp_ns: int
    ) -> dict:
        head = steps[-1]
        with self._frames_lock:
            if self.frames.went_back(head):
                logger.warning(
                    "client step went back %d -> %d: new session, real-time channels reset", self.frames.last, head
                )
                self._reset_session(head, timestamp_ns)
                self.frames.clear()
            return self.frames.record(
                frames, steps, stamps, request_id=str(payload.get("request_id") or ""), timestamp_ns=timestamp_ns
            )

    def _hold_lane(self) -> HoldLane | None:
        lane = self.mux.lanes.get("hold")
        return lane if isinstance(lane, HoldLane) else None

    def _reset_session(self, head: int, timestamp_ns: int) -> None:
        self._session_resets += 1
        self.session_id = time.time_ns()
        self.stream.reset_session()
        self.stream.put("meta.session", head, {"id": self.session_id}, timestamp_ns=timestamp_ns)
        with self._lock:
            self.outputs.clear()
            self.goal.epoch += 1
            self.goal.changed_step = head
            self.goal.publish(self.stream)
            with self.control_lock:
                if self.mux.source == "prepare":
                    self.mux.select("hold", issuer=self.mux.issuer, reason="client session reset")
                hold = self._hold_lane()
                if hold is not None:
                    hold.latched = None

    def health(self) -> dict:
        return {
            "session_resets": self._session_resets,
            "fut_unmatched": self.outputs.unmatched,
            "frame_conflicts": self.frames.conflicts,
            "mux_fallbacks": self.mux.fallbacks,
            "policy_failures": self._policy_failures,
            "actions_clipped": self._clipped,
            "image_drops": self.image_tap.dropped if self.image_tap is not None else 0,
        }

    def _predict(self, payload: dict) -> Any:
        with self.tracer.trace("infer") as h:
            with h.span("wire.parse"):
                hold = self._hold_lane()
                frames, steps, stamps = parse_history(payload, hold.codec.state_dim if hold else None)
            t_recv = time.time_ns()
            step = steps[-1]
            h.bind_step(step)
            with h.span("obs.put"):
                h.note(**self._record_frames(payload, frames, steps, stamps, t_recv))
                self.stream.put(
                    "obs.state",
                    step,
                    ObsState(
                        state=np.asarray(frames[-1]["state"], dtype=np.float32),
                        source=self.mux.source,
                        client_timestamp_ns=stamps[-1],
                    ),
                    timestamp_ns=t_recv,
                )
            t_wait = time.time_ns()
            with self._lock:
                h.mark("lock.wait", t0_ns=t_wait)
                epoch, goal_id, goal_text = self.goal.epoch, self.goal.goal_id, self.goal.text
                h.note(goal_id=goal_id, goal_epoch=epoch, n_frames=len(frames))
                sent = dict(payload)
                sent["request_id"] = f"{self.session_id}:{payload.get('request_id', '')}"
                self.outputs.remember(step, epoch, goal_id, sent["request_id"])
                sent["history"] = policy_history(self.stream, frames)
                h.note(history_in=len(frames), history_to_policy=len(sent["history"]))
                failure = None
                try:
                    with h.span("policy.infer"):
                        t_inf = time.time_ns()
                        response = self._handler(OP_PREDICT, sent)  # type: ignore[misc]
                        t_inf1 = time.time_ns()
                except PolicyUnavailableError as e:
                    failure = e
            if failure is not None:
                return self._hold_reply(payload, step, epoch, failure, h)
            if not isinstance(response, dict):
                raise TypeError(f"policy predict returned {type(response).__name__}, expected dict")
            response["request_id"] = payload.get("request_id", "")
            diag = response.get("diagnostics") or {}
            self._clipped += int(diag.get("clipped") or 0)
            aux = diag.pop("aux", None) or {}
            prediction = aux.pop("prediction", None)
            with h.span("policy.write", goal_epoch=epoch):
                if prediction is not None:
                    with self._lock:
                        self.outputs.prediction(
                            prediction,
                            session_id=self.session_id,
                            after_reset=bool(self._session_resets),
                            timestamp_ns=t_inf1,
                        )
                self.outputs.write(step, epoch, goal_id, response, diag, aux, (t_inf1 - t_inf) / 1e6, t_inf1)
            t0 = time.time_ns()
            with self.control_lock:
                out, source, selected = self._sample(step, epoch, goal_id, goal_text)
            if source != "policy":
                out = {**out, "request_id": payload.get("request_id", ""), "diagnostics": diag}
            out = {
                **out,
                "server_timing": {
                    **(out.get("server_timing") or {}),
                    "recv_ns": t_recv,
                    "policy_ns": t_inf,
                    "policy_done_ns": t_inf1,
                },
            }
            sent_rec = _action_record(out, step, source, selected, epoch)
            self.stream.put("control.action", step, sent_rec)
            if self._on_action_committed is not None and sent_rec.actions is not None:
                self._on_action_committed(step, sent_rec.actions)
            h.mark("lane.sample", t0_ns=t0, source=source, fallback=source != selected)
            return out

    def _sample(self, step: int, epoch: int, goal_id: str | None, goal_text: str | None) -> tuple:
        out, source, selected = self.mux.sample_with_source(step)
        hold = self._hold_lane()
        if self.hold_without_goal and source == "policy" and goal_id is None:
            sampled, source = self.mux.lanes["hold"].sample(step), "hold"
            if sampled is None:
                raise RuntimeError(f"no goal and no hold chunk for step {step}")
            out = sampled
        if source == "policy" and self.parts.active_parts.get(goal_text) and hold is not None:
            out = self.parts.apply(out, hold.codec, step, epoch, goal_text)
        if source != "hold" and hold is not None:
            hold.latched = None
        return out, source, selected

    def _hold_reply(self, payload: Mapping[str, Any], step: int, epoch: int, err: Exception, h) -> dict:
        self._policy_failures += 1
        t0 = time.time_ns()
        with self.control_lock:
            hold = self.mux.lanes.get("hold")
            out, selected = hold.sample(step) if hold is not None else None, self.mux.source
        if out is None:
            raise err
        logger.warning("step %d: %s: answering with hold", step, err)
        chunk = out["chunk"]
        self.stream.put(
            "control.action",
            step,
            ActionRecord(
                source="hold",
                selected=selected,
                start_step=int(chunk.get("start_step", step)),
                num_actions=len(chunk.get("actions") or ()),
                goal_epoch=epoch,
            ),
        )
        h.mark("lane.sample", t0_ns=t0, source="hold", fallback=selected != "hold")
        return {**out, "request_id": payload.get("request_id", ""), "diagnostics": {"policy_error": str(err)}}

    def close(self) -> None:
        if self.image_tap is not None:
            self.image_tap.close()
