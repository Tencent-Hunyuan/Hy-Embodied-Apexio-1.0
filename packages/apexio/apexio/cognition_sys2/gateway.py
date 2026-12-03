"""Cognition-Sys2 gateway: an external Cognition-Sys2 decides the wakes (docs/protocols/cognition_sys2_gateway.md).

``GatewayDecider`` is the session's decider and hosts the robot-side WebSocket gateway: each call opens one wake, sends
it to the connection holding the lease and blocks until that client's ``decide``, a cancellation, or the decision
timeout. Supervision (task state, holds, arrival, stale drops) stays in ``CognitionSys2Supervisor``; it reports what
became of a decision through ``settle`` and asks for an early stop through ``cancel``. ``ShadowDecider`` lets the
oneshot decider drive while the gateway decides the same wakes for the record only.
"""

from __future__ import annotations

import base64
import hmac
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from apexio.cognition_sys2.decider import SYSTEM_PROMPT, parse_decision
from apexio.errors import GatewayError
from apexio.routing import TaskRouter, is_clear
from apexio.stream import Command
from apexio.stream.snapshot import latest_images, latest_value

logger = logging.getLogger(__name__)

VERSION = 1
HELLO_TIMEOUT_S = 5.0
SETTLE_TIMEOUT_S = 10.0

TOOL_RULES = """How you answer here
- Every wake message carries a wake_id, the JSON context described above and the camera images. Answer each wake by calling apexio_decide exactly once with the decision fields (action, skill, task, message, review_after_s); "continue" is a decision too.
- Before deciding you may look again: apexio_status for the task, sub-task and control state, apexio_observe for the latest camera frames.
- apexio_decide answers applied, dropped (the state changed while you decided), failed (refused while applying; the robot looks again shortly) or shadow (recorded only). A rejected decide keeps the wake open: correct it and decide again.
- Never decide without a wake. Never invent skills. A wake_cancelled note means that wake is closed; wait for the next one."""


def build_gateway_prompt(notes: str = "") -> str:
    """The external Cognition-Sys2's instructions: the cognition_sys2 protocol without its JSON output format, then the
    tool rules."""
    protocol = SYSTEM_PROMPT.split("\n\nOutput one JSON object", 1)[0]
    return protocol + ("\n\n" + notes.strip() if notes and notes.strip() else "") + "\n\n" + TOOL_RULES


class DecisionTimeoutError(GatewayError):
    """No decision within ``decision_timeout_s`` (also: no client held the lease)."""


class WakeCancelledError(GatewayError):
    """The wake was cancelled before a decision arrived."""


class DecisionAuditLedger:
    """Append-only audit trail: ``ledger.jsonl`` plus each wake's frames as ``wakes/<wake_id>/<n>.jpg``."""

    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, kind, **fields):
        line = json.dumps({"timestamp_ns": time.time_ns(), "kind": kind, **fields}, ensure_ascii=False, default=str)
        with self._lock, open(os.path.join(self.path, "ledger.jsonl"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def record_wake(self, wake_id, context, pictures):
        folder = os.path.join(self.path, "wakes", wake_id)
        parts: list[dict] = []
        os.makedirs(folder, exist_ok=True)
        for part in pictures:
            url = (part.get("image_url") or {}).get("url", "")
            if part.get("type") == "image_url" and url.startswith("data:image/jpeg;base64,"):
                name = f"{len(parts)}.jpg"
                with open(os.path.join(folder, name), "wb") as f:
                    f.write(base64.b64decode(url.split(",", 1)[1]))
                parts.append({"image": name})
            else:
                parts.append(
                    {k: v for k, v in part.items() if k != "input_audio"}
                    if part.get("type") != "input_audio"
                    else {"type": "input_audio"}
                )
        self.write("wake", wake_id=wake_id, context=context, pictures=parts)


class _Wake:
    def __init__(self, wake_id, context, pictures):
        self.id, self.context, self.pictures = wake_id, context, pictures
        self.decision = None
        self.cancelled = None
        self.result = None
        self.settled = threading.Event()

    def message(self, redelivery=False):
        return {
            "op": "wake",
            "wake_id": self.id,
            "t_ns": time.time_ns(),
            "redelivery": redelivery,
            "context": self.context,
            "pictures": self.pictures,
        }


class _Holder:
    def __init__(self, conn, client_id):
        self.conn, self.client_id, self.lease_id = conn, client_id, uuid.uuid4().hex
        self._lock = threading.Lock()

    def send(self, obj):
        with self._lock:
            self.conn.send(json.dumps(obj, ensure_ascii=False))


class _DecisionRefusedError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class GatewayDecider:
    def __init__(
        self,
        stream,
        *,
        token=None,
        host="127.0.0.1",
        port=9300,
        prompt_text="",
        decision_timeout_s=60.0,
        on_lease_loss="continue",
        ledger=None,
        shadow=False,
    ):
        if on_lease_loss not in ("continue", "hold"):
            raise ValueError("on_lease_loss must be continue or hold")
        self.stream, self.token, self.host, self.port = stream, str(token or ""), host, int(port)
        self.prompt, self.decision_timeout_s = prompt_text or build_gateway_prompt(), float(decision_timeout_s)
        self.on_lease_loss, self.ledger, self.shadow = on_lease_loss, ledger, shadow
        self.session = None
        self.holder = None
        self.open = None
        self.returned = None
        self.results: OrderedDict = OrderedDict()
        self.timeouts = self.leases = 0
        self._cv = threading.Condition()
        self._server = self._thread = None

    def bind(self, session):
        self.session = session
        return self

    def start(self):
        self._server = serve(
            self._handler, self.host, self.port, ping_interval=5, ping_timeout=10, max_size=None, compression=None
        )
        self.port = self._server.socket.getsockname()[1]
        self._thread = threading.Thread(target=self._server.serve_forever, name="cognition_sys2-gateway", daemon=True)
        self._thread.start()
        logger.info(
            "Cognition-Sys2 gateway on ws://%s:%d (%s)", self.host, self.port, "shadow" if self.shadow else "external"
        )
        return self

    def close(self):
        with self._cv:
            self._cancel("shutdown")
        if self._server is not None:
            self._server.shutdown()
            if self._thread is not None:
                self._thread.join(timeout=3)
            self._server = None

    def _handler(self, conn):
        holder = None
        try:
            holder = self._hello(conn)
            if holder is None:
                return
            for raw in conn:
                try:
                    msg = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if isinstance(msg, dict) and msg.get("op") in ("decide", "status", "observe", "instruct"):
                    holder.send(self._request(holder, msg))
        except ConnectionClosed:
            pass
        except Exception:
            logger.exception("Cognition-Sys2 gateway connection failed")
        finally:
            if holder is not None:
                self._release(holder)

    def _hello(self, conn):
        def refuse(code, message):
            conn.send(json.dumps({"op": "error", "code": code, "message": message}))
            conn.close()

        try:
            msg = json.loads(conn.recv(timeout=HELLO_TIMEOUT_S))
        except (TimeoutError, TypeError, ValueError):
            return refuse("bad_hello", "the first message must be a hello")
        if not isinstance(msg, dict) or msg.get("op") != "hello":
            return refuse("bad_hello", "the first message must be a hello")
        if self.token and not hmac.compare_digest(str(msg.get("token") or ""), self.token):
            return refuse("unauthorized", "wrong token")
        if msg.get("version") != VERSION:
            return refuse("version", f"gateway version {VERSION}")
        with self._cv:
            if self.holder is not None:
                return refuse("busy", f"the lease is held by {self.holder.client_id}")
            holder = self.holder = _Holder(conn, str(msg.get("client_id") or "client"))
            self.leases += 1
            try:
                holder.send(
                    {
                        "op": "welcome",
                        "version": VERSION,
                        "lease_id": holder.lease_id,
                        "mode": "shadow" if self.shadow else "external",
                        "prompt": self.prompt,
                        "status": self.status(),
                    }
                )
                if self.open is not None and self.open.decision is None:
                    holder.send(self.open.message(redelivery=True))
            except Exception:
                self.holder = None
                raise
        self._log("lease", client_id=holder.client_id, lease_id=holder.lease_id, state="acquired")
        return holder

    def _release(self, holder: _Holder) -> None:
        with self._cv:
            if self.holder is not holder:
                return
            self.holder = None
        self._log("lease", client_id=holder.client_id, lease_id=holder.lease_id, state="lost")
        if self.on_lease_loss == "hold" and not self.shadow:
            self._hold_on_loss()

    def _hold_on_loss(self):
        task, lane = getattr(self.session, "task", None), latest_value(self.stream, "control.lane")
        if task is None or task.status != "active" or getattr(lane, "source", None) != "policy":
            return
        step = self.stream.head_step() or 0
        try:
            self.stream.put(
                "control.command",
                step,
                Command(uuid.uuid4().hex, "cognition_sys2", "hold", {}, based_on_step=step, ttl_s=5),
            )
        except Exception:
            logger.exception("Cognition-Sys2 gateway: hold on lease loss failed")

    def _request(self, _holder, msg):
        rid, op = msg.get("id"), msg["op"]
        try:
            if op == "decide":
                result = self._decide(msg.get("wake_id"), msg.get("decision"))
            elif op == "status":
                result = self.status()
            elif op == "observe":
                result = self.observe(msg.get("cams"))
            else:
                result = self.instruct(msg.get("text"))
            return {"op": "reply", "id": rid, "ok": True, "result": result}
        except _DecisionRefusedError as exc:
            return {"op": "reply", "id": rid, "ok": False, "error": {"code": exc.code, "message": exc.message}}
        except Exception as exc:
            logger.exception("Cognition-Sys2 gateway %s failed", op)
            return {"op": "reply", "id": rid, "ok": False, "error": {"code": "internal", "message": repr(exc)}}

    def _decide(self, wake_id, raw):
        with self._cv:
            if wake_id in self.results:
                return {**self.results[wake_id], "duplicate": True}
            wake = self.open if self.open is not None and self.open.id == wake_id else None
            if wake is None and self.returned is not None and self.returned.id == wake_id:
                wake = self.returned
            if wake is None:
                raise _DecisionRefusedError("no_such_wake", f"{wake_id!r} is not the open wake")
            if wake.decision is None:
                try:
                    decision = parse_decision(json.dumps(raw))
                except (TypeError, ValueError) as exc:
                    raise _DecisionRefusedError("invalid_decision", str(exc)) from None
                why = self.session.precheck(decision, wake.context["event"]["kind"]) if self.session else None
                if why:
                    self._log("decision", wake_id=wake.id, decision=asdict(decision), status="rejected", detail=why)
                    raise _DecisionRefusedError("rejected", why)
                wake.decision = decision
                if self.shadow:
                    self._close(
                        wake, {"status": "shadow", "detail": "recorded, not executed", "decision": asdict(decision)}
                    )
                self._cv.notify_all()
        if not wake.settled.wait(SETTLE_TIMEOUT_S):
            raise _DecisionRefusedError("unknown", "no outcome yet; ask again with the same wake_id")
        return wake.result

    def status(self):
        view = self.session.view() if self.session else {}
        view.pop("recent", None)
        return {
            "mode": "shadow" if self.shadow else "external",
            "session_id": (latest_value(self.stream, "meta.session") or {}).get("id"),
            "open_wake_id": self.open.id if self.open is not None else None,
            **view,
        }

    def observe(self, cams=None):
        parts = latest_images(self.stream)
        if cams:
            wanted = {f"Camera {c}" for c in cams}
            pairs = [parts[i : i + 2] for i in range(0, len(parts), 2)]
            parts = [p for pair in pairs if pair[0]["text"].split(",")[0] in wanted for p in pair]
        return {"t_ns": time.time_ns(), "parts": parts}

    def instruct(self, text):
        if not isinstance(text, str) or not text.strip() or is_clear(text):
            raise _DecisionRefusedError(
                "invalid_text", "an instruction needs text (clearing a goal stays with the console)"
            )
        step = self.stream.head_step() or 0
        event = TaskRouter(task_mode="event").route(text.strip(), step).item
        self.stream.put("system.event", step, event)
        self._log("instruct", event_id=event.id, text=text.strip())
        return {"event_id": event.id}

    def __call__(self, context, pictures, wake_id=None):
        wake = _Wake(wake_id or uuid.uuid4().hex, context, pictures)
        if self.ledger is not None:
            self.ledger.record_wake(wake.id, context, pictures)
        deadline = time.monotonic() + self.decision_timeout_s
        with self._cv:
            self._cancel("superseded")
            self.open = wake
            self._send(wake.message())
            while wake.decision is None and wake.cancelled is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    self.timeouts += 1
                    self._cancel("timeout")
                    raise DecisionTimeoutError(f"no decision within {self.decision_timeout_s:g} s")
                self._cv.wait(left)
            if wake.cancelled is not None:
                raise WakeCancelledError(wake.cancelled)
            if self.open is wake:
                self.open = None
            if not self.shadow:
                self.returned = wake
            return wake.decision

    def settle(self, status, decision=None, detail=""):
        with self._cv:
            wake, self.returned = self.returned, None
            if wake is not None:
                self._close(
                    wake,
                    {
                        "status": status,
                        "detail": detail,
                        "decision": asdict(decision) if decision is not None else None,
                    },
                )

    def cancel(self):
        with self._cv:
            self._cancel("state_changed")

    def _cancel(self, reason):
        wake = self.open
        if wake is None or wake.decision is not None:
            return
        wake.cancelled, self.open = reason, None
        self._send({"op": "wake_cancelled", "wake_id": wake.id, "reason": reason})
        self._log("cancel", wake_id=wake.id, reason=reason)
        self._cv.notify_all()

    def _close(self, wake, result):
        wake.result = result
        self.results[wake.id] = result
        while len(self.results) > 64:
            self.results.popitem(last=False)
        if self.open is wake:
            self.open = None
        wake.settled.set()
        self._log("decision", wake_id=wake.id, **result)

    def _send(self, obj):
        holder = self.holder
        if holder is None:
            return
        try:
            holder.send(obj)
        except Exception:
            logger.warning("Cognition-Sys2 gateway: send to %s failed", holder.client_id)

    def _log(self, kind, **fields):
        if self.ledger is not None:
            self.ledger.write(kind, **fields)


class ShadowDecider:
    """``primary`` (the oneshot decider) decides; ``external`` gets the same wake, decides for the record only."""

    def __init__(self, primary, external):
        self.primary, self.external = primary, external
        self.wake_id = None

    def __call__(self, context, pictures):
        self.wake_id = wake_id = uuid.uuid4().hex
        threading.Thread(
            target=self._ask, args=(context, pictures, wake_id), name="cognition_sys2-shadow", daemon=True
        ).start()
        return self.primary(context, pictures)

    def _ask(self, context, pictures, wake_id):
        try:
            self.external(context, pictures, wake_id=wake_id)
        except (DecisionTimeoutError, WakeCancelledError):
            pass
        except Exception:
            logger.exception("shadow Cognition-Sys2 failed")

    def settle(self, status, decision=None, detail=""):
        self.external._log(
            "oneshot",
            wake_id=self.wake_id,
            status=status,
            detail=detail,
            decision=asdict(decision) if decision is not None else None,
        )
