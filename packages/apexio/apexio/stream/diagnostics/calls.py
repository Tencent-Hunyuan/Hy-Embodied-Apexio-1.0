"""Model call journal: every cognition_sys2 / gate request and response, for experiment review.

Enabled by ``APEXIO_CALL_RECORD_DIR``: one line per call in
``<dir>/<role>_calls.jsonl`` with the full request, raw output, finish reason, usage, latency and error.
Inline images / audio are written once to ``<dir>/media/<sha1>.<ext>`` and referenced by file name, so the
reference images repeated in every cognition_sys2 call are stored once.
"""

import base64
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

_lock = threading.Lock()


def _externalize(part, media):
    kind = part.get("type")
    url = (
        (part.get("image_url") or {}).get("url")
        if kind == "image_url"
        else (part.get("input_audio") or {}).get("data")
        if kind == "input_audio"
        else None
    )
    if not url or not url.startswith("data:"):
        return part
    head, _, data = url.partition(",")
    blob = base64.b64decode(data)
    name = f"{hashlib.sha1(blob).hexdigest()[:16]}.{head[5:].split(';')[0].split('/')[-1] or 'bin'}"
    if not (media / name).exists():
        (media / name).write_bytes(blob)
    return {"type": kind, "file": f"media/{name}"}


def record_call(role, request, *, started, output=None, finish=None, usage=None, error=None):
    """Append one call; never raises (a full disk must not stop the robot loop)."""
    root = os.environ.get("APEXIO_CALL_RECORD_DIR")
    if not root:
        return
    try:
        path, latency = Path(root), time.time() - started
        media = path / "media"
        media.mkdir(parents=True, exist_ok=True)
        messages = [
            {
                **m,
                "content": m["content"]
                if isinstance(m["content"], str)
                else [_externalize(p, media) for p in m["content"]],
            }
            for m in request.get("messages", [])
        ]
        row = {
            "exp_id": os.environ.get("APEXIO_EXPERIMENT_ID"),
            "role": role,
            "ts": round(started, 3),
            "latency_s": round(latency, 3),
            "request": {**{k: v for k, v in request.items() if k != "messages"}, "messages": messages},
            "output": output,
            "finish_reason": finish,
            "usage": usage.model_dump() if hasattr(usage, "model_dump") else usage,
            "error": error,
        }
        line = json.dumps(row, ensure_ascii=False, default=str)
        with _lock, (path / f"{role}_calls.jsonl").open("a") as f:
            f.write(line + "\n")
    except Exception:
        logging.exception("call journal failed")
