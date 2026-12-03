"""Structured logging: every line automatically carries ``trace_id / step / stage``, readable by people and machines.

Why it exists (instead of plain ``logging.basicConfig``):

1. **Correlatable**: the log filter takes the current trace from this module's thread context, so all the log lines
   of "a certain stage of a certain step" can be fetched with one grep / one filter.
2. **Two channels**: stdout is for the person watching the terminal (colored, aligned, milliseconds);
   ``<dir>/apexio.jsonl`` is for machines (one JSON object per line, crash-safe, splittable, can be read back). The
   two formats evolve independently.
3. **Zero dependencies**: only the standard library is used; color is switched off automatically on a non-tty or
   when ``NO_COLOR`` is set.

Each process writes ``$APEXIO_LOG_DIR/<app>.jsonl``; reading back with
``read_jsonl(directory, trace_id=..., step=...)`` merges the files of all processes: the "what exactly happened at
this step" of inspect / console relies on it.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Diagnostic context: the (trace_id, step, kind, stage) the current thread is processing; maintained by Tracer, read
# by TraceFilter.
_local = threading.local()


def set_trace(trace_id: str | None, step: int = -1, kind: str = "") -> None:
    _local.trace_id = trace_id
    _local.step = int(step)
    _local.kind = kind


def set_stage(stage: str) -> None:
    _local.stage = stage


def get_context() -> tuple[str | None, int, str, str]:
    """Return ``(trace_id, step, kind, stage)``; ``(None, -1, "", "")`` when there is no context."""
    return (
        getattr(_local, "trace_id", None),
        int(getattr(_local, "step", -1)),
        str(getattr(_local, "kind", "")),
        str(getattr(_local, "stage", "")),
    )


_RESERVED = set(
    "name msg args levelname levelno pathname filename module exc_info exc_text stack_info "
    "lineno funcName created msecs relativeCreated thread threadName processName process "
    "taskName getMessage message asctime".split()
)

_LEVEL_COLOR = {
    "DEBUG": "\x1b[38;5;245m",
    "INFO": "\x1b[38;5;39m",
    "WARNING": "\x1b[38;5;214m",
    "ERROR": "\x1b[38;5;203m",
    "CRITICAL": "\x1b[1;38;5;203m",
}
_DIM, _BOLD, _RESET = "\x1b[2m", "\x1b[1m", "\x1b[0m"
_CYAN, _MAGENTA, _GREY = "\x1b[38;5;80m", "\x1b[38;5;170m", "\x1b[38;5;245m"


def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("APEXIO_LOG_COLOR") == "1":
        return True
    stream = getattr(sys, "stdout", None)
    return bool(stream is not None and hasattr(stream, "isatty") and stream.isatty())


class TraceFilter(logging.Filter):
    """Inject the current trace context and the extra fields of this log line into the ``LogRecord``."""

    def filter(self, record: Any) -> bool:  # a LogRecord, plus the attributes set here
        trace_id, step, kind, stage = get_context()
        record.trace_id = getattr(record, "trace_id", None) or trace_id
        record.step = getattr(record, "step", None)
        if record.step is None:
            record.step = step
        record.kind = getattr(record, "kind", "") or kind
        record.stage = getattr(record, "stage", "") or stage
        record.extra = {
            k: v
            for k, v in record.__dict__.items()
            if k not in _RESERVED and k not in ("trace_id", "step", "kind", "stage", "extra")
        }
        return True


class HumanFormatter(logging.Formatter):
    """``HH:MM:SS.mmm LEVEL logger (trace step stage) message  key=val …``"""

    def __init__(self, *, color: bool | None = None) -> None:
        super().__init__()
        self.color = _use_color() if color is None else color

    def format(self, record: Any) -> str:  # a LogRecord with TraceFilter's attributes
        c = self.color
        ts = time.strftime("%H:%M:%S", time.localtime(record.created)) + f".{int(record.msecs):03d}"
        level = record.levelname
        lvl = f"{_LEVEL_COLOR.get(level, '')}{level:<7}{_RESET}" if c else f"{level:<7}"
        parts = [f"{_DIM}{ts}{_RESET}" if c else ts, lvl]
        parts.append(f"{_CYAN}{record.name}{_RESET}" if c else record.name)
        ctx = []
        if getattr(record, "trace_id", None):
            ctx.append(f"{_MAGENTA}trace={record.trace_id}{_RESET}" if c else f"trace={record.trace_id}")
        if getattr(record, "step", -1) is not None and getattr(record, "step", -1) >= 0:
            ctx.append(f"step={record.step}")
        if getattr(record, "stage", ""):
            ctx.append(f"{_MAGENTA}{record.stage}{_RESET}" if c else record.stage)
        if ctx:
            parts.append("(" + " ".join(ctx) + ")")
        msg = record.getMessage()
        if getattr(record, "extra", None):
            msg += "  " + " ".join(f"{k}={_short(v)}" for k, v in record.extra.items())
        parts.append(msg)
        line = " ".join(parts)
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        if record.stack_info:
            line += "\n" + self.formatStack(record.stack_info)
        return line


class JSONFormatter(logging.Formatter):
    """One JSON object per line (crash-safe; includes trace/step/stage and the exception)."""

    def format(self, record: Any) -> str:  # a LogRecord with TraceFilter's attributes
        obj: dict[str, Any] = {
            "ts": round(record.created, 6),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if getattr(record, "trace_id", None):
            obj["trace"] = record.trace_id
        if getattr(record, "step", -1) is not None and getattr(record, "step", -1) >= 0:
            obj["step"] = record.step
        if getattr(record, "kind", ""):
            obj["kind"] = record.kind
        if getattr(record, "stage", ""):
            obj["stage"] = record.stage
        for k, v in (getattr(record, "extra", None) or {}).items():
            obj.setdefault(k, v)  # nested structures are kept as is; default=str is the fallback for non-JSON types
        if record.exc_info:
            obj["exc"] = self.formatException(record.exc_info)
        return json.dumps(obj, ensure_ascii=False, default=str)


def _short(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    s = str(v)
    return s if len(s) <= 40 else s[:39] + "…"


def setup_logging(
    level: int | str = logging.INFO,
    *,
    json_path: str | os.PathLike | None = None,
    stdout: bool = True,
    color: bool | None = None,
    max_bytes: int = 64 * 1024 * 1024,
    backup_count: int = 4,
    quiet_loggers: Sequence[str] = ("websockets", "asyncio", "msgpack", "apexio.wire.robot.server"),
    force: bool = True,
) -> Path | None:
    """Set up the root logger. Idempotent: a repeated call replaces ``apexio``'s own handlers.

    Returns the absolute path of the JSON log file (``None`` when not enabled).
    """
    lvl = logging.getLevelName(level.upper()) if isinstance(level, str) else int(level)
    root = logging.getLogger()
    if force:
        # Same meaning as basicConfig(force=True): remove **all** root handlers, to avoid the classic pitfall of
        # "one log line repeated" (it would use the handlers left by a basicConfig elsewhere together with our own).
        for h in list(root.handlers):
            root.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
    root.setLevel(lvl)
    flt = TraceFilter()

    if stdout:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(HumanFormatter(color=color))
        h.addFilter(flt)
        h._apexio = True  # type: ignore[attr-defined]
        root.addHandler(h)

    out_path: Path | None = None
    if json_path is not None:
        out_path = Path(json_path)
        if out_path.parent and str(out_path.parent) not in ("", "."):
            out_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            out_path, maxBytes=int(max_bytes), backupCount=int(backup_count), encoding="utf-8"
        )
        fh.setFormatter(JSONFormatter())
        fh.addFilter(flt)
        fh._apexio = True  # type: ignore[attr-defined]
        root.addHandler(fh)

    if force:  # the filter is installed only once, to avoid adding it repeatedly
        root.filters = [f for f in root.filters if not isinstance(f, TraceFilter)]
        root.addFilter(flt)
        for name in quiet_loggers:
            logging.getLogger(name).setLevel(max(lvl, logging.WARNING))
    return out_path


def configure_from_env(
    *, default_dir: str | os.PathLike | None = None, app: str = "apexio", force: bool = True
) -> Path | None:
    """Set up logging from environment variables.

    * ``APEXIO_LOG_LEVEL``  -- level (INFO by default)
    * ``APEXIO_LOG_JSON``   -- ``0`` turns the JSON file off; ``1`` turns it on (placed in ``default_dir`` by default)
    * ``APEXIO_LOG_DIR``    -- directory of the JSON file (overrides ``default_dir``)
    * ``APEXIO_LOG_COLOR``  -- ``0/1`` forces color
    * ``APEXIO_LOG_STDOUT`` -- ``0`` writes to the file only
    """
    level = os.environ.get("APEXIO_LOG_LEVEL", "INFO")
    want_json = os.environ.get("APEXIO_LOG_JSON", "1") not in ("0", "false", "False", "")
    want_stdout = os.environ.get("APEXIO_LOG_STDOUT", "1") not in ("0", "false", "False", "")
    color_env = os.environ.get("APEXIO_LOG_COLOR")
    color = None if color_env is None else color_env == "1"
    json_path = None
    if want_json:
        d = os.environ.get("APEXIO_LOG_DIR") or default_dir
        if d:
            json_path = Path(d) / f"{app}.jsonl"
    out = setup_logging(level, json_path=json_path, stdout=want_stdout, color=color, force=force)
    install_excepthook()
    return out


def install_excepthook(logger: logging.Logger | None = None) -> None:
    """Uncaught exceptions of the main thread and of other threads all go into the log (otherwise an exception in a
    thread is only printed to stderr and does not reach the JSONL). Idempotent."""

    if getattr(sys.excepthook, "_apexio", False):
        return
    lg = logger or logging.getLogger("apexio.uncaught")
    prev, prev_thread = sys.excepthook, threading.excepthook

    def hook(exc_type, exc, tb):  # noqa: ANN001
        if issubclass(exc_type, KeyboardInterrupt):
            prev(exc_type, exc, tb)
            return
        lg.critical("uncaught exception", exc_info=(exc_type, exc, tb))

    def thread_hook(args):  # noqa: ANN001
        if issubclass(args.exc_type, SystemExit):
            prev_thread(args)
            return
        name = args.thread.name if args.thread is not None else "?"
        lg.critical(
            "uncaught exception in thread %s", name, exc_info=(args.exc_type, args.exc_value, args.exc_traceback)
        )

    hook._apexio = True  # type: ignore[attr-defined]
    sys.excepthook, threading.excepthook = hook, thread_hook


# --------------------------------------------------------------------------- #
# Reading back: the "what happened at this step" of inspect / console
# --------------------------------------------------------------------------- #


def read_jsonl(
    path: str | os.PathLike,
    *,
    trace_id: str | None = None,
    step: int | None = None,
    stage: str | None = None,
    level: str | None = None,
    limit: int = 500,
) -> list[dict]:
    """Read JSONL logs back, filtered by trace / step / stage / level.

    When ``path`` is a file only it is read; when it is a directory all ``*.jsonl*`` in it are read (one file per
    process, rotated backups included) and merged by ``ts``. Bad lines (a half line caused by a killed process) are
    simply skipped and do not affect the rest.
    """
    p = Path(path)
    files = sorted(p.glob("*.jsonl*")) if p.is_dir() else [p] if p.exists() else []
    out: list[dict] = []
    min_level = logging.getLevelName(level.upper()) if isinstance(level, str) and level else None
    for fp in files:
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{") or (trace_id is not None and trace_id not in line):
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if trace_id is not None and rec.get("trace") != trace_id:
                    continue
                if step is not None and rec.get("step") != step:
                    continue
                if stage is not None and rec.get("stage") != stage:
                    continue
                if min_level is not None and _level_no(rec.get("level")) < min_level:
                    continue
                out.append(rec)
    if len(files) > 1:
        out.sort(key=lambda r: r.get("ts", 0))
    return out[-limit:]


def _level_no(name: Any) -> int:
    return logging.getLevelName(str(name).upper()) if isinstance(logging.getLevelName(str(name).upper()), int) else 0
