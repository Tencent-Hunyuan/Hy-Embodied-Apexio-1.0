"""The apexio diagnostics layer: instrumentation (tracer) + structured logging (log) + timeline view (timeline).

The three parts each cover one piece and together answer "where is the bug of each stage":

* :mod:`tracer`   -- one line ``with tracer.span("stage"):`` gives the duration, step, status and exception of that
  stage; **can be switched off, zero dependencies, swallows no exceptions**. The result is written as a
  ``TraceRecord`` into the ``diagnostics.trace`` channel.
* :mod:`log`      -- standard-library logging + trace context filtering: all log lines within the same trace
  automatically carry ``trace_id / step / stage`` and can be fetched back in one go; JSONL is written as well, for
  machines.
* :mod:`timeline` -- folds ``TraceRecord`` into "continuously advancing time + step composite line + per-stage
  latency swimlanes + anomaly location", rendered in the terminal for ``apexio inspect``.

Typical usage::

    from apexio.stream.diagnostics import build_tracer, setup_logging

    setup_logging("INFO", json_path="logs/apexio.jsonl")
    tracer = build_tracer(stream)

    with tracer.trace("infer", step=step):
        with tracer.span("policy.infer"):
            ...
"""

from apexio.stream.diagnostics.health import PROCESS_STARTED_NS, HealthReporter, publish_run
from apexio.stream.diagnostics.log import configure_from_env, read_jsonl, setup_logging
from apexio.stream.diagnostics.timeline import (
    build_timeline,
    find_trace,
    read_traces,
    render_ansi,
    render_json,
    render_text,
    timeline_from_stream,
)
from apexio.stream.diagnostics.tracer import NULL_TRACER, Tracer, build_tracer

__all__ = [
    "HealthReporter",
    "NULL_TRACER",
    "PROCESS_STARTED_NS",
    "Tracer",
    "build_timeline",
    "build_tracer",
    "configure_from_env",
    "find_trace",
    "publish_run",
    "read_jsonl",
    "read_traces",
    "render_ansi",
    "render_json",
    "render_text",
    "setup_logging",
    "timeline_from_stream",
]
