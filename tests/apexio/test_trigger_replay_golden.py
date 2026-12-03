"""Trigger behaviour on a real G2 recording is frozen.

``fixtures/g2_recording`` is a real recording (G2, 2026-11-08) sliced to the inputs trigger reads, with the vision
features cut to 48 x 64, in recording format 2. Items are replayed in time order and the trigger clock follows ``t_ns``,
so the output is deterministic. Regenerate ``fixtures/g2_recording_trigger.json`` only for an intentional behaviour
change: ``python tests/apexio/test_trigger_replay_golden.py --regenerate``.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import apexio.trigger.engine as engine_module
from apexio.stream import Stream
from apexio.stream.store import SessionReader
from apexio.trigger.engine import TriggerEngine

HERE = Path(__file__).parent
SESSION, GOLDEN = HERE / "fixtures" / "g2_recording", HERE / "fixtures" / "g2_recording_trigger.json"
OUTPUTS = ("trigger.signal", "trigger.surprise", "system.event")


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def _approx(x):
    """Golden floats within 2e-6: a float32 norm differs by an ulp between BLAS builds, which can flip the 6th
    decimal."""
    if isinstance(x, dict):
        return {k: _approx(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_approx(v) for v in x]
    return pytest.approx(x, abs=2e-6) if isinstance(x, float) else x


def replay():
    clock = SimpleNamespace(now=0.0)
    fake_time = SimpleNamespace(monotonic=lambda: clock.now)
    original = engine_module.time
    engine_module.time = fake_time
    try:
        stream = Stream(realtime_window_s=None)
        engine = TriggerEngine(stream, None)
        for name, item in SessionReader(SESSION).iter_merged():
            clock.now = item.timestamp_ns / 1e9
            stream.put(name, item.step, item.value, timestamp_ns=item.timestamp_ns)
            engine.step()
        for _ in range(5):  # let open changes settle and the last candidate pass cooldown
            clock.now += 3.0
            engine.step()
        engine.close()
    finally:
        engine_module.time = original
    out = []
    for name in OUTPUTS:
        if not stream.has(name):
            continue
        for item in stream.channel(name).cursor("start").poll():
            v = item.value
            facts = v.payload if hasattr(v, "payload") else v
            out.append({"channel": name, "step": item.step, "kind": getattr(v, "kind", None), "facts": _plain(facts)})
    return out


def test_trigger_replay_frozen():
    golden = json.loads(GOLDEN.read_text())
    assert replay() == _approx(golden)


if __name__ == "__main__" and "--regenerate" in sys.argv:
    GOLDEN.write_text(json.dumps(replay(), indent=1, ensure_ascii=False))
    print(f"wrote {GOLDEN}")
