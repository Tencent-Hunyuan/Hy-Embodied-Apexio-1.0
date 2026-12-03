"""Load a recorded session into a stream that never evicts (offline reading by inspect / console).

One recording can contain several client sessions (step going backwards = new session); ``session`` picks one of them
(the last one by default). Dense channels take only that session's time span, sparse channels (goal / lane / event …)
take everything up to the end of that session, consistent with the ``reset_session`` semantics of the live stream.
"""

from __future__ import annotations

from collections.abc import Callable

from apexio.stream.bus import Stream
from apexio.stream.store import SessionReader
from apexio.stream.types import Item


def session_filter(reader: SessionReader, stream: Stream, session: int | None = -1) -> Callable[[str, Item], bool]:
    """Item filter for the ``session``-th session (negative indices allowed); with ``None`` or fewer than two sessions
    in the recording everything is kept."""
    marks = reader.sessions()
    if session is None or len(marks) < 2:
        return lambda name, item: True
    k = range(len(marks))[session]
    t0 = marks[k][1]
    t1 = marks[k + 1][1] if k + 1 < len(marks) else None

    def keep(name: str, item: Item) -> bool:
        if t1 is not None and item.timestamp_ns >= t1:
            return False
        return item.timestamp_ns >= t0 or not stream.spec_for(name).dense

    return keep


def load_session(path, *, stream: Stream | None = None, session: int | None = -1) -> Stream:
    """Load one session in one go into a stream that **never evicts** (for offline inspect / tuning). For ``session``
    see :func:`session_filter`."""
    stream = stream or Stream(realtime_window_s=None)
    reader = SessionReader(path)
    keep = session_filter(reader, stream, session)
    for name in reader.channels():
        ch = stream.channel(name)
        ch.max_age_ns = None
        ch.max_items = 1 << 30
        for item in reader.iter(name):
            if keep(name, item):
                ch.put(item.step, item.value, timestamp_ns=item.timestamp_ns)
    return stream
