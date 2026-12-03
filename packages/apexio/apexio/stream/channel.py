"""Ring channel: single writer, multiple readers, writes never block.

* ``put`` is O(1) (amortized) and holds the lock for just one append + eviction; when full it drops the oldest item,
  raises no error and does not wait for readers.
* Each reader holds its own :class:`Cursor`; a slow reader only sees ``gap=True`` and never puts back-pressure on the
  writer.
* ``at`` / ``slice_steps`` random access bisects by step.
* A step going backwards (new session / reset) clears the retained window and increments ``generation``; every cursor
  records a gap.
  This holds only for **single-writer, monotonic-step** channels (``ordered=True``, obs.* / policy.* / goal / lane).
* Multi-writer sparse channels (system.event / control.command / control.report / cognition_sys2.task /
  diagnostics.trace) use ``ordered=False``: the steps of different writers interleaving is normal and **must not** be
  taken as a session reset, otherwise unconsumed commands are cleared.
  ``at`` / ``slice_steps`` then degrade to a linear scan (these channels hold few items); the result is still in
  ascending seq order.
"""

from __future__ import annotations

import bisect
import threading
import time
import weakref
from typing import Any

from apexio.stream.types import Item

_COMPACT_MIN = 1024


class Cursor:
    """Independent reader. ``poll`` does not block; ``wait`` blocks only the caller itself."""

    def __init__(self, channel: Channel, next_seq: int, name: str = "") -> None:
        self._ch = channel
        self._next = next_seq
        self.name = name
        self.gap = False  # has lost items (read too slowly / channel reset); the reader clears it itself

    def poll(self, max_items: int | None = None) -> list[Item]:
        with self._ch._lock:
            return self._take_locked(max_items)

    def wait(self, timeout_s: float, max_items: int | None = None) -> list[Item]:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._ch._lock:
            while True:
                out = self._take_locked(max_items)
                if out:
                    return out
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                self._ch._cond.wait(remaining)

    def lag(self) -> int:
        with self._ch._lock:
            return max(0, self._ch._next_seq - max(self._next, self._ch._first_seq))

    def _take_locked(self, max_items: int | None) -> list[Item]:
        ch = self._ch
        if self._next < ch._first_seq:
            self.gap = True
            self._next = ch._first_seq
        if self._next >= ch._next_seq:
            return []
        end = ch._next_seq if max_items is None else min(ch._next_seq, self._next + max_items)
        base = ch._start + (self._next - ch._first_seq)
        out = ch._items[base : base + (end - self._next)]
        self._next = end
        return out

    def close(self) -> None:
        with self._ch._lock:
            self._ch._cursors.discard(self)


class Channel:
    def __init__(
        self,
        name: str,
        *,
        max_age_s: float | None = 15.0,
        max_items: int = 4096,
        ordered: bool = True,
    ) -> None:
        self.name = name
        self.max_age_ns = None if max_age_s is None else int(max_age_s * 1e9)
        self.max_items = int(max_items)
        self.ordered = bool(ordered)
        self.generation = 0
        self.out_of_order = 0  # number of times step went backwards with ordered=False (statistics only)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._items: list[Item] = []
        self._steps: list[int] = []
        self._ts: list[int] = []
        self._start = 0  # physical start (logically evicted items sit before it)
        self._first_seq = 0  # absolute sequence number of the oldest retained item
        self._next_seq = 0
        self._cursors: weakref.WeakSet[Cursor] = weakref.WeakSet()

    def reset(self) -> None:
        """Explicit session boundary."""
        with self._lock:
            self._items.clear()
            self._steps.clear()
            self._ts.clear()
            self._start = 0
            self._first_seq = self._next_seq
            self.generation += 1

    # ------------------------------------------------------------------ write
    def put(
        self,
        step: int,
        value: Any,
        *,
        timestamp_ns: int | None = None,
        expected_generation: int | None = None,
    ) -> int:
        step = int(step)
        timestamp_ns = time.time_ns() if timestamp_ns is None else int(timestamp_ns)
        with self._lock:
            if expected_generation is not None and expected_generation != self.generation:
                return -1
            n = len(self._steps)
            if n > self._start and step < self._steps[-1] and not self.ordered:
                self.out_of_order += 1
            elif n > self._start and step < self._steps[-1]:
                # step going backwards = new session / reset: drop the old window; cursors learn of the gap from
                # the jump of _first_seq
                self._items.clear()
                self._steps.clear()
                self._ts.clear()
                self._start = 0
                self._first_seq = self._next_seq
                self.generation += 1
            seq = self._next_seq
            item = Item(seq, step, timestamp_ns, value)
            self._items.append(item)
            self._steps.append(step)
            # the time index must be monotonic to bisect; when the clock is set back the index takes
            # max(previous value), the item's own timestamp_ns keeps its original value
            idx_t = timestamp_ns if not self._ts or self._ts[-1] <= timestamp_ns else self._ts[-1]
            self._ts.append(idx_t)
            self._next_seq = seq + 1
            self._evict_locked(idx_t)
            self._cond.notify_all()
            return seq

    def _evict_locked(self, now_ns: int) -> None:
        live = self._next_seq - self._first_seq
        drop = 0
        if live > self.max_items:
            drop = live - self.max_items
        if self.max_age_ns is not None:
            limit = now_ns - self.max_age_ns
            # ts is monotonic (same writer), bisect for the first one >= limit
            idx = bisect.bisect_left(self._ts, limit, lo=self._start + drop)
            drop = max(drop, idx - self._start)
        drop = min(drop, live - 1)  # keep at least the item just written
        if drop > 0:
            self._start += drop
            self._first_seq += drop
        if self._start >= _COMPACT_MIN and self._start * 2 > len(self._items):
            del self._items[: self._start]
            del self._steps[: self._start]
            del self._ts[: self._start]
            self._start = 0

    # ------------------------------------------------------------------ read
    def __len__(self) -> int:
        with self._lock:
            return self._next_seq - self._first_seq

    def latest(self) -> Item | None:
        with self._lock:
            if self._next_seq == self._first_seq:
                return None
            return self._items[-1]

    def oldest_step(self) -> int | None:
        with self._lock:
            if self._next_seq == self._first_seq:
                return None
            return self._steps[self._start] if self.ordered else min(self._steps[self._start :])

    def newest_step(self) -> int | None:
        with self._lock:
            if self._next_seq == self._first_seq:
                return None
            return self._steps[-1] if self.ordered else max(self._steps[self._start :])

    def at(self, step: int, *, tolerance: int | None = None) -> Item | None:
        """The nearest item with step <= the given value (the newest one for the same step). ``tolerance`` limits how
        many steps behind it may be."""
        step = int(step)
        with self._lock:
            item = self._at_locked(step)
        if item is not None and tolerance is not None and step - item.step > tolerance:
            return None
        return item

    def _at_locked(self, step: int) -> Item | None:
        best = None
        if self._next_seq > self._first_seq:
            if self.ordered:
                i = bisect.bisect_right(self._steps, step, lo=self._start) - 1
                if i >= self._start:
                    best = self._items[i]
            else:
                best = max(
                    (it for it in self._items[self._start :] if it.step <= step),
                    key=lambda it: (it.step, it.seq),
                    default=None,
                )
        return best

    def _live_slice_locked(self, lo: int, hi: int) -> list[Item]:
        if self._next_seq == self._first_seq:
            return []
        if self.ordered:
            a = bisect.bisect_left(self._steps, lo, lo=self._start)
            b = bisect.bisect_right(self._steps, hi, lo=self._start)
            return self._items[a:b]
        return [it for it in self._items[self._start :] if lo <= it.step <= hi]

    def slice_steps(self, lo: int, hi: int) -> list[Item]:
        """The items with lo <= step <= hi (in ascending seq order)."""
        with self._lock:
            return list(self._live_slice_locked(int(lo), int(hi)))

    def cursor(self, since: Any = "now", name: str = "") -> Cursor:
        """``since``: ``"now"`` sees only the new items after this; ``"start"`` starts from the oldest retained item;
        ``"latest"`` starts from the newest item (including it; same as now when the channel is empty); or an absolute
        seq."""
        with self._lock:
            if since == "now":
                nxt = self._next_seq
            elif since == "start":
                nxt = self._first_seq
            elif since == "latest":
                nxt = max(self._first_seq, self._next_seq - 1)
            else:
                nxt = int(since)
            cur = Cursor(self, nxt, name)
            self._cursors.add(cur)
            return cur

    def mark_gap(self) -> None:
        """Upstream lost items (a hub-side gap of the mirror / a disconnect): make every reader see ``gap``."""
        with self._lock:
            for c in list(self._cursors):
                c.gap = True

    def cursors_info(self) -> list[dict]:
        with self._lock:
            return [
                {"name": c.name, "lag": max(0, self._next_seq - max(c._next, self._first_seq)), "gap": c.gap}
                for c in list(self._cursors)
            ]

    def stats(self) -> dict:
        with self._lock:
            n = self._next_seq - self._first_seq
            live = self._steps[self._start :] if n else []
            return {
                "name": self.name,
                "n": n,
                "total": self._next_seq,
                "oldest_step": (live[0] if self.ordered else min(live)) if n else None,
                "newest_step": (live[-1] if self.ordered else max(live)) if n else None,
                "span_s": ((self._ts[-1] - self._ts[self._start]) / 1e9) if n else 0.0,
                "generation": self.generation,
                "ordered": self.ordered,
                "out_of_order": self.out_of_order,
            }
