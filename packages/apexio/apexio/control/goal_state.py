"""The control-side goal latch state machine.

* ``set`` / ``clear`` each increment ``epoch``; ``policy.output`` carries the epoch it was produced under;
* ``changed_step`` tracks the step the most recent change landed on (for supersede checks);
* every change mirrors one ``GoalRecord`` to ``control.goal`` via ``publish``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from apexio.stream import GoalRecord


@dataclass
class GoalLatch:
    epoch: int = 0
    goal_id: str | None = None
    text: str | None = None
    changed_step: int = 0
    issuer: str = ""
    cmd_id: str = ""

    def set(
        self, text: str, goal_id: str | None = None, *, step: int | None = None, issuer: str = "", cmd_id: str = ""
    ) -> None:
        self.epoch += 1
        self.goal_id = goal_id or f"goal-{uuid.uuid4().hex}"
        self.text = text
        self._touch(step, issuer, cmd_id)

    def clear(self, *, step: int | None = None, issuer: str = "", cmd_id: str = "") -> None:
        self.epoch += 1
        self.goal_id = None
        self.text = None
        self._touch(step, issuer, cmd_id)

    def _touch(self, step: int | None, issuer: str, cmd_id: str) -> None:
        if step is not None:
            self.changed_step = int(step)
        self.issuer, self.cmd_id = issuer, cmd_id

    def publish(self, stream) -> GoalRecord:
        rec = GoalRecord(epoch=self.epoch, goal_id=self.goal_id, text=self.text, issuer=self.issuer, cmd_id=self.cmd_id)
        stream.put("control.goal", self.changed_step, rec)
        return rec
