"""Policy lane: reads the latest ``policy.output`` chunk produced for the current step."""

from __future__ import annotations

from apexio.stream import Stream


class PolicyLane:
    """Takes ``policy.output.at(step)``, i.e. the inference result this request has just written."""

    name = "policy"

    def __init__(self, stream: Stream) -> None:
        self.stream = stream

    def sample(self, step: int) -> dict | None:
        item = self.stream.channel("policy.output").at(step)
        if item is None or item.step != step:
            return None
        return item.value.chunk
