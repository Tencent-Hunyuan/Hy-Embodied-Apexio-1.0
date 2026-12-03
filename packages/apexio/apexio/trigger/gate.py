"""A fast vision model is only a wake gate: did a change event happen in the watched region? No labels or actions."""

from __future__ import annotations

import json
import logging
import time

from apexio.stream.diagnostics.calls import record_call

logger = logging.getLogger(__name__)

ANSWERS = ("yes", "no", "unsure")
SYSTEM = (
    "You watch a robot camera for a supervisor. You get the watched region and a few consecutive camera frames, "
    "oldest first. Answer yes if a change event happened in the region during these frames: a person or object "
    "entered or left, something was put down or taken away, or something started blocking it. Answer no for "
    "continuous activity that neither starts nor ends in these frames, the robot's own motion and arms, camera "
    "motion, and lighting changes. Answer unsure if the frames do not show enough. Output only yes, no or unsure. "
    "Do not identify objects, explain events, judge task completion, or issue actions."
)


class VisualWakeGate:
    def __init__(self, client=None, model: str = "", timeout_s: float = 5.0, *, base_url=None, api_key=None):
        """An OpenAI-compatible chat endpoint; ``client`` replaces it in tests."""
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self.client, self.model, self.timeout_s = client, model, timeout_s

    def __call__(self, facts, frames):
        request = {
            "model": self.model,
            "timeout": self.timeout_s,
            "temperature": 0,
            "max_tokens": 4,
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": False},
                "structured_outputs": {"choice": list(ANSWERS)},
            },
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "text", "text": json.dumps(facts, ensure_ascii=False)}, *frames]},
            ],
        }
        started, answer, finish, usage, error = time.time(), None, None, None, None
        try:
            response = self.client.chat.completions.create(**request)
            usage = getattr(response, "usage", None)
            if usage:
                logger.info(
                    "gate usage",
                    extra={"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens},
                )
            choice = response.choices[0]
            answer, finish = (choice.message.content or "").strip(), choice.finish_reason
        except Exception as exc:
            error = repr(exc)
            raise
        finally:
            record_call("gate", request, started=started, output=answer, finish=finish, usage=usage, error=error)
        if finish != "stop" or answer not in ANSWERS:
            raise ValueError("gate must return yes, no or unsure")
        return answer
