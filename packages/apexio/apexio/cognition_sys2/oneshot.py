"""One image-aware semantic decision per call via an OpenAI-compatible chat endpoint. No tool loop."""

from __future__ import annotations

import json
import logging
import time

from apexio.cognition_sys2.decider import SYSTEM_PROMPT, Decision, parse_decision
from apexio.stream.diagnostics.calls import record_call

logger = logging.getLogger(__name__)

__all__ = ["OneShotDecider"]


class OneShotDecider:
    def __init__(
        self, client=None, model="", timeout_s=30, notes="", *, base_url=None, api_key=None, reasoning_effort=""
    ):
        """An OpenAI-compatible chat endpoint; ``client`` replaces it in tests.
        ``notes``: deployment-specific experience (site rules, policy quirks) appended to the protocol."""
        self.system = SYSTEM_PROMPT + ("\n\n" + notes.strip() if notes and notes.strip() else "")
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self.client, self.timeout_s = client, timeout_s
        self.model, self.reasoning_effort = model, reasoning_effort

    def __call__(self, context, pictures) -> Decision:
        options = {}
        if self.model.lower().startswith("qwen"):
            options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": False}
        if self.reasoning_effort:
            options["reasoning_effort"] = self.reasoning_effort
        request = {
            "model": self.model,
            "timeout": self.timeout_s,
            "max_completion_tokens": 512,
            **options,
            "messages": [
                {"role": "system", "content": self.system},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": json.dumps(context, ensure_ascii=False)}, *pictures],
                },
            ],
        }
        started, content, finish, usage, error = time.time(), None, None, None, None
        try:
            if "omni" in self.model.lower():
                parts = []
                for chunk in self.client.chat.completions.create(**request, stream=True, modalities=["text"]):
                    for choice in chunk.choices:
                        parts.append(choice.delta.content or "")
                        finish = choice.finish_reason or finish
                content = "".join(parts)
            else:
                result = self.client.chat.completions.create(**request)
                finish, content = result.choices[0].finish_reason, result.choices[0].message.content
                usage = getattr(result, "usage", None)
                if usage:
                    logger.info(
                        "cognition_sys2 usage",
                        extra={"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens},
                    )
        except Exception as exc:
            error = repr(exc)
            raise
        finally:
            record_call(
                "cognition_sys2", request, started=started, output=content, finish=finish, usage=usage, error=error
            )
        if finish != "stop":
            raise ValueError("incomplete cognition_sys2 response")
        return parse_decision(content or "")
