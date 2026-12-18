"""A provider that replays fixed answers, so the examples run offline.

Replace ``ScriptedProvider(...)`` with a real provider (for example
``OllamaProvider(model="qwen2.5:14b")``) to let a model write the plans.
The same idea works for tests of your own tools: script the plan, check
what your tools did.
"""

from __future__ import annotations

import json
from typing import Any

from sir.providers.llm import LLMProvider


class ScriptedProvider(LLMProvider):
    """Returns the given answers in order. Dicts are sent as JSON plans."""

    def __init__(self, *answers: Any):
        super().__init__()
        self._answers = [a if isinstance(a, str) else json.dumps(a) for a in answers]

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        if not self._answers:
            raise RuntimeError("ScriptedProvider has no answers left")
        answer = self._answers.pop(0)
        # Rough token counts, so result.usage has something to show
        self._track_tokens(sum(len(m["content"]) for m in messages) // 4, len(answer) // 4)
        return answer
