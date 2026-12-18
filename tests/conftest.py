"""Shared fixtures: an offline LLM provider and a few deterministic tools."""

from __future__ import annotations

import json
from typing import Any

import pytest

from sir import tool
from sir.providers.llm import LLMProvider


class FakeProvider(LLMProvider):
    """Returns scripted responses in order and records every call."""

    def __init__(self, *responses: Any):
        super().__init__()
        self._responses = [r if isinstance(r, str) else json.dumps(r) for r in responses]
        self.calls: list[list[dict[str, str]]] = []

    async def generate(self, messages, **kwargs):
        self.calls.append([dict(m) for m in messages])
        if not self._responses:
            raise AssertionError("FakeProvider ran out of scripted responses")
        return self._responses.pop(0)


@tool
def search(query: str) -> str:
    """Look up a query."""
    return f"result for {query}"


@tool
def upper(text: str) -> str:
    """Uppercase a text."""
    return text.upper()


@tool
def join(a: str, b: str) -> str:
    """Join two texts."""
    return f"{a} + {b}"


@pytest.fixture
def tools():
    return [search, upper, join]
