"""Providers pass max_tokens, timeout and JSON mode to the client libraries.

The client libraries are replaced with fakes, so no network access or API
key is needed and the optional packages do not have to be installed.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from sir.providers.llm import ClaudeProvider, OllamaProvider, OpenAIProvider

MESSAGES = [{"role": "system", "content": "plan"}, {"role": "user", "content": "task"}]


@pytest.fixture
def fake_module(monkeypatch):
    def install(name: str, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module
    return install


async def test_ollama_passes_num_predict_and_timeout(fake_module):
    seen = {}

    class Client:
        def __init__(self, host=None, **kwargs):
            seen["client"] = {"host": host, **kwargs}

        def chat(self, **kwargs):
            seen["chat"] = kwargs
            return SimpleNamespace(message=SimpleNamespace(content="ok"), prompt_eval_count=3, eval_count=2)

    fake_module("ollama", Client=Client)
    p = OllamaProvider(model="m")
    assert await p.generate(MESSAGES, max_tokens=256, timeout=30, json_mode=True) == "ok"

    assert seen["chat"]["options"] == {"num_predict": 256}
    assert seen["client"]["timeout"] == 30
    assert (p.last_input_tokens, p.last_output_tokens) == (3, 2)


def _openai_fake(fake_module, seen):
    class Completions:
        async def create(self, **kwargs):
            seen.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                usage=SimpleNamespace(prompt_tokens=4, completion_tokens=1),
            )

    class AsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=Completions())

    fake_module("openai", AsyncOpenAI=AsyncOpenAI)


async def test_openai_sends_json_mode_only_when_asked(fake_module):
    seen: list[dict] = []
    _openai_fake(fake_module, seen)
    p = OpenAIProvider(model="m", api_key="test")

    await p.generate(MESSAGES, max_tokens=512, timeout=20, json_mode=True)
    await p.generate(MESSAGES, max_tokens=512, timeout=20, json_mode=False)

    assert seen[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in seen[1]  # the reasoning pass answers in plain text
    assert all(call["max_tokens"] == 512 and call["timeout"] == 20 for call in seen)


async def test_openai_keeps_json_mode_for_direct_callers(fake_module):
    seen: list[dict] = []
    _openai_fake(fake_module, seen)
    await OpenAIProvider(model="m", api_key="test").generate(MESSAGES)

    assert seen[0]["response_format"] == {"type": "json_object"}
    assert "max_tokens" not in seen[0] and "timeout" not in seen[0]


async def test_claude_passes_timeout(fake_module):
    seen = {}

    class Messages:
        async def create(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(content=[SimpleNamespace(text="ok")],
                                   usage=SimpleNamespace(input_tokens=1, output_tokens=1))

    class AsyncAnthropic:
        def __init__(self, **kwargs):
            self.messages = Messages()

    fake_module("anthropic", AsyncAnthropic=AsyncAnthropic)
    await ClaudeProvider(api_key="test").generate(MESSAGES, max_tokens=128, timeout=15)

    assert (seen["max_tokens"], seen["timeout"], seen["system"]) == (128, 15, "plan")
