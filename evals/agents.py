"""Agents under test, all driven through the same provider interface.

* ``sir``          SIR with a given configuration
* ``react``        ReAct: one tool call per LLM turn, observation fed back
* ``react-par``    ReAct where a turn may request several tool calls at once,
                   the closest prompt-level analogue of native parallel tool calling

The ReAct prompts are deliberately plain and use the same tool descriptions
SIR sees, so differences come from the control loop, not from prompt tuning.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Any

from sir import SIR
from sir.providers.llm import LLMProvider
from sir.tool import ToolSpec

REACT_MAX_TURNS = 12


class CountingProvider(LLMProvider):
    """Wraps a provider and records calls, tokens and time spent in the LLM."""

    def __init__(self, inner: LLMProvider):
        super().__init__()
        self.inner = inner
        self.calls = 0
        self.llm_seconds = 0.0

    async def generate(self, messages, **kwargs):
        start = time.perf_counter()
        try:
            return await self.inner.generate(messages, **kwargs)
        finally:
            self.llm_seconds += time.perf_counter() - start
            self.calls += 1
            self._track_tokens(self.inner.last_input_tokens, self.inner.last_output_tokens)

    async def embed(self, text):
        return await self.inner.embed(text)


@dataclass
class RunRecord:
    task: str
    category: str
    agent: str
    seed: int
    phase: str
    success: bool
    answer: str
    llm_calls: int
    input_tokens: int
    output_tokens: int
    wall_s: float
    llm_s: float
    tool_calls: int
    tool_faults: int
    error: str | None = None
    load1: float | None = None  # 1-minute load average at the start of the run
    started_at: str | None = None  # UTC, ISO 8601
    finished_at: str | None = None  # UTC, ISO 8601
    ollama_loaded: list[str] | None = None  # models resident in Ollama when the run started

    def to_json(self) -> str:
        return json.dumps(asdict(self))


# ── ReAct ──────────────────────────────────────────────────────────

_REACT_SYSTEM = """\
You solve the user's request by calling tools, one turn at a time.
Tools: {tools}

Reply with ONLY one JSON object per turn, no other text.
To call {how}: {call_format}
When you know the answer: {{"thought": "...", "final_answer": "<answer>"}}
After each turn you receive the tool {result_word}. Tool calls can fail transiently; you may retry.
"""

_SINGLE = ("a tool", '{"thought": "...", "action": "<tool>", "args": {...}}', "result")
_PARALLEL = ("tools (several independent calls may go in one turn)",
             '{"thought": "...", "actions": [{"action": "<tool>", "args": {...}}, ...]}', "results")


def _tools_json(tools: list[ToolSpec]) -> str:
    return json.dumps([{"n": t.name, "d": t.description,
                        "p": {k: v["type"] for k, v in t.schema["properties"].items()}} for t in tools],
                      separators=(",", ":"))


def _iter_json_objects(text: str):
    """Yield every top-level JSON object in ``text``, ignoring braces inside strings."""
    depth, start, in_string, escaped = 0, None, False, False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"' and depth > 0:
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, dict):
                    yield obj
                start = None


def _parse_json(raw: str) -> dict | None:
    """Return the ReAct action in a model reply, tolerating reasoning and prose.

    Same rules as the fixed SIR graph parser (PR #15): text up to the last
    ``</think>`` is dropped, braces inside strings are ignored, and the last object
    that looks like an action wins. The scanner is copied here on purpose, so the
    baseline does not depend on the version of SIR under test.
    """
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1]
    objects = list(_iter_json_objects(raw))
    actions = [o for o in objects if {"action", "actions", "final_answer"} & o.keys()]
    if actions:
        return actions[-1]
    return objects[0] if objects else None


async def _call_tool(tool_map: dict[str, ToolSpec], name: str, args: Any) -> str:
    spec = tool_map.get(name)
    if spec is None:
        return f"error: unknown tool {name!r}"
    try:
        return json.dumps(await spec(**(args or {})), default=str)
    except Exception as e:  # tool errors are observations, as in ReAct
        return f"error: {e}"


async def run_react(provider: LLMProvider, prompt: str, tools: list[ToolSpec],
                    parallel: bool, max_turns: int = REACT_MAX_TURNS) -> str | None:
    how, call_format, result_word = _PARALLEL if parallel else _SINGLE
    messages = [
        {"role": "system", "content": _REACT_SYSTEM.format(
            tools=_tools_json(tools), how=how, call_format=call_format, result_word=result_word)},
        {"role": "user", "content": prompt},
    ]
    tool_map = {t.name: t for t in tools}
    for _ in range(max_turns):
        raw = await provider.generate(messages, max_tokens=1024)
        messages.append({"role": "assistant", "content": raw})
        obj = _parse_json(raw)
        if obj is None:
            messages.append({"role": "user", "content": "Invalid format. Reply with one JSON object."})
            continue
        if "final_answer" in obj:
            return str(obj["final_answer"])
        calls = obj.get("actions") if parallel and "actions" in obj else [obj]
        calls = [c for c in calls if isinstance(c, dict) and c.get("action")]
        if not calls:
            messages.append({"role": "user", "content": "No tool call found. Call a tool or give final_answer."})
            continue
        results = await asyncio.gather(*(_call_tool(tool_map, c["action"], c.get("args")) for c in calls))
        obs = "\n".join(f"{c['action']}({json.dumps(c.get('args') or {})}) -> {r}"
                        for c, r in zip(calls, results))
        messages.append({"role": "user", "content": f"Observation:\n{obs}"})
    return None


# ── SIR ────────────────────────────────────────────────────────────

SIR_CONFIGS: dict[str, dict] = {
    "sir": {},
    "sir-no-reasoning": {"enable_reasoning": False},
    "sir-no-healing": {"enable_healing": False},
    "sir-no-optimizer": {"enable_optimizer": False},
    # enable_speculation=False runs steps layer by layer instead of as soon as
    # their own dependencies finish (dependency-driven scheduling, #36)
    "sir-layered": {"enable_speculation": False},
}


async def run_agent(agent: str, provider: LLMProvider, prompt: str, tools: list[ToolSpec],
                    memory_path: str | None = None) -> str | None:
    if agent == "react":
        return await run_react(provider, prompt, tools, parallel=False)
    if agent == "react-par":
        return await run_react(provider, prompt, tools, parallel=True)
    base = agent.removesuffix("+mem")
    if base not in SIR_CONFIGS:
        raise ValueError(f"unknown agent {agent!r}")
    use_memory = agent.endswith("+mem")
    engine = SIR(provider=provider, enable_memory=use_memory,
                 memory_path=memory_path if use_memory else None, **SIR_CONFIGS[base])
    result = await engine.arun(prompt, tools)
    return None if result.final_result is None else str(result.final_result)
