"""Tests for the evaluation harness in evals/ (skipped when it is not present, e.g. from the sdist)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("evals")

from evals.agents import CountingProvider, run_agent  # noqa: E402
from evals.summarize import table, wilson  # noqa: E402
from evals.tasks import TASKS, check  # noqa: E402
from evals.world import World, ToolError  # noqa: E402
from tests.conftest import FakeProvider  # noqa: E402

TASK = {t.id: t for t in TASKS}


def test_task_ids_unique_and_expected_nonempty():
    assert len(TASK) == len(TASKS)
    assert all(t.expected for t in TASKS)


def test_checker():
    t = TASK["chain-1"]  # expected -3
    assert check(t, "It is -3 C in Oslo")
    assert not check(t, "It is 3 C")
    assert check(TASK["fanout-1"], "Total: 172,000 EUR")
    assert check(TASK["fanout-2"], "toronto and oslo")
    assert not check(TASK["fanout-2"], "Oslo only")
    assert not check(t, None)


async def test_fault_injection_is_deterministic():
    def failures(seed):
        w = World(seed=seed, fault_rate=0.5)
        (spec,) = w.tools(["get_weather"])
        out = []
        for city in ["Oslo", "Berlin", "Madrid", "Lisbon", "Toronto"] * 2:
            try:
                spec.fn(city=city)
                out.append(0)
            except ToolError:
                out.append(1)
        return out

    assert failures(1) == failures(1)
    assert failures(1) != failures(2)
    assert 0 < sum(failures(1)) < 10


async def test_sir_agent_on_world():
    t = TASK["chain-1"]
    p = CountingProvider(FakeProvider({"s": [
        {"id": "s1", "t": "get_office", "a": {"employee": "alice"}},
        {"id": "s2", "t": "get_weather", "a": {"city": "$s1.result"}, "d": ["s1"]},
    ], "fs": "s2"}))
    answer = await run_agent("sir-no-reasoning", p, t.prompt, World().tools(t.tools))
    assert check(t, answer) and p.calls == 1


@pytest.mark.parametrize("agent", ["react", "react-par"])
async def test_react_agents_on_world(agent):
    t = TASK["parallel-1"]
    if agent == "react":
        script = [
            {"action": "get_salary", "args": {"employee": "alice"}},
            {"action": "get_salary", "args": {"employee": "bob"}},
            {"final_answer": "115000"},
        ]
    else:
        script = [
            {"actions": [{"action": "get_salary", "args": {"employee": "alice"}},
                         {"action": "get_salary", "args": {"employee": "bob"}}]},
            {"final_answer": "115000 EUR"},
        ]
    fake = FakeProvider(*script)
    p = CountingProvider(fake)
    answer = await run_agent(agent, p, t.prompt, World().tools(t.tools))
    assert check(t, answer)
    assert p.calls == len(script)
    assert "64000" in fake.calls[1][-1]["content"]  # observation fed back


async def test_react_sees_tool_errors_as_observations():
    fake = FakeProvider({"action": "get_weather", "args": {"city": "Atlantis"}}, {"final_answer": "unknown"})
    await run_agent("react", CountingProvider(fake), "weather in Atlantis?", World().tools(["get_weather"]))
    assert "error" in fake.calls[1][-1]["content"]


def test_summary_table():
    rows = [dict(agent="a", seed=s, success=s % 2 == 0, llm_calls=1, input_tokens=10,
                 output_tokens=5, wall_s=1.0, error=None) for s in range(4)]
    out = table(json.loads(json.dumps(rows)), ("agent",))
    assert "| a | 4 | 50% |" in out
    lo, hi = wilson(2, 4)
    assert 0 < lo < 0.5 < hi < 1
