"""Each limit in ``Limits`` is enforced, and stopping a run leaves nothing behind."""

from __future__ import annotations

import asyncio

import pytest

import sir
from sir import SIR, Limits, tool
from sir.models import StepStatus

from tests.conftest import FakeProvider, search


def make_sir(provider, **kwargs):
    kwargs.setdefault("enable_memory", False)
    kwargs.setdefault("enable_reasoning", False)
    return SIR(provider=provider, **kwargs)


@pytest.fixture(autouse=True)
def _short_retry_backoff(monkeypatch):
    # Planning retries wait 1 s, 2 s, ...; tool sleeps in these tests are shorter
    real_sleep = asyncio.sleep

    async def sleep(delay, *args):
        return await real_sleep(0 if delay >= 1 else delay, *args)
    monkeypatch.setattr(asyncio, "sleep", sleep)


def leftover_tasks(before):
    return asyncio.all_tasks() - before - {asyncio.current_task()}


def test_defaults_and_validation():
    limits = Limits()
    assert (limits.llm_timeout, limits.tool_timeout, limits.max_steps, limits.max_concurrency,
            limits.max_llm_calls, limits.max_llm_tokens, limits.max_tool_calls) == (300.0, 120.0, 50, 8, 10, None, 500)
    with pytest.raises(ValueError, match="max_steps"):
        Limits(max_steps=0)
    with pytest.raises(ValueError, match="tool_timeout"):
        Limits(tool_timeout=-1)


# ── timeouts ───────────────────────────────────────────────────────

async def test_tool_timeout_fails_the_step():
    @tool
    async def slow(name: str) -> str:
        """Takes half a second."""
        await asyncio.sleep(0.5)
        return name

    p = FakeProvider({"s": [{"id": "s1", "t": "slow", "a": {"name": "x"}}], "fs": "s1"})
    result = await make_sir(p, enable_healing=False, limits=Limits(tool_timeout=0.05)).arun("x", [slow])

    assert result.steps[0].status == StepStatus.FAILED
    assert "timed out after 0.05 s" in result.steps[0].error


async def test_llm_timeout_raises_provider_error_and_reaches_the_provider():
    class SlowProvider(FakeProvider):
        async def generate(self, messages, **kwargs):
            self.calls.append(messages)
            self.kwargs = kwargs
            await asyncio.sleep(0.5)
            return "{}"

    p = SlowProvider()
    with pytest.raises(sir.ProviderError) as info:
        await make_sir(p, llm_retries=0, limits=Limits(llm_timeout=0.05)).arun("x", [search])
    assert isinstance(info.value.__cause__, TimeoutError)
    assert p.kwargs["timeout"] == 0.05
    assert p.kwargs["json_mode"] is True


# ── plan size ──────────────────────────────────────────────────────

async def test_max_steps_rejects_large_plans_and_retries():
    big = {"s": [{"id": f"s{i}", "t": "search", "a": {"query": str(i)}} for i in range(4)], "fs": "s3"}
    small = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"}

    with pytest.raises(sir.GraphValidationError, match="max_steps is 3"):
        await make_sir(FakeProvider(big), llm_retries=0, limits=Limits(max_steps=3)).arun("x", [search])

    p = FakeProvider(big, small)
    result = await make_sir(p, llm_retries=1, limits=Limits(max_steps=3)).arun("x", [search])
    assert result.final_result == "result for x"
    assert len(p.calls) == 2


# ── concurrency ────────────────────────────────────────────────────

async def test_max_concurrency_caps_parallel_tool_calls():
    running = 0
    peak = 0

    @tool
    async def busy(name: str) -> str:
        """Holds a slot for a moment."""
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02)
        running -= 1
        return name

    plan = {"s": [{"id": f"s{i}", "t": "busy", "a": {"name": str(i)}} for i in range(6)]
            + [{"id": "fan", "t": "busy", "a": {"name": "$item"}, "f": list("abcdef")}], "fs": "fan"}

    await make_sir(FakeProvider(plan), limits=Limits(max_concurrency=2)).arun("x", [busy])
    assert peak == 2

    peak = 0
    await make_sir(FakeProvider(plan), limits=Limits(max_concurrency=None)).arun("x", [busy])
    assert peak > 2


# ── budgets ────────────────────────────────────────────────────────

async def test_llm_call_budget_stops_planning_retries():
    p = FakeProvider("not a graph", "not a graph", "not a graph")
    with pytest.raises(sir.BudgetExceededError) as info:
        await make_sir(p, llm_retries=5, limits=Limits(max_llm_calls=2)).arun("x", [search])

    assert (info.value.limit, info.value.allowed) == ("max_llm_calls", 2)
    assert len(p.calls) == 2


async def test_llm_call_budget_covers_the_reasoning_pass():
    # Optimizer off: until #37 is fixed it drops the nr flag
    p = FakeProvider({"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1", "nr": True}, "answer")
    with pytest.raises(sir.BudgetExceededError, match="max_llm_calls"):
        await make_sir(p, enable_reasoning=True, enable_optimizer=False, limits=Limits(max_llm_calls=1)).arun("x", [search])
    assert len(p.calls) == 1


async def test_llm_call_budget_covers_self_healing():
    @tool
    def broken(query: str) -> str:
        """Always fails."""
        raise RuntimeError("down")

    plan = {"s": [{"id": "s1", "t": "broken", "a": {"query": "x"}}], "fs": "s1"}
    repair = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"}
    with pytest.raises(sir.BudgetExceededError):
        await make_sir(FakeProvider(plan, repair), limits=Limits(max_llm_calls=1)).arun("x", [broken, search])

    result = await make_sir(FakeProvider(plan, repair), limits=Limits(max_llm_calls=2)).arun("x", [broken, search])
    assert result.healed


async def test_token_budget_is_checked_after_each_call():
    class CountingProvider(FakeProvider):
        async def generate(self, messages, **kwargs):
            text = await super().generate(messages, **kwargs)
            self._track_tokens(500, 100)
            return text

    p = CountingProvider("not a graph", "not a graph", "not a graph")
    with pytest.raises(sir.BudgetExceededError) as info:
        await make_sir(p, llm_retries=5, limits=Limits(max_llm_tokens=1000)).arun("x", [search])

    assert info.value.limit == "max_llm_tokens"
    assert info.value.used == 1200
    assert len(p.calls) == 2


async def test_tool_call_budget_stops_a_large_fan_out_and_cancels_the_rest():
    started = []

    @tool
    async def item_call(name: str) -> str:
        """One call per item."""
        started.append(name)
        await asyncio.sleep(0.05)
        return name

    # A list from a tool could be huge; the budget stops the fan-out
    p = FakeProvider({"s": [{"id": "s1", "t": "item_call", "a": {"name": "$item"}, "f": [str(i) for i in range(50)]}],
                      "fs": "s1"})
    before = asyncio.all_tasks()
    with pytest.raises(sir.BudgetExceededError) as info:
        await make_sir(p, limits=Limits(max_tool_calls=5, max_concurrency=None)).arun("x", [item_call])

    assert info.value.limit == "max_tool_calls"
    assert len(started) == 5
    assert leftover_tasks(before) == set()


async def test_run_compiled_applies_limits(tmp_path):
    plan = {"s": [{"id": f"s{i}", "t": "search", "a": {"query": str(i)}} for i in range(3)], "fs": "s2"}
    path = tmp_path / "task.sirx"
    await make_sir(FakeProvider(plan)).compile("x", [search], path=path)

    with pytest.raises(sir.CompiledDAGError, match="max_steps is 2"):
        await SIR.run_compiled(path, [search], limits=Limits(max_steps=2))
    with pytest.raises(sir.BudgetExceededError):
        await SIR.run_compiled(path, [search], limits=Limits(max_tool_calls=2))
    result = await SIR.run_compiled(path, [search])
    assert result.final_result == "result for 2"
