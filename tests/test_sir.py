"""Offline tests for the SIR runtime. No network, no API keys."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

import sir
from sir import SIR, CompiledDAG, Federation, tool
from sir.cli import cli as cli_main
from sir.models import StepStatus

from tests.conftest import FakeProvider, search, upper


def make_sir(provider, **kwargs):
    kwargs.setdefault("enable_memory", False)
    return SIR(provider=provider, **kwargs)


def statuses(result):
    return {s.step_id: s.status for s in result.steps}


def test_tool_schema():
    @tool
    def f(name: str, count: int, ratio: float = 1.0) -> str:
        """Doc."""
        return name

    assert f.name == "f"
    assert f.description == "Doc."
    assert f.schema == {
        "properties": {"name": {"type": "string"}, "count": {"type": "integer"}, "ratio": {"type": "number"}},
        "required": ["name", "count"],
    }


def test_version_is_consistent():
    from importlib.metadata import version

    assert sir.__version__ == version("sir-agent")


async def test_sequential_graph_uses_one_llm_call(tools):
    p = FakeProvider({"s": [
        {"id": "s1", "t": "search", "a": {"query": "x"}},
        {"id": "s2", "t": "upper", "a": {"text": "$s1.result"}, "d": ["s1"]},
    ], "fs": "s2"})
    result = await make_sir(p).arun("look up x then uppercase it", tools)

    assert result.final_result == "RESULT FOR X"
    assert statuses(result) == {"s1": StepStatus.SUCCESS, "s2": StepStatus.SUCCESS}
    assert len(p.calls) == 1


async def test_parallel_branches_join(tools):
    p = FakeProvider({"s": [
        {"id": "s1", "t": "search", "a": {"query": "a"}},
        {"id": "s2", "t": "search", "a": {"query": "b"}},
        {"id": "s3", "t": "join", "a": {"a": "$s1.result", "b": "$s2.result"}, "d": ["s1", "s2"]},
    ], "fs": "s3"})
    result = await make_sir(p).arun("look up a and b, then join them", tools)

    assert result.final_result == "result for a + result for b"
    assert len(p.calls) == 1


async def test_condition_skips_step(tools):
    p = FakeProvider({"s": [
        {"id": "s1", "t": "search", "a": {"query": "x"}},
        {"id": "s2", "t": "upper", "a": {"text": "$s1.result"}, "d": ["s1"],
         "c": {"ref": "$s1.result", "op": "contains", "val": "nothing"}},
    ], "fs": "s1"})
    result = await make_sir(p).arun("look up x, uppercase only if empty", tools)

    assert statuses(result)["s2"] == StepStatus.SKIPPED
    assert result.final_result == "result for x"


async def test_foreach_fans_out(tools):
    p = FakeProvider({"s": [
        {"id": "s1", "t": "upper", "a": {"text": "$item"}, "f": ["a", "b", "c"]},
    ], "fs": "s1"})
    result = await make_sir(p, enable_optimizer=False).arun("uppercase a, b and c", tools)

    outputs = sorted(s.result for s in result.steps if s.status == StepStatus.SUCCESS)
    assert outputs == ["A", "B", "C"]


async def test_invalid_llm_output_is_retried(tools):
    p = FakeProvider(
        "not json",
        {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"},
    )
    result = await make_sir(p, llm_retries=1).arun("look up x", tools)

    assert result.final_result == "result for x"
    assert len(p.calls) == 2


async def test_unknown_tool_is_rejected(tools):
    p = FakeProvider({"s": [{"id": "s1", "t": "does_not_exist", "a": {}}], "fs": "s1"})
    with pytest.raises(sir.GraphValidationError):
        await make_sir(p, llm_retries=0).arun("look up x", tools)


async def test_memory_stores_and_reuses_logic(tools, tmp_path):
    graph = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"}
    p = FakeProvider(graph, graph)
    engine = make_sir(p, enable_memory=True, memory_path=tmp_path / "dags.bin")

    first = await engine.arun("look up x", tools)
    second = await engine.arun("look up x", tools)

    assert first.from_memory is False
    assert second.from_memory is True
    assert (tmp_path / "dags.bin").exists()
    assert "Prior logic" in p.calls[1][0]["content"]


async def test_compile_then_run_without_llm(tools, tmp_path):
    p = FakeProvider({"s": [
        {"id": "s1", "t": "search", "a": {"query": "x"}},
        {"id": "s2", "t": "upper", "a": {"text": "$s1.result"}, "d": ["s1"]},
    ], "fs": "s2"})
    path = tmp_path / "task.sirx"
    await make_sir(p).compile("look up x then uppercase it", tools, path=path)

    assert isinstance(CompiledDAG.load(path), CompiledDAG)
    result = await SIR.run_compiled(path, tools)
    assert result.final_result == "RESULT FOR X"
    assert len(p.calls) == 1

    with pytest.raises(ValueError):
        await SIR.run_compiled(path, [search])


async def test_federation_delegates_to_child_agent():
    child_p = FakeProvider({"s": [
        {"id": "s1", "t": "search", "a": {"query": "x"}},
        {"id": "s2", "t": "upper", "a": {"text": "$s1.result"}, "d": ["s1"]},
    ], "fs": "s2"})
    parent_p = FakeProvider({"s": [
        {"id": "s1", "t": "delegate_researcher", "a": {"task": "look up x and uppercase it"}},
    ], "fs": "s1"})
    fed = Federation(
        parent=make_sir(parent_p),
        agents={"researcher": (make_sir(child_p), [search, upper])},
    )

    assert [t.name for t in fed.delegate_tools] == ["delegate_researcher"]
    result = await fed.arun("ask the researcher about x")

    assert result.federated is True
    assert result.final_result == "RESULT FOR X"
    assert len(parent_p.calls) == 1 and len(child_p.calls) == 1


def test_cli_version():
    out = CliRunner().invoke(cli_main, ["--version"])
    assert out.exit_code == 0
    assert sir.__version__ in out.output


async def test_optimizer_keeps_the_reasoning_flag(tools):
    # Two independent lookups, compared by the reasoning pass (nr=true)
    plan = {"s": [
        {"id": "s1", "t": "search", "a": {"query": "paris"}},
        {"id": "s2", "t": "search", "a": {"query": "rome"}},
    ], "fs": "s2", "nr": True}
    for optimizer in (True, False):
        p = FakeProvider(plan, "Paris is warmer.")
        result = await make_sir(p, enable_optimizer=optimizer).arun("weather in paris and rome", tools)

        assert result.final_result == "Paris is warmer."
        assert len(p.calls) == 2
        assert "result for paris" in p.calls[1][-1]["content"]
