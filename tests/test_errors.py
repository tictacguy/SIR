"""The exception hierarchy and when each exception is raised."""

from __future__ import annotations

import pytest

import sir
from sir import SIR, tool
from sir.models import StepStatus

from tests.conftest import FakeProvider, search


def make_sir(provider, **kwargs):
    kwargs.setdefault("enable_memory", False)
    return SIR(provider=provider, **kwargs)


class FailingProvider(FakeProvider):
    async def generate(self, messages, **kwargs):
        self.calls.append(messages)
        raise ConnectionError("connection refused")


def test_hierarchy_and_exports():
    assert issubclass(sir.PlanningError, sir.SIRError)
    assert issubclass(sir.GraphValidationError, sir.PlanningError)
    assert issubclass(sir.ProviderError, sir.SIRError)
    assert issubclass(sir.CompiledDAGError, sir.SIRError)
    assert issubclass(sir.ToolArgumentError, sir.SIRError)
    assert issubclass(sir.ToolArgumentError, TypeError)
    assert issubclass(sir.CompiledDAGError, ValueError)  # unchanged for existing callers
    # Old import path still works and is the same class
    from sir.graph import GraphValidationError
    assert GraphValidationError is sir.GraphValidationError


@pytest.mark.parametrize("raw", [
    "I cannot help with that.",                                   # no JSON at all
    '{"s":[{"id":"s1","t":"does_not_exist","a":{}}],"fs":"s1"}',  # only unknown tools
    '{"s":[{"id":"s1","t":"search","a":"not a dict"}],"fs":"s1"}',  # wrong field type
    '{"s":[{"t":"search"}]}',                                     # step without id
])
async def test_unusable_plan_raises_graph_validation_error(tools, raw):
    p = FakeProvider(raw)
    with pytest.raises(sir.GraphValidationError) as info:
        await make_sir(p, llm_retries=0).arun("look up x", tools)
    assert isinstance(info.value, sir.PlanningError)


async def test_provider_failure_raises_provider_error_after_retries(tools, monkeypatch):
    async def no_sleep(_):
        return None
    monkeypatch.setattr("sir.core.asyncio.sleep", no_sleep)

    p = FailingProvider()
    with pytest.raises(sir.ProviderError) as info:
        await make_sir(p, llm_retries=2).arun("look up x", tools)
    assert isinstance(info.value.__cause__, ConnectionError)
    assert len(p.calls) == 3


async def test_last_attempt_decides_the_error_type(tools):
    # A provider error followed by an invalid graph ends as a planning error
    class FlakyProvider(FakeProvider):
        async def generate(self, messages, **kwargs):
            if not self.calls:
                self.calls.append(messages)
                raise TimeoutError("slow")
            return await super().generate(messages, **kwargs)

    p = FlakyProvider("not a graph")
    with pytest.raises(sir.GraphValidationError):
        await make_sir(p, llm_retries=1).arun("look up x", tools)


async def test_compile_raises_planning_errors_too(tools, tmp_path):
    with pytest.raises(sir.GraphValidationError):
        await make_sir(FakeProvider("nope"), llm_retries=0).compile("x", tools, path=tmp_path / "t.sirx")


async def test_compiled_dag_errors(tools, tmp_path):
    bad = tmp_path / "bad.sirx"
    bad.write_bytes(b"not a compiled dag")
    with pytest.raises(sir.CompiledDAGError):
        sir.CompiledDAG.load(bad)

    p = FakeProvider({"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"})
    path = tmp_path / "task.sirx"
    await make_sir(p).compile("look up x", tools, path=path)
    with pytest.raises(sir.CompiledDAGError, match="search"):
        await SIR.run_compiled(path, [])


async def test_tool_failure_is_recorded_not_raised():
    @tool
    def broken(query: str) -> str:
        """Always fails."""
        raise RuntimeError("backend down")

    p = FakeProvider({"s": [{"id": "s1", "t": "broken", "a": {"query": "x"}}], "fs": "s1"})
    result = await make_sir(p, enable_healing=False).arun("look up x", [broken, search])

    step = result.steps[0]
    assert step.status == StepStatus.FAILED
    assert "backend down" in step.error
