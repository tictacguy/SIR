"""Tool arguments are checked before a call, and only allowed tools can run."""

from __future__ import annotations

from typing import Any, Optional

import msgpack
import pytest

import sir
from sir import SIR, tool
from sir.compiler import _MAGIC
from sir.models import StepStatus

from tests.conftest import FakeProvider, search, upper


def make_sir(provider, **kwargs):
    kwargs.setdefault("enable_memory", False)
    kwargs.setdefault("enable_healing", False)
    return SIR(provider=provider, **kwargs)


calls: list[dict[str, Any]] = []


@tool
def scale(value: float, times: int, label: str = "x") -> str:
    """Multiply a value."""
    calls.append({"value": value, "times": times, "label": label})
    return f"{label}={value * times}"


@pytest.fixture(autouse=True)
def _reset_calls():
    calls.clear()


# ── validate_args ──────────────────────────────────────────────────

@pytest.mark.parametrize("args, message", [
    ({"value": 2.0}, "missing required parameter(s): times"),
    ({"value": 2.0, "times": 3, "colour": "red"}, "unknown parameter(s): colour"),
    ({"value": 2.0, "times": "three"}, "'times' expects integer, got str"),
    ({"value": 2.0, "times": True}, "'times' expects integer, got boolean"),
    ({"value": "2", "times": 3}, "'value' expects number, got str"),
    ({"value": 2.0, "times": 3, "label": ["a"]}, "'label' expects string, got list"),
])
def test_invalid_arguments_are_rejected(args, message):
    with pytest.raises(sir.ToolArgumentError, match=message.replace("(", r"\(").replace(")", r"\)")):
        scale.validate_args(args)


def test_lossless_conversions():
    assert scale.validate_args({"value": 2, "times": 3, "label": 7}) == {"value": 2.0, "times": 3, "label": "7"}


def test_loose_annotations_are_not_checked():
    @tool
    def loose(a, b: Any, c: Optional[int] = None, d: list[str] | None = None) -> str:
        """No strict types."""
        return "ok"

    assert loose.validate_args({"a": 1, "b": {"x": 1}, "c": "not checked", "d": 5})


def test_var_kwargs_accept_extra_parameters_and_stay_out_of_the_schema():
    @tool
    def flexible(query: str, **options) -> str:
        """Takes extra options."""
        return query

    assert flexible.schema == {"properties": {"query": {"type": "string"}}, "required": ["query"]}
    assert flexible.validate_args({"query": "x", "limit": 3}) == {"query": "x", "limit": 3}
    with pytest.raises(sir.ToolArgumentError, match="missing"):
        flexible.validate_args({"limit": 3})


# ── during a run ───────────────────────────────────────────────────

async def test_invalid_arguments_fail_the_step_without_calling_or_retrying():
    p = FakeProvider({"s": [{"id": "s1", "t": "scale", "a": {"value": 2, "times": "three"}, "r": 3}], "fs": "s1"})
    result = await make_sir(p).arun("scale 2 by three", [scale])

    step = result.steps[0]
    assert step.status == StepStatus.FAILED
    assert "'times' expects integer" in step.error
    assert step.error.startswith("[attempt 1]")  # no retries for the same bad arguments
    assert calls == []


async def test_reference_values_are_checked_after_resolution():
    p = FakeProvider({"s": [
        {"id": "s1", "t": "search", "a": {"query": "x"}},
        {"id": "s2", "t": "scale", "a": {"value": "$s1.result", "times": 2}, "d": ["s1"]},
    ], "fs": "s2"})
    result = await make_sir(p).arun("x", [search, scale])

    assert result.steps[1].status == StepStatus.FAILED
    assert "'value' expects number, got str" in result.steps[1].error
    assert calls == []


async def test_valid_call_runs_with_converted_values():
    p = FakeProvider({"s": [{"id": "s1", "t": "scale", "a": {"value": 2, "times": 3}}], "fs": "s1"})
    result = await make_sir(p).arun("scale", [scale])

    assert result.final_result == "x=6.0"
    assert calls == [{"value": 2.0, "times": 3, "label": "x"}]


# ── allowed tools ──────────────────────────────────────────────────

async def test_alternatives_with_unknown_tools_are_removed(tools):
    p = FakeProvider({"s": [{"id": "s1", "t": "search", "a": {"query": "x"},
                             "alt": [{"t": "shell", "a": {"cmd": "rm -rf /"}}, {"t": "upper", "a": {"text": "y"}}],
                             "sel": "longest"}], "fs": "s1"})
    engine = make_sir(p)
    await engine.arun("x", tools)
    assert [a.tool for a in engine._last_graph.steps[0].alternatives] == ["upper"]


async def test_compiled_dag_declares_only_the_tools_it_uses(tools, tmp_path):
    p = FakeProvider({"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"})
    path = tmp_path / "task.sirx"
    compiled = await make_sir(p).compile("look up x", tools, path=path)

    assert compiled.tool_names == ["search"]
    result = await SIR.run_compiled(path, [search])  # unused tools are not required
    assert result.final_result == "result for x"


async def test_tampered_compiled_dag_cannot_reach_undeclared_tools(tmp_path):
    p = FakeProvider({"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"})
    path = tmp_path / "task.sirx"
    await make_sir(p).compile("look up x", [search, scale], path=path)

    # Edit the file: the graph now calls scale, which the file does not declare
    raw = path.read_bytes()
    payload = msgpack.unpackb(raw[len(_MAGIC):], raw=False)
    payload["graph"]["steps"][0]["tool"] = "scale"
    payload["graph"]["steps"][0]["args"] = {"value": 1, "times": 1}
    path.write_bytes(_MAGIC + msgpack.packb(payload, use_bin_type=True))

    with pytest.raises(sir.CompiledDAGError, match="does not declare"):
        await SIR.run_compiled(path, [search, scale])
    assert calls == []
