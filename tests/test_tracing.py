"""OpenTelemetry spans: structure, and no content in their attributes."""

from __future__ import annotations

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.trace import StatusCode  # noqa: E402

from sir import SIR, tool  # noqa: E402

from tests.conftest import FakeProvider, search  # noqa: E402

SECRET = "CUSTOMER-4711"
_exporter = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_exporter))
trace.set_tracer_provider(_provider)  # once per process


@pytest.fixture
def spans():
    _exporter.clear()
    yield _exporter.get_finished_spans
    _exporter.clear()


@tool
def leaky(query: str) -> str:
    """Fails with data in the message."""
    raise RuntimeError(f"lookup failed for {SECRET}")


async def test_a_run_has_nested_spans_with_metadata_only(spans):
    plan = {"s": [{"id": "s1", "t": "search", "a": {"query": SECRET}},
                  {"id": "s2", "t": "leaky", "a": {"query": SECRET}}], "fs": "s1", "nr": True}
    p = FakeProvider(plan, {"s": [{"id": "s2", "t": "search", "a": {"query": "y"}}], "fs": "s2"}, f"Answer {SECRET}")
    p._track_tokens(0, 0)
    result = await SIR(provider=p, enable_memory=False, enable_optimizer=False).arun(f"Find {SECRET}", [search, leaky])

    finished = spans()
    by_name: dict[str, list] = {}
    for s in finished:
        by_name.setdefault(s.name, []).append(s)
    assert set(by_name) == {"sir.run", "sir.plan", "sir.llm", "sir.step", "sir.tool", "sir.heal", "sir.reasoning"}

    run = by_name["sir.run"][0]
    assert run.attributes["sir.run_id"] == result.run_id
    assert run.attributes["sir.usage.llm_calls"] == 3
    assert run.attributes["sir.usage.tool_calls"] == 3
    # Every other span belongs to the run's trace, below the run span
    assert {s.context.trace_id for s in finished} == {run.context.trace_id}
    assert by_name["sir.plan"][0].parent.span_id == run.context.span_id
    steps = {s.attributes["sir.step.id"]: s for s in by_name["sir.step"] if s.parent.span_id == run.context.span_id}
    assert steps["s1"].attributes["sir.step.status"] == "success"
    assert steps["s2"].attributes["sir.step.status"] == "failed"
    tool_spans = [s for s in by_name["sir.tool"] if s.parent.span_id == steps["s2"].context.span_id]
    assert [s.attributes["sir.tool.name"] for s in tool_spans] == ["leaky"]

    # The failed tool call: error type and status, no message, no recorded exception
    failed = tool_spans[0]
    assert failed.status.status_code == StatusCode.ERROR
    assert failed.attributes["error.type"] == "RuntimeError"
    assert not failed.events and not failed.status.description

    # Nothing from the prompt, the arguments, the tool errors or the answer
    for s in finished:
        text = " ".join(f"{k}={v}" for k, v in s.attributes.items()) + str(s.status.description)
        assert SECRET not in text, s.name


async def test_run_compiled_has_a_run_span_and_no_llm_span(spans, tmp_path):
    plan = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"}
    path = tmp_path / "plan.sirx"
    await SIR(provider=FakeProvider(plan), enable_memory=False).compile("x", [search], path=path)
    spans()  # the compile spans
    _exporter.clear()

    await SIR.run_compiled(path, [search])
    names = [s.name for s in spans()]
    assert sorted(names) == ["sir.run", "sir.step", "sir.tool"]
    run = next(s for s in spans() if s.name == "sir.run")
    assert run.attributes["sir.compiled"] is True and run.attributes["sir.usage.llm_calls"] == 0
