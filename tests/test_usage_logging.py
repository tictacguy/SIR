"""Every run reports what it used, and log records carry the run id and event fields."""

from __future__ import annotations

import asyncio
import io
import json
import logging

import pytest

import sir
from sir import SIR, JsonFormatter, Limits, tool

from tests.conftest import FakeProvider, search


class CountingProvider(FakeProvider):
    """Reports 100 input and 20 output tokens per call."""

    async def generate(self, messages, **kwargs):
        text = await super().generate(messages, **kwargs)
        self._track_tokens(100, 20)
        return text


def make_sir(provider, **kwargs):
    kwargs.setdefault("enable_memory", False)
    kwargs.setdefault("enable_reasoning", False)
    return SIR(provider=provider, **kwargs)


@pytest.fixture(autouse=True)
def _short_retry_backoff(monkeypatch):
    real_sleep = asyncio.sleep

    async def sleep(delay, *args):
        return await real_sleep(0 if delay >= 1 else delay, *args)
    monkeypatch.setattr(asyncio, "sleep", sleep)


@pytest.fixture
def records():
    """Capture every record of the ``sir`` logger, at DEBUG."""
    captured: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record):
            captured.append(record)

    logger = logging.getLogger("sir")
    handler, level = Collect(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield captured
    logger.removeHandler(handler)
    logger.setLevel(level)


@tool
async def slow(text: str) -> str:
    """Wait a little, then echo."""
    await asyncio.sleep(0.05)
    return text


@tool
def broken(query: str) -> str:
    """Always fails."""
    raise RuntimeError("down")


async def test_usage_counts_planning_repair_and_reasoning():
    plan = {"s": [{"id": "s1", "t": "broken", "a": {"query": "x"}},
                  {"id": "s2", "t": "slow", "a": {"text": "y"}}], "fs": "s2", "nr": True}
    repair = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"}
    p = CountingProvider("not a graph", plan, repair, "answer")
    # Optimizer off: until #37 is fixed it drops the nr flag
    result = await make_sir(p, enable_reasoning=True, enable_optimizer=False).arun("x", [broken, slow, search])

    usage = result.usage
    # One failed planning attempt, the plan, the repair, the reasoning pass
    assert (usage.llm_calls, usage.input_tokens, usage.output_tokens) == (4, 400, 80)
    # broken, slow, then search in the repair graph
    assert usage.tool_calls == 3
    assert usage.tool_ms >= 50
    assert usage.llm_ms >= 0
    assert result.healed and result.final_result == "answer"


async def test_usage_without_llm_calls_in_run_compiled(tmp_path):
    plan = {"s": [{"id": "s1", "t": "slow", "a": {"text": "a"}}, {"id": "s2", "t": "slow", "a": {"text": "b"}}],
            "fs": "s2"}
    path = tmp_path / "task.sirx"
    await make_sir(FakeProvider(plan)).compile("x", [slow], path=path)

    result = await SIR.run_compiled(path, [slow])
    assert (result.usage.llm_calls, result.usage.tool_calls) == (0, 2)
    # Both steps run in parallel: tool time adds up, so it exceeds the wall time
    assert result.usage.tool_ms >= 100
    assert result.run_id


async def test_stream_reports_usage_on_the_final_result():
    plan = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"}
    items = [item async for item in make_sir(CountingProvider(plan)).arun_stream("x", [search])]

    final = items[-1]
    assert isinstance(final, sir.GraphResult)
    assert (final.usage.llm_calls, final.usage.input_tokens, final.usage.tool_calls) == (1, 100, 1)
    assert final.run_id


async def test_records_carry_the_run_id_and_events(records):
    plan = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}, {"id": "s2", "t": "broken", "a": {"query": "y"}}],
            "fs": "s1"}
    s = make_sir(CountingProvider(plan, plan), enable_healing=False)
    first = await s.arun("x", [search, broken])
    second = await s.arun("x", [search, broken])
    assert first.run_id != second.run_id

    mine = [r for r in records if r.sir_run_id == first.run_id]
    events = [r.sir_event for r in mine]
    assert events[0] == "llm.call" and events[-1] == "run.finished"
    assert "plan.ready" in events
    # Each step has an event, from inside the executor's tasks too
    steps = {r.sir_step_id: r for r in mine if r.sir_event == "step.finished"}
    assert steps["s1"].sir_status == "success" and steps["s1"].levelno == logging.DEBUG
    assert steps["s2"].sir_status == "failed" and steps["s2"].levelno == logging.INFO
    detail = next(r for r in mine if r.sir_event == "step.finished.detail")
    assert detail.levelno == logging.DEBUG and "down" in detail.sir_error
    # Records point at the code that logged them, not at the helper
    assert {r.module for r in mine} <= {"core", "executor"}

    finished = mine[-1]
    assert (finished.sir_steps, finished.sir_failed, finished.sir_llm_calls, finished.sir_input_tokens) == (2, 1, 1, 100)
    # Records outside a run have no run id
    logging.getLogger("sir").info("outside")
    assert records[-1].sir_run_id is None and records[-1].sir_event is None


async def test_failed_run_logs_usage_and_reraises(records):
    with pytest.raises(sir.BudgetExceededError):
        await make_sir(CountingProvider("not a graph", "not a graph"), llm_retries=5,
                       limits=Limits(max_llm_calls=2)).arun("x", [search])

    failed = [r for r in records if r.sir_event == "run.failed"]
    assert len(failed) == 1
    assert (failed[0].sir_error_type, failed[0].sir_llm_calls, failed[0].sir_input_tokens) == ("BudgetExceededError", 2, 200)
    assert failed[0].sir_run_id is not None


async def test_json_formatter_writes_one_object_per_line():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("sir")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        plan = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"}
        result = await make_sir(CountingProvider(plan)).arun("x", [search])
        try:
            raise ValueError("boom")
        except ValueError:
            logger.exception("with traceback")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)

    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    finished = next(line for line in lines if line["event"] == "run.finished")
    assert finished["run_id"] == result.run_id
    assert finished["level"] == "INFO" and finished["logger"] == "sir"
    assert finished["llm_calls"] == 1 and finished["output_tokens"] == 20
    assert finished["time"].endswith("+00:00")
    assert "ValueError: boom" in lines[-1]["exc_info"]


async def test_stream_closed_from_another_task_does_not_raise():
    plan = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}, {"id": "s2", "t": "upper", "a": {"text": "y"}}],
            "fs": "s1"}
    from tests.conftest import upper
    stream = make_sir(CountingProvider(plan)).arun_stream("x", [search, upper])
    await stream.__anext__()
    # The event loop closes abandoned generators from its own task
    await asyncio.create_task(stream.aclose())


async def test_content_is_logged_only_at_debug(records):
    secret = "CUSTOMER-4711"

    @tool
    def leaky(query: str) -> str:
        """Fails with data in the message."""
        raise RuntimeError(f"lookup failed for {secret}")

    # pydantic quotes the bad value in its error message
    bad_plan = {"s": [{"id": "s1", "t": "search", "a": secret}]}
    plan = {"s": [{"id": "s1", "t": "search", "a": {"query": secret}},
                  {"id": "s2", "t": "leaky", "a": {"query": "y"}}], "fs": "s1", "nr": True}
    p = CountingProvider(bad_plan, plan, f"The answer is {secret}")
    await make_sir(p, enable_reasoning=True, enable_optimizer=False, enable_healing=False).arun("x", [search, leaky])

    def text(r):
        return r.getMessage() + " " + " ".join(str(v) for k, v in vars(r).items() if k.startswith("sir_"))

    visible = [r for r in records if r.levelno >= logging.INFO]
    assert {"plan.attempt_failed", "step.finished", "reasoning.done", "run.finished"} <= {r.sir_event for r in visible}
    assert not [text(r) for r in visible if secret in text(r)]
    # The content is still there for whoever turns on DEBUG
    assert any(secret in text(r) for r in records if r.levelno == logging.DEBUG)
    details = {r.sir_event: r for r in records if r.sir_event and r.sir_event.endswith(".detail")}
    assert secret in details["plan.attempt_failed.detail"].sir_error
    assert secret in details["step.finished.detail"].sir_error
