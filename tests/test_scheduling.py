"""Steps start only after their dependencies have finished, and run once.

These tests record the real order of tool calls. Several use tools with side
effects (an email, a payment) because that is where running a step early or
twice does damage.
"""

from __future__ import annotations

import asyncio

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from sir import SIR, tool
from sir.executor import execute_graph
from sir.models import ActionGraph, Step, StepStatus

from tests.conftest import FakeProvider

events: list[str] = []


@pytest.fixture(autouse=True)
def _reset_events():
    events.clear()


def make_sir(provider, **kwargs):
    kwargs.setdefault("enable_memory", False)
    kwargs.setdefault("enable_reasoning", False)
    return SIR(provider=provider, **kwargs)


@tool
async def create_record(name: str) -> str:
    """Create a record (slow)."""
    events.append(f"start create {name}")
    await asyncio.sleep(0.05)
    events.append(f"end create {name}")
    return f"rec-{name}"


@tool
def send_email(to: str) -> str:
    """Send an email (side effect)."""
    events.append(f"email {to}")
    return "sent"


@tool
async def wait(name: str, ms: int) -> str:
    """Sleep for a while."""
    events.append(f"start {name}")
    await asyncio.sleep(ms / 1000)
    events.append(f"end {name}")
    return name


ORDER_ONLY_PLAN = {"s": [
    {"id": "s1", "t": "create_record", "a": {"name": "x"}},
    {"id": "s2", "t": "send_email", "a": {"to": "boss"}, "d": ["s1"]},
], "fs": "s2"}


@pytest.mark.parametrize("eager", [True, False])
async def test_ordering_only_dependency_runs_after_and_once(eager):
    # Issue #35: the email used to go out before the record existed, then again
    p = FakeProvider(ORDER_ONLY_PLAN)
    result = await make_sir(p, enable_speculation=eager).arun("create then email", [create_record, send_email])

    assert events == ["start create x", "end create x", "email boss"]
    assert [s.step_id for s in result.steps] == ["s1", "s2"]
    assert all(s.status == StepStatus.SUCCESS for s in result.steps)


@pytest.mark.parametrize("eager", [True, False])
async def test_data_dependency_runs_after_and_once(eager):
    p = FakeProvider({"s": [
        {"id": "s1", "t": "create_record", "a": {"name": "x"}},
        {"id": "s2", "t": "send_email", "a": {"to": "$s1.result"}, "d": ["s1"]},
    ], "fs": "s2"})
    await make_sir(p, enable_speculation=eager).arun("create then email", [create_record, send_email])

    assert events == ["start create x", "end create x", "email rec-x"]


async def test_eager_mode_starts_a_step_as_soon_as_its_own_dependencies_finish():
    plan = {"s": [
        {"id": "slow", "t": "wait", "a": {"name": "slow", "ms": 150}},
        {"id": "fast", "t": "wait", "a": {"name": "fast", "ms": 1}},
        {"id": "next", "t": "wait", "a": {"name": "next", "ms": 1}, "d": ["fast"]},
    ], "fs": "next"}
    await make_sir(FakeProvider(plan), enable_speculation=True).arun("x", [wait])
    assert events.index("end next") < events.index("end slow")

    events.clear()
    await make_sir(FakeProvider(plan), enable_speculation=False).arun("x", [wait])
    assert events.index("start next") > events.index("end slow")  # layer by layer


async def test_failed_dependency_means_the_dependent_step_never_runs():
    @tool
    def broken(name: str) -> str:
        """Always fails."""
        events.append("broken")
        raise RuntimeError("down")

    p = FakeProvider({"s": [
        {"id": "s1", "t": "broken", "a": {"name": "x"}},
        {"id": "s2", "t": "send_email", "a": {"to": "boss"}, "d": ["s1"]},
    ], "fs": "s2"})
    result = await make_sir(p, enable_healing=False).arun("x", [broken, send_email])

    assert events == ["broken"]
    assert {s.step_id: s.status for s in result.steps} == {"s1": StepStatus.FAILED, "s2": StepStatus.SKIPPED}


async def test_retries_repeat_only_the_failing_step(monkeypatch):
    attempts = []

    @tool
    def flaky(name: str) -> str:
        """Fails twice, then works."""
        attempts.append(name)
        events.append(f"flaky {len(attempts)}")
        if len(attempts) < 3:
            raise RuntimeError("try again")
        return "ok"

    async def no_sleep(_):
        return None
    monkeypatch.setattr("sir.executor.asyncio.sleep", no_sleep)

    p = FakeProvider({"s": [
        {"id": "s1", "t": "flaky", "a": {"name": "x"}, "r": 2},
        {"id": "s2", "t": "send_email", "a": {"to": "boss"}, "d": ["s1"]},
    ], "fs": "s2"})
    await make_sir(p, enable_healing=False).arun("x", [flaky, send_email])

    assert events == ["flaky 1", "flaky 2", "flaky 3", "email boss"]


async def test_healing_replays_the_dependent_step_once_after_the_repair():
    @tool
    def broken(name: str) -> str:
        """Always fails."""
        events.append("broken")
        raise RuntimeError("down")

    plan = {"s": [
        {"id": "s1", "t": "broken", "a": {"name": "x"}},
        {"id": "s2", "t": "send_email", "a": {"to": "boss"}, "d": ["s1"]},
    ], "fs": "s2"}
    repair = {"s": [{"id": "s1", "t": "create_record", "a": {"name": "x"}}], "fs": "s1"}
    result = await make_sir(FakeProvider(plan, repair)).arun("x", [broken, create_record, send_email])

    assert events == ["broken", "start create x", "end create x", "email boss"]
    assert result.healed


async def test_foreach_calls_each_item_once():
    p = FakeProvider({"s": [
        {"id": "s1", "t": "create_record", "a": {"name": "$item"}, "f": ["a", "b", "c"]},
        {"id": "s2", "t": "send_email", "a": {"to": "boss"}, "d": ["s1"]},
    ], "fs": "s2"})
    await make_sir(p).arun("x", [create_record, send_email])

    assert sorted(e for e in events if e.startswith("end create")) == ["end create a", "end create b", "end create c"]
    assert events.count("email boss") == 1
    assert events[-1] == "email boss"


async def test_cancelling_a_run_cancels_running_steps_and_leaves_no_tasks():
    cancelled = []

    @tool
    async def long_call(name: str) -> str:
        """Runs for a long time."""
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(name)
            raise
        return name

    p = FakeProvider({"s": [
        {"id": "s1", "t": "long_call", "a": {"name": "a"}},
        {"id": "s2", "t": "long_call", "a": {"name": "b"}},
        {"id": "s3", "t": "send_email", "a": {"to": "boss"}, "d": ["s1", "s2"]},
    ], "fs": "s3"})
    before = asyncio.all_tasks()
    run = asyncio.create_task(make_sir(p).arun("x", [long_call, send_email]))
    await asyncio.sleep(0.05)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert sorted(cancelled) == ["a", "b"]
    assert events == []
    assert asyncio.all_tasks() - before - {asyncio.current_task()} == set()


# ── Property: on random DAGs no step starts before its dependencies ──

@st.composite
def random_dags(draw):
    n = draw(st.integers(min_value=1, max_value=8))
    steps = []
    for i in range(n):
        deps = draw(st.lists(st.integers(min_value=0, max_value=i - 1), unique=True, max_size=3)) if i else []
        data_dep = draw(st.sampled_from([None, *deps])) if deps else None
        steps.append({
            "id": f"s{i}",
            "deps": [f"s{d}" for d in deps],
            "after": f"$s{data_dep}.result" if data_dep is not None else "",
            "ms": draw(st.sampled_from([0, 1, 3])),
            "fail": draw(st.booleans()) if draw(st.integers(0, 4)) == 0 else False,
        })
    return steps


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dag=random_dags(), eager=st.booleans())
def test_no_step_starts_before_its_dependencies_finish(dag, eager):
    log: list[tuple[str, str]] = []

    @tool
    async def work(name: str, ms: int, fail: bool, after: str = "") -> str:
        """Record start and end."""
        log.append(("start", name))
        await asyncio.sleep(ms / 1000)
        log.append(("end", name))
        if fail:
            raise RuntimeError("planned failure")
        return name

    graph = ActionGraph(steps=[
        Step(id=s["id"], tool="work", args={"name": s["id"], "ms": s["ms"], "fail": s["fail"], "after": s["after"]},
             depends_on=s["deps"])
        for s in dag
    ], final_step=dag[-1]["id"])
    result = asyncio.run(execute_graph(graph, {"work": work}, "p", enable_speculation=eager))

    starts = [name for kind, name in log if kind == "start"]
    assert len(starts) == len(set(starts)), "a step ran more than once"
    position = {(kind, name): i for i, (kind, name) in enumerate(log)}
    status = {sr.step_id: sr.status for sr in result.steps}
    for s in dag:
        if s["id"] not in starts:
            continue
        for dep in s["deps"]:
            assert ("end", dep) in position, f"{s['id']} started although {dep} never ran"
            assert position[("end", dep)] < position[("start", s["id"])], f"{s['id']} started before {dep} ended"
            assert status[dep] == StepStatus.SUCCESS, f"{s['id']} ran although {dep} failed"
    # A step runs if and only if all its dependencies succeeded
    for s in dag:
        should_run = all(status[d] == StepStatus.SUCCESS for d in s["deps"])
        assert (s["id"] in starts) == should_run
