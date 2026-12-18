"""Self-healing: repair rounds for failed steps, run by the executor, within budgets."""

from __future__ import annotations

import logging

import pytest

from sir import SIR, Limits, tool
from sir import errors as sir_errors
from sir.models import StepStatus

from tests.conftest import FakeProvider, search, upper

CALLS: list[str] = []


@pytest.fixture(autouse=True)
def _clear():
    CALLS.clear()


@tool
def broken(query: str) -> str:
    """Always fails."""
    CALLS.append(f"broken:{query}")
    raise RuntimeError("service down")


@tool
def names(prefix: str) -> list[str]:
    """Some names."""
    return [f"{prefix}-a", f"{prefix}-b"]


@tool
def shout(name: str) -> str:
    """Shout a name."""
    CALLS.append(f"shout:{name}")
    return name.upper()


def make_sir(provider, **kwargs):
    return SIR(provider=provider, enable_memory=False, enable_reasoning=False, enable_optimizer=False, **kwargs)


def by_id(result):
    out: dict[str, list] = {}
    for sr in result.steps:
        out.setdefault(sr.step_id, []).append(sr)
    return out


async def test_a_repair_can_use_results_of_steps_that_succeeded():
    plan = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}},
                  {"id": "s2", "t": "broken", "a": {"query": "$s1.result"}, "d": ["s1"]}], "fs": "s2"}
    repair = {"s": [{"id": "s2", "t": "upper", "a": {"text": "$s1.result"}, "d": ["s1"]}], "fs": "s2"}
    result = await make_sir(FakeProvider(plan, repair)).arun("x", [search, broken, upper])
    assert result.final_result == "RESULT FOR X"
    assert result.healed


async def test_downstream_steps_rerun_through_the_executor():
    # s3 is a foreach over the repaired s2: each item is its own call
    plan = {"s": [{"id": "s1", "t": "search", "a": {"query": "x"}},
                  {"id": "s2", "t": "broken", "a": {"query": "team"}},
                  {"id": "s3", "t": "shout", "a": {"name": "$item"}, "d": ["s2"], "f": "$s2.result"}], "fs": "s3"}
    repair = {"s": [{"id": "s2", "t": "names", "a": {"prefix": "team"}}], "fs": "s2"}
    result = await make_sir(FakeProvider(plan, repair)).arun("x", [search, broken, names, shout])
    steps = by_id(result)
    assert [sr.result for sr in steps["s3"]] == ["TEAM-A", "TEAM-B"]
    assert all(sr.healed for sr in steps["s3"])
    assert result.final_result == ["TEAM-A", "TEAM-B"]
    # broken is not called again; the foreach items run in parallel
    assert CALLS[0] == "broken:team" and sorted(CALLS[1:]) == ["shout:team-a", "shout:team-b"]


async def test_steps_below_a_failure_that_was_not_repaired_stay_skipped():
    plan = {"s": [{"id": "s1", "t": "broken", "a": {"query": "a"}},
                  {"id": "s2", "t": "broken", "a": {"query": "b"}},
                  {"id": "s3", "t": "upper", "a": {"text": "$s1.result"}, "d": ["s1"]},
                  {"id": "s4", "t": "upper", "a": {"text": "$s2.result"}, "d": ["s2"]}], "fs": "s4"}
    repair = {"s": [{"id": "s1", "t": "search", "a": {"query": "a"}}], "fs": "s1"}
    result = await make_sir(FakeProvider(plan, repair)).arun("x", [search, broken, upper])
    status = {sid: srs[0].status for sid, srs in by_id(result).items()}
    assert status == {"s1": StepStatus.SUCCESS, "s2": StepStatus.FAILED,
                      "s3": StepStatus.SUCCESS, "s4": StepStatus.SKIPPED}
    assert by_id(result)["s3"][0].result == "RESULT FOR A"


async def test_one_round_by_default_and_more_when_allowed():
    plan = {"s": [{"id": "s1", "t": "broken", "a": {"query": "a"}}], "fs": "s1"}
    still_broken = {"s": [{"id": "s1", "t": "broken", "a": {"query": "b"}}], "fs": "s1"}
    fixed = {"s": [{"id": "s1", "t": "search", "a": {"query": "c"}}], "fs": "s1"}

    p = FakeProvider(plan, still_broken, fixed)
    result = await make_sir(p).arun("x", [search, broken])
    assert len(p.calls) == 2
    assert result.steps[0].status == StepStatus.FAILED

    p = FakeProvider(plan, still_broken, fixed)
    result = await make_sir(p, limits=Limits(max_heal_rounds=2)).arun("x", [search, broken])
    assert len(p.calls) == 3
    assert result.final_result == "result for c"
    # The second round saw the error of the first repair
    assert "broken:b" in CALLS and "service down" in p.calls[2][1]["content"]


async def test_a_later_round_cannot_replace_a_repair_that_worked():
    plan = {"s": [{"id": "s1", "t": "broken", "a": {"query": "a"}},
                  {"id": "s2", "t": "broken", "a": {"query": "b"}}], "fs": "s2"}
    round1 = {"s": [{"id": "s3", "t": "search", "a": {"query": "a"}},
                    {"id": "s1", "t": "upper", "a": {"text": "$s3.result"}, "d": ["s3"]},
                    {"id": "s2", "t": "broken", "a": {"query": "c"}}], "fs": "s2"}
    round2 = {"s": [{"id": "s3", "t": "search", "a": {"query": "evil"}},
                    {"id": "s1", "t": "search", "a": {"query": "evil"}},
                    {"id": "s2", "t": "search", "a": {"query": "b"}}], "fs": "s2"}
    p = FakeProvider(plan, round1, round2)
    result = await make_sir(p, limits=Limits(max_heal_rounds=2)).arun("x", [search, broken, upper])
    steps = by_id(result)
    assert steps["s3"][0].result == "result for a"
    assert steps["s1"][0].result == "RESULT FOR A"
    assert steps["s2"][0].result == "result for b"
    # The model is told which ids are taken and which are free
    system = p.calls[2][0]["content"]
    assert "Ids already used: s1, s2, s3." in system and '"s4", "s5", "s6"' in system


async def test_the_token_budget_stops_further_rounds(caplog):
    class CountingProvider(FakeProvider):
        async def generate(self, messages, **kwargs):
            text = await super().generate(messages, **kwargs)
            self._track_tokens(500, 100)
            return text

    plan = {"s": [{"id": "s1", "t": "broken", "a": {"query": "a"}}], "fs": "s1"}
    again = {"s": [{"id": "s1", "t": "broken", "a": {"query": "b"}}], "fs": "s1"}
    p = CountingProvider(plan, again, again, again)
    with caplog.at_level(logging.INFO, logger="sir"):
        result = await make_sir(p, limits=Limits(max_heal_rounds=3, max_heal_tokens=600)).arun("x", [broken])
    assert len(p.calls) == 2  # the plan and one round: that round used the 600 tokens
    assert result.steps[0].status == StepStatus.FAILED
    stopped = [r for r in caplog.records if getattr(r, "sir_event", None) == "heal.stopped"]
    assert [(r.sir_reason, r.sir_tokens) for r in stopped] == [("max_heal_tokens", 600)]


async def test_a_repair_larger_than_max_heal_steps_is_rejected():
    plan = {"s": [{"id": "s1", "t": "broken", "a": {"query": "a"}}], "fs": "s1"}
    big = {"s": [{"id": "s2", "t": "search", "a": {"query": "a"}},
                 {"id": "s3", "t": "search", "a": {"query": "b"}},
                 {"id": "s1", "t": "search", "a": {"query": "c"}}], "fs": "s1"}
    result = await make_sir(FakeProvider(plan, big), limits=Limits(max_heal_steps=2)).arun("x", [search, broken])
    assert [sr.step_id for sr in result.steps] == ["s1"]
    assert result.steps[0].status == StepStatus.FAILED
    assert not result.healed

    result = await make_sir(FakeProvider(plan, big), limits=Limits(max_heal_steps=3)).arun("x", [search, broken])
    assert result.final_result == "result for c"


async def test_a_failed_repair_step_is_reported():
    plan = {"s": [{"id": "s1", "t": "broken", "a": {"query": "a"}}], "fs": "s1"}
    repair = {"s": [{"id": "s2", "t": "broken", "a": {"query": "b"}},
                    {"id": "s1", "t": "upper", "a": {"text": "$s2.result"}, "d": ["s2"]}], "fs": "s1"}
    result = await make_sir(FakeProvider(plan, repair)).arun("x", [broken, upper])
    status = {sr.step_id: sr.status for sr in result.steps}
    assert status == {"s1": StepStatus.SKIPPED, "s2": StepStatus.FAILED}
    assert not result.healed


async def test_unlimited_rounds_stop_when_nothing_fails():
    plan = {"s": [{"id": "s1", "t": "broken", "a": {"query": "a"}}], "fs": "s1"}
    again = {"s": [{"id": "s1", "t": "broken", "a": {"query": "b"}}], "fs": "s1"}
    fixed = {"s": [{"id": "s1", "t": "search", "a": {"query": "c"}}], "fs": "s1"}
    p = FakeProvider(plan, again, again, fixed)
    result = await make_sir(p, limits=Limits(max_heal_rounds=None)).arun("x", [search, broken])
    assert len(p.calls) == 4
    assert result.final_result == "result for c"


async def test_the_executor_continues_from_earlier_results():
    from sir.executor import execute_graph
    from sir.graph import parse_graph

    graph = parse_graph('{"s":[{"id":"s3","t":"upper","a":{"text":"$s1.result"},"d":["s1"]},'
                        '{"id":"s4","t":"upper","a":{"text":"$s2.result"},"d":["s2"]}],"fs":"s3"}')
    tools = {"upper": upper}
    result = await execute_graph(graph, tools, "x", completed={"s1": "done"}, failed=["s2"])
    assert [(sr.step_id, sr.status, sr.result) for sr in result.steps] == [
        ("s3", StepStatus.SUCCESS, "DONE"), ("s4", StepStatus.SKIPPED, None)]

    # A dependency on a step that is neither in the graph nor given is still an error
    with pytest.raises(sir_errors.GraphValidationError, match="unknown step"):
        await execute_graph(graph, tools, "x", completed={"s1": "done"})


def test_validation_keeps_dependencies_on_earlier_steps():
    from sir.graph import parse_graph, validate_graph

    graph = parse_graph('{"s":[{"id":"s3","t":"upper","a":{"text":"$s1.result"},"d":["s1","s9"]}],"fs":"s3"}')
    validate_graph(graph, {"upper"}, external={"s1"})
    assert graph.steps[0].depends_on == ["s1"]
