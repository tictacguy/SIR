"""The two plan shapes the parser repairs, and the shapes it still rejects."""

from __future__ import annotations

import json
import logging

import pytest
from pydantic import ValidationError

from sir import SIR
from sir.graph import parse_graph

from tests.conftest import FakeProvider, search


@pytest.fixture
def repairs(caplog):
    caplog.set_level(logging.INFO, logger="sir")
    return lambda: [r.sir_repair for r in caplog.records if getattr(r, "sir_event", None) == "plan.repaired"]


def parse(plan):
    return parse_graph(json.dumps(plan))


def test_bare_step_becomes_a_plan_of_one_step(repairs):
    graph = parse({"t": "search", "a": {"query": "Lisbon"}})
    assert [(s.id, s.tool, s.args) for s in graph.steps] == [("s1", "search", {"query": "Lisbon"})]
    assert graph.final_step == "s1"
    assert repairs() == ["bare_step"]


def test_bare_step_keeps_root_keys_at_the_root(repairs):
    graph = parse({"t": "search", "a": {"query": "x"}, "nr": True, "needs_reasoning": True, "id": "s4"})
    assert graph.needs_reasoning is True
    assert [s.id for s in graph.steps] == ["s4"]
    assert repairs() == ["bare_step"]


def test_numeric_ids_dependencies_and_final_step_become_sN(repairs):
    graph = parse({"s": [{"id": 1, "t": "search", "a": {}}, {"id": 2, "t": "search", "a": {}, "d": [1]}], "fs": 2})
    assert [(s.id, s.depends_on) for s in graph.steps] == [("s1", []), ("s2", ["s1"])]
    assert graph.final_step == "s2"
    assert repairs() == ["numeric_ids"]


def test_both_repairs_on_one_plan(repairs):
    graph = parse({"t": "search", "a": {}, "id": 3, "fs": 3})
    assert (graph.steps[0].id, graph.final_step) == ("s3", "s3")
    assert repairs() == ["bare_step", "numeric_ids"]


def test_well_formed_plans_are_not_repaired(repairs):
    parse({"s": [{"id": "s1", "t": "search", "a": {}}], "fs": "s1"})
    assert repairs() == []


@pytest.mark.parametrize("raw", [
    {"a": {"query": "x"}},                          # no tool: not a step
    {"s": [{"t": "search", "a": {}}]},              # step without id inside a plan
    {"s": [{"id": 1.5, "t": "search", "a": {}}]},   # float id
    {"s": [{"id": True, "t": "search", "a": {}}]},  # bool id
    {"steps": "s1"},                                # steps not a list
    # several bare steps, as a list or one after another: repairing would keep only the first
    [{"t": "search", "a": {"query": "a"}}, {"t": "search", "a": {"query": "b"}}],
    '{"t": "search", "a": {"query": "a"}}\n{"t": "search", "a": {"query": "b"}}',
])
def test_other_malformed_plans_are_still_rejected(raw, repairs):
    with pytest.raises((ValidationError, KeyError, AttributeError)):
        parse_graph(raw if isinstance(raw, str) else json.dumps(raw))
    assert repairs() == []


def test_a_single_bare_step_in_a_list_or_in_text_is_repaired(repairs):
    assert len(parse_graph(json.dumps([{"t": "search", "a": {}}])).steps) == 1
    assert len(parse_graph('Plan: {"t": "search", "a": {"query": "x"}} done').steps) == 1
    assert repairs() == ["bare_step", "bare_step"]


async def test_a_bare_step_plan_runs_and_the_event_has_no_content(caplog):
    caplog.set_level(logging.INFO, logger="sir")
    secret = "CUSTOMER-4711"
    result = await SIR(provider=FakeProvider({"t": "search", "a": {"query": secret}}), enable_memory=False,
                       enable_reasoning=False).arun("x", [search])
    assert result.final_result == f"result for {secret}"
    repaired = [r for r in caplog.records if getattr(r, "sir_event", None) == "plan.repaired"]
    assert [r.sir_repair for r in repaired] == ["bare_step"]
    assert repaired[0].levelno == logging.INFO and repaired[0].sir_run_id == result.run_id
    assert secret not in repaired[0].getMessage()
