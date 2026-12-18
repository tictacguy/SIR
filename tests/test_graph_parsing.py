"""Parsing the planner's output when the model writes text around the JSON graph."""

from __future__ import annotations

import json

import pytest

from sir.graph import GraphValidationError, parse_graph

GRAPH = {"s": [{"id": "s1", "t": "get_office", "a": {"employee": "alice"}},
               {"id": "s2", "t": "get_weather", "a": {"city": "$s1.result"}, "d": ["s1"]}], "fs": "s2"}


def _tools(g):
    return [(s.tool, s.args) for s in g.steps]


def test_plain_json():
    assert _tools(parse_graph(json.dumps(GRAPH)))[0] == ("get_office", {"employee": "alice"})


def test_reasoning_block_with_partial_json_before_the_graph():
    # What qwen3 returns through Ollama even with thinking turned off: a reasoning
    # block that quotes fragments of the plan, then the real graph.
    raw = (
        "Okay, let's see. First I call get_office with {\"employee\": \"alice\"}.\n"
        "Then get_weather with {\"city\": \"$s1.result\"}. The step looks like "
        "{\"id\":\"s1\",\"t\":\"get_office\"} and the output must be compact.\n"
        "</think>\n\n" + json.dumps(GRAPH)
    )
    g = parse_graph(raw)
    assert _tools(g) == [("get_office", {"employee": "alice"}), ("get_weather", {"city": "$s1.result"})]
    assert g.final_step == "s2"


def test_explicit_think_tags_and_code_fence():
    raw = "<think>maybe {\"s\": []} is wrong</think>\n```json\n" + json.dumps(GRAPH) + "\n```"
    assert len(parse_graph(raw).steps) == 2


def test_prose_after_the_graph():
    raw = "Here is the plan:\n" + json.dumps(GRAPH) + "\nIt runs s1 then s2 {as requested}."
    assert len(parse_graph(raw).steps) == 2


def test_graph_using_long_keys():
    raw = "noise {\"x\": 1} " + json.dumps({"steps": [{"id": "s1", "tool": "t", "args": {}}], "final_step": "s1"})
    assert parse_graph(raw).steps[0].tool == "t"


def test_no_graph_at_all():
    with pytest.raises(GraphValidationError):
        parse_graph("I could not find a plan.")


def test_braces_inside_strings_do_not_split_the_graph():
    g = {"s": [{"id": "s1", "t": "calculate", "a": {"expression": "f(}{) \"quoted\""}}], "fs": "s1"}
    raw = "Plan below.\n" + json.dumps(g) + "\nDone."
    assert parse_graph(raw).steps[0].args["expression"] == "f(}{) \"quoted\""
