"""Graph handling on random plans: validation, topological order, references, deterministic runs."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from sir import SIR, tool
from sir.errors import GraphValidationError
from sir.executor import execute_graph
from sir.graph import parse_graph, resolve_refs, topological_sort, validate_graph
from sir.models import ActionGraph, Step, StepStatus

from tests.conftest import FakeProvider

TOOLS = {"search", "upper"}
IDS = [f"s{i}" for i in range(6)]


# ── Regressions ─────────────────────────────────────────────────────

def test_repeated_dependency_counts_once():
    # Issue #45
    graph = parse_graph(json.dumps({"s": [
        {"id": "s1", "t": "search", "a": {}},
        {"id": "s2", "t": "search", "a": {}, "d": ["s1", "s1"]},
    ]}))
    assert [[s.id for s in layer] for layer in topological_sort(graph.steps)] == [["s1"], ["s2"]]
    validate_graph(graph, TOOLS)
    assert graph.steps[1].depends_on == ["s1"]


def test_dependency_on_a_removed_step_is_dropped():
    # Issue #46
    graph = parse_graph(json.dumps({"s": [
        {"id": "s1", "t": "unknown_tool", "a": {}},
        {"id": "s2", "t": "search", "a": {}, "d": ["s1"]},
    ]}))
    validate_graph(graph, TOOLS)
    assert [(s.id, s.depends_on) for s in graph.steps] == [("s2", [])]


def test_unknown_dependency_and_cycle_are_typed_errors_naming_the_steps():
    steps = [Step(id="s1", tool="search"), Step(id="s2", tool="search", depends_on=["s9"])]
    with pytest.raises(GraphValidationError, match="'s2' depends on unknown step.*s9"):
        topological_sort(steps)
    cycle = [Step(id="s1", tool="search", depends_on=["s2"]), Step(id="s2", tool="search", depends_on=["s1"])]
    with pytest.raises(GraphValidationError, match="cycle; steps that cannot run: s1, s2"):
        topological_sort(cycle)


# ── Validation and topological order on random plans ────────────────

@st.composite
def raw_plans(draw):
    """Plans as a model might write them: duplicates, unknown tools, cycles, repeats."""
    steps = []
    for _ in range(draw(st.integers(min_value=0, max_value=8))):
        deps = draw(st.lists(st.sampled_from([*IDS, "s9", "x"]), max_size=4))  # repeats allowed
        alts = draw(st.lists(st.sampled_from(["search", "upper", "missing"]), max_size=2))
        steps.append({
            "id": draw(st.sampled_from(IDS)),
            "t": draw(st.sampled_from(["search", "upper", "missing"])),
            "a": {"query": draw(st.sampled_from(["q", *(f"${i}.result" for i in IDS)]))},
            "d": deps,
            "alt": [{"t": t, "a": {}} for t in alts],
        })
    plan = {"s": steps}
    if draw(st.booleans()):
        plan["fs"] = draw(st.sampled_from([*IDS, "s9"]))
    return plan


@settings(max_examples=300, deadline=None)
@given(plan=raw_plans())
def test_validated_graphs_are_well_formed(plan):
    graph = parse_graph(json.dumps(plan))
    try:
        validate_graph(graph, TOOLS)
    except GraphValidationError:
        # Only when nothing valid is left
        assert all(s["t"] not in TOOLS for s in plan["s"])
        return

    ids = [s.id for s in graph.steps]
    assert len(ids) == len(set(ids))
    assert graph.final_step in ids
    for s in graph.steps:
        assert s.tool in TOOLS
        assert all(a.tool in TOOLS for a in s.alternatives)
        assert len(s.depends_on) == len(set(s.depends_on))
        assert set(s.depends_on) <= set(ids) - {s.id}

    layers = topological_sort(graph.steps)
    flat = [s.id for layer in layers for s in layer]
    assert sorted(flat) == sorted(ids)
    layer_of = {s.id: n for n, layer in enumerate(layers) for s in layer}
    for s in graph.steps:
        assert all(layer_of[d] < layer_of[s.id] for d in s.depends_on)
    # Within a layer, plan order
    for layer in layers:
        assert [s.id for s in layer] == [i for i in ids if i in {s.id for s in layer}]


# ── References ──────────────────────────────────────────────────────

values = st.one_of(st.none(), st.integers(), st.text(max_size=5), st.lists(st.integers(), max_size=3))


@settings(max_examples=200, deadline=None)
@given(results=st.dictionaries(st.sampled_from(IDS), values), ref=st.sampled_from(IDS),
       suffix=st.sampled_from(["", ".result"]))
def test_references_resolve_to_results(results, ref, suffix):
    token = f"${ref}{suffix}"
    args = {"whole": token, "inside": f"<{token}>", "nested": [{"x": token}], "plain": "no ref", "n": 3}
    out = resolve_refs(args, results)

    value = results.get(ref)
    if value is None:
        # Unknown or empty results leave the reference as written
        assert out == args
    else:
        assert out["whole"] == value
        assert out["inside"] == f"<{value}>"
        assert out["nested"] == [{"x": value}]
    assert (out["plain"], out["n"]) == ("no ref", 3)


# ── Deterministic runs ──────────────────────────────────────────────

@st.composite
def dags(draw):
    n = draw(st.integers(min_value=1, max_value=7))
    steps = []
    for i in range(n):
        deps = draw(st.lists(st.integers(min_value=0, max_value=i - 1), max_size=3)) if i else []  # repeats allowed
        kind = draw(st.sampled_from(["plain", "plain", "foreach", "alt"]))
        steps.append({"i": i, "deps": deps, "kind": kind, "fail": draw(st.integers(0, 5)) == 0})
    order = draw(st.permutations(range(n)))  # plan order need not follow dependencies
    return [steps[k] for k in order]


def build(dag):
    steps = []
    for s in dag:
        sid = f"s{s['i']}"
        data = f"$s{s['deps'][0]}.result" if s["deps"] else ""
        args = {"name": sid, "after": data, "fail": s["fail"]}
        extra: dict[str, Any] = {}
        if s["kind"] == "foreach":
            extra = {"foreach": ["a", "b", "c"], "args": {**args, "name": f"{sid}:$item"}}
        elif s["kind"] == "alt":
            extra = {"alternatives": [{"tool": "work", "args": {**args, "name": f"{sid}-alt", "fail": False}}]}
        steps.append(Step.model_validate({"id": sid, "tool": "work", "args": args,
                                          "depends_on": [f"s{d}" for d in s["deps"]], **extra}))
    return ActionGraph(steps=steps, final_step=steps[-1].id)


async def run_once(graph, delays):
    calls: list[tuple[str, str]] = []
    callbacks: list[str] = []
    active = 0

    @tool
    async def work(name: str, after: Any = "", fail: bool = False) -> str:
        """Record the call."""
        nonlocal active
        active += 1
        assert active == 1, "deterministic mode ran two tool calls at once"
        calls.append((name, after))
        await asyncio.sleep(next(delays))
        active -= 1
        if fail:
            raise RuntimeError("planned failure")
        return f"out:{name}"

    async def on_step(sr):
        callbacks.append(f"{sr.step_id}:{sr.status.value}")

    result = await execute_graph(graph, {"work": work}, "p", on_step=on_step, deterministic=True)
    return calls, callbacks, [(sr.step_id, sr.status, sr.result) for sr in result.steps]


def expected_order(graph):
    """The first step in plan order whose dependencies have finished, one at a time."""
    pending, done, order = list(graph.steps), set(), []
    while pending:
        step = next(s for s in pending if set(s.depends_on) <= done)
        pending.remove(step)
        done.add(step.id)
        order.append(step.id)
    return order


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dag=dags(), seed_a=st.lists(st.sampled_from([0, 0.001, 0.003]), min_size=40, max_size=40),
       seed_b=st.lists(st.sampled_from([0, 0.001, 0.003]), min_size=40, max_size=40))
def test_deterministic_mode_gives_the_same_run_whatever_the_timing(dag, seed_a, seed_b):
    graph = build(dag)
    first = asyncio.run(run_once(graph, iter(seed_a * 3)))
    second = asyncio.run(run_once(graph, iter(seed_b * 3)))
    assert first == second

    calls, _, steps = first
    # Steps start in the documented order, skipping those whose dependency failed
    status = {sid: st for sid, st, _ in steps}
    started = list(dict.fromkeys(name.split(":")[0].removesuffix("-alt") for name, _ in calls))
    assert started == [sid for sid in expected_order(graph) if status[sid] != StepStatus.SKIPPED]
    # Data references carry the result of the dependency
    # (a foreach step passes the list of its successful items)
    by_step: dict[str, list] = {}
    for sid, st_, res in steps:
        by_step.setdefault(sid, []).append(res if st_ == StepStatus.SUCCESS else None)
    results = {sid: [r for r in rs if r is not None] if len(rs) > 1 else rs[0] for sid, rs in by_step.items()}
    first_dep = {f"s{s['i']}": f"s{s['deps'][0]}" for s in dag if s["deps"]}
    for name, after in calls:
        sid = name.split(":")[0].removesuffix("-alt")
        assert after == (results[first_dep[sid]] if sid in first_dep else "")


async def test_deterministic_alternatives_try_in_declared_order():
    calls = []

    @tool
    async def flaky(name: str) -> str:
        """Fails for the primary."""
        calls.append(name)
        if name == "primary":
            raise RuntimeError("down")
        return name

    graph = ActionGraph(steps=[Step(id="s1", tool="flaky", args={"name": "primary"}, alternatives=[
        {"tool": "flaky", "args": {"name": "alt1"}}, {"tool": "flaky", "args": {"name": "alt2"}}])])
    result = await execute_graph(graph, {"flaky": flaky}, "p", deterministic=True)
    assert calls == ["primary", "alt1"]
    assert result.final_result == "alt1"


async def test_sir_and_run_compiled_pass_the_flag(tmp_path):
    seen = []

    @tool
    async def work(name: str) -> str:
        """Record the call."""
        seen.append(name)
        await asyncio.sleep(0.01 if name == "a" else 0)
        return name

    plan = {"s": [{"id": "s1", "t": "work", "a": {"name": "a"}}, {"id": "s2", "t": "work", "a": {"name": "b"}}],
            "fs": "s2"}
    sir = SIR(provider=FakeProvider(plan, plan), enable_memory=False, enable_reasoning=False, deterministic=True)
    await sir.arun("x", [work])
    assert seen == ["a", "b"]

    path = tmp_path / "plan.sirx"
    await sir.compile("x", [work], path=path)
    seen.clear()
    await SIR.run_compiled(path, [work], deterministic=True)
    assert seen == ["a", "b"]


# ── Same order under every hash seed ────────────────────────────────

SCRIPT = textwrap.dedent("""
    import asyncio, json
    from sir import tool
    from sir.executor import execute_graph
    from sir.graph import parse_graph, topological_sort, validate_graph

    calls = []

    @tool
    async def work(name: str) -> str:
        \"\"\"Record the call.\"\"\"
        calls.append(name)
        return name

    names = ["fetch", "alpha", "zeta", "mid", "beta", "omega", "kappa"]
    plan = {"s": [{"id": n, "t": "work", "a": {"name": n}, "d": ["fetch", "fetch"] if n != "fetch" else []}
                  for n in names]}
    graph = parse_graph(json.dumps(plan))
    validate_graph(graph, {"work"})
    layers = [[s.id for s in layer] for layer in topological_sort(graph.steps)]
    asyncio.run(execute_graph(graph, {"work": work}, "p", deterministic=True))
    print(json.dumps([layers, calls]))
""")


def test_order_does_not_depend_on_the_hash_seed():
    root = Path(__file__).resolve().parent.parent
    outputs = set()
    for seed in ["0", "1", "2", "12345"]:
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(root)}
        out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, cwd=root, capture_output=True, text=True,
                             check=True)
        outputs.add(out.stdout.strip())
    assert len(outputs) == 1
    layers, calls = json.loads(outputs.pop())
    assert layers == [["fetch"], ["alpha", "zeta", "mid", "beta", "omega", "kappa"]]
    assert calls == ["fetch", "alpha", "zeta", "mid", "beta", "omega", "kappa"]
