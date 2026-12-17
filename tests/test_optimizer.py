"""Graph optimizer passes."""

from __future__ import annotations

from sir.models import ActionGraph, Step
from sir.optimizer import optimize_graph


def test_duplicate_merge_with_an_inline_foreach_list():
    # Merging duplicates rewrote every foreach as if it were a "$sN" string,
    # and crashed on an inline list
    graph = ActionGraph(steps=[
        Step(id="s1", tool="search", args={"query": "x"}),
        Step(id="s2", tool="search", args={"query": "x"}),
        Step(id="s3", tool="upper", args={"text": "$item"}, foreach=["a", "b"]),
        Step(id="s4", tool="upper", args={"text": "$s2.result"}),
        Step(id="s5", tool="upper", args={"text": "$item"}, foreach="$s2.result"),
    ], final_step="s4")

    optimized, applied = optimize_graph(graph, {"search", "upper"})

    by_id = {s.id: s for s in optimized.steps}
    assert "s2" not in by_id
    assert by_id["s3"].foreach == ["a", "b"]
    assert by_id["s4"].args == {"text": "$s1.result"}
    assert by_id["s5"].foreach == "$s1.result"
    assert any(a.startswith("duplicate_merge") for a in applied)
