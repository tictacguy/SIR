"""Self-Healing DAGs: targeted micro-DAG repair for failed branches.

When steps fail, SIR asks the model for a small repair graph that replaces
only the failed steps. The repair runs on top of the results so far, and the
steps below the repaired ones run again as planned. ``SIR`` repeats this in
rounds, within ``Limits.max_heal_rounds``, ``max_heal_steps`` and
``max_heal_tokens``.
"""

from __future__ import annotations

import json
import re
import logging
from typing import Any

from sir.prompt import fence_tool_data
from sir.models import ActionGraph, GraphResult, Step, StepResult, StepStatus
from sir.tool import ToolSpec

logger = logging.getLogger("sir")

_HEAL_SYSTEM = """\
You are SIR-Heal, a repair engine. A DAG execution had failures. \
Generate a MINIMAL micro-DAG that replaces ONLY the failed steps to produce their expected outputs.

Available tools: {tools_json}

Failed steps to repair:
{failed}

Downstream steps that need the repaired outputs:
{downstream}

Output ONLY valid compact JSON, same format as SIR:
{{"s":[{{"id":"<same id as failed step>","t":"<tool>","a":{{}}}}],"fs":"<final>"}}

Rules:
- Reuse the SAME step IDs as the failed steps so downstream refs still work.
- You may add NEW intermediate steps. Give them new ids: {new_ids}, and so on.
- Ids already used: {used_ids}. Do not reuse the id of a step that did not fail: such steps are discarded.
- Use $sN.result to reference already-succeeded steps.
- Minimise steps. Do NOT re-plan the entire graph.
- Output MUST be compact JSON, no markdown, no explanation.
- {data_note}\
"""


def compile_heal_prompt(
    tools: list[ToolSpec],
    result: GraphResult,
    graph: ActionGraph,
) -> list[dict[str, str]] | None:
    """Build a healing prompt from execution results. Returns None if nothing to heal.

    ``graph`` is the plan as it stands, with the repairs of earlier rounds.
    """
    failed = [sr for sr in result.steps if sr.status == StepStatus.FAILED]
    if not failed:
        return None

    succeeded, _ = heal_state(result, graph.steps)
    failed_ids = {sr.step_id for sr in failed}

    # Steps below the failures, which did not run
    below = descendants(failed_ids, graph.steps) - succeeded.keys()
    downstream = [s for s in graph.steps if s.id in below]

    tools_compact = json.dumps(
        [{"n": t.name, "d": t.description,
          "p": {k: v["type"] for k, v in t.schema.get("properties", {}).items()}}
         for t in tools],
        separators=(",", ":"),
    )

    # Plan-derived fields (ids, tool names) are trusted. Results, resolved args
    # and error messages come from tools, so they go in a fenced data block.
    failed_text = "\n".join(f"  {sid} (tool={tool})" for sid, tool in dict.fromkeys((sr.step_id, sr.tool) for sr in failed))

    downstream_text = "\n".join(
        f"  {s.id} (tool={s.tool}, depends_on={s.depends_on})"
        for s in downstream
    ) or "  (none)"

    entries = [(f"{sid} result", str(val)[:300]) for sid, val in succeeded.items()]
    for sr in failed:
        entries.append((f"{sr.step_id} args", json.dumps(sr.args, separators=(",", ":"), default=str)))
        entries.append((f"{sr.step_id} error", str(sr.error)))
    data_block, data_note = fence_tool_data(entries)

    system = _HEAL_SYSTEM.format(
        tools_json=tools_compact,
        failed=failed_text,
        downstream=downstream_text,
        used_ids=", ".join(s.id for s in graph.steps),
        new_ids=", ".join(f'"s{n}"' for n in range(_next_step_number(graph.steps), _next_step_number(graph.steps) + 3)),
        data_note=data_note,
    )
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": (
                "Repair the failed steps. Results of the steps that succeeded, "
                f"and the args and errors of the failed ones:\n{data_block}"
            ),
        },
    ]


def restrict_heal_graph(
    heal_graph: ActionGraph,
    graph: ActionGraph,
    failed_ids: set[str],
) -> None:
    """Drop repair steps that would replace anything other than a failed step.

    The heal prompt contains tool output, so its answer is not trusted to
    rewrite the plan: a step may only reuse the id of a failed step or use an
    id that the original plan does not have. Tool names are checked separately
    by ``validate_graph`` against the tools passed to the run.
    """
    planned = {s.id for s in graph.steps}
    kept = []
    for step in heal_graph.steps:
        if step.id in planned and step.id not in failed_ids:
            logger.warning("Heal graph tried to replace step %s, which did not fail; dropped", step.id)
            continue
        kept.append(step)
    heal_graph.steps = kept


def _next_step_number(steps: list[Step]) -> int:
    # References only work for ids of the form sN, so new steps continue that numbering
    numbers = [int(m.group(1)) for s in steps if (m := re.fullmatch(r"s(\d+)", s.id))]
    return max(numbers, default=0) + 1


def heal_state(result: GraphResult, steps: list[Step]) -> tuple[dict[str, Any], set[str]]:
    """Split the steps of a run into those that succeeded and the others.

    Returns the results of the steps that succeeded, by id (a list for a
    ``foreach`` step, whose items must all have succeeded), and the ids of the
    steps that failed, were skipped or did not run.
    """
    foreach = {s.id for s in steps if s.foreach is not None}
    outcomes: dict[str, list[StepResult]] = {}
    for sr in result.steps:
        outcomes.setdefault(sr.step_id, []).append(sr)
    completed: dict[str, Any] = {}
    others: set[str] = set()
    for sid in dict.fromkeys([s.id for s in steps] + list(outcomes)):
        srs = outcomes.get(sid, [])
        if srs and all(sr.status == StepStatus.SUCCESS for sr in srs):
            completed[sid] = [sr.result for sr in srs] if sid in foreach else srs[0].result
        else:
            others.add(sid)
    return completed, others


def descendants(ids: set[str], steps: list[Step]) -> set[str]:
    """Ids of the steps that depend on ``ids``, directly or through other steps."""
    children: dict[str, list[str]] = {}
    for s in steps:
        for d in s.depends_on:
            children.setdefault(d, []).append(s.id)
    found: set[str] = set()
    todo = list(ids)
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in found:
                found.add(child)
                todo.append(child)
    return found
