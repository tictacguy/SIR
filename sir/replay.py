"""Replay a compiled graph with the tool outputs recorded in an earlier run.

A replay runs the plan of a ``.sirx`` file again, with no LLM call and
without calling the real tools: each tool call returns what the same call
returned in the recorded run. It shows how the plan behaves on that data
(references, conditions, ``foreach``, failures) and is repeatable.

Record a run with ``save_recording(result, path)``, or with ``--record`` on
``sir run`` and ``sir run-compiled``; replay it with ``replay`` or
``sir replay``.

Both files are treated as untrusted input. The ``.sirx`` file is checked as
in ``SIR.run_compiled``. The recording is parsed as JSON and checked against
the ``GraphResult`` schema; nothing in it is executed. Tools are taken only
from the list the caller passes, and every argument goes through the same
validation as in a real run: a file can make a replay fail, not call
anything else.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sir.core import SIR
from sir.errors import CompiledDAGError
from sir.limits import Limits
from sir.models import GraphResult, StepStatus
from sir.tool import ToolSpec


class ReplayMismatchError(Exception):
    """A replayed tool call has no recorded call with the same arguments."""


@dataclass
class ReplayReport:
    """Outcome of a replay.

    ``result`` is the replayed run. ``differences`` lists, in plan order, the
    steps whose status or result differ from the recording, and the final
    result if it differs; it is empty when the replay matches.
    """

    result: GraphResult
    differences: list[str] = field(default_factory=list)

    @property
    def matches(self) -> bool:
        return not self.differences


def save_recording(result: GraphResult, path: str | Path) -> Path:
    """Write a run's steps and results as JSON, for ``replay``.

    Values that JSON cannot hold are written as text. Tool results are stored
    as they are: treat the file like the data your tools return.
    """
    path = Path(path)
    path.write_text(json.dumps(result.model_dump(mode="python"), default=str, indent=1))
    return path


def load_recording(path: str | Path) -> GraphResult:
    """Read a recording written by ``save_recording``. Raises ``ValueError`` if it is not one."""
    try:
        return GraphResult.model_validate(json.loads(Path(path).read_text()))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Not a SIR recording: {path} ({type(exc).__name__})") from exc


def _key(tool: str, args: dict[str, Any]) -> str:
    # Recordings went through JSON: compare in that form
    return tool + json.dumps(args, sort_keys=True, default=str)


def _recorded_tools(tools: list[ToolSpec], recording: GraphResult) -> list[ToolSpec]:
    """Copies of ``tools`` that answer from the recording instead of running."""
    answers: dict[str, list[tuple[StepStatus, Any, str | None]]] = {}
    for sr in recording.steps:
        if sr.status in (StepStatus.SUCCESS, StepStatus.FAILED):
            args = json.loads(json.dumps(sr.args, default=str))
            answers.setdefault(_key(sr.tool, args), []).append((sr.status, sr.result, sr.error))

    def stand_in(spec: ToolSpec) -> ToolSpec:
        async def answer(**kwargs: Any) -> Any:
            entries = answers.get(_key(spec.name, json.loads(json.dumps(kwargs, default=str))))
            if not entries:
                raise ReplayMismatchError(f"no recorded call to '{spec.name}' with these arguments")
            status, result, error = entries.pop(0) if len(entries) > 1 else entries[0]
            if status == StepStatus.FAILED:
                raise RuntimeError(f"recorded failure: {error}")
            return result

        # Same name, signature and argument validation as the real tool; only the call changes
        clone = copy.copy(spec)
        clone.fn, clone.is_async = answer, True
        # A recorded answer performs no action, so it needs no approval
        clone.dangerous = False
        return clone

    return [stand_in(t) for t in tools]


async def replay(sirx_path: str | Path, tools: list[ToolSpec], recording: GraphResult | str | Path,
                 *, limits: Limits | None = None) -> ReplayReport:
    """Run the graph in ``sirx_path`` with the tool outputs of ``recording``.

    ``tools`` are the real tools, used only for their names and signatures.
    The replay runs in deterministic mode with the given ``limits``.
    Raises ``CompiledDAGError`` for an unusable ``.sirx`` file (including one
    that needs a tool not in ``tools``) and ``ValueError`` for an unusable
    recording.
    """
    if not isinstance(recording, GraphResult):
        recording = load_recording(recording)
    if not tools:
        raise CompiledDAGError("No tools given: a replay uses only the tools passed by the caller")
    result = await SIR.run_compiled(sirx_path, _recorded_tools(tools, recording), limits=limits, deterministic=True)

    def outcomes(steps: list) -> dict[str, list[tuple[str, str]]]:
        # A foreach step has one entry per item
        grouped: dict[str, list[tuple[str, str]]] = {}
        for sr in steps:
            grouped.setdefault(sr.step_id, []).append((sr.status.value, _key("", {"r": sr.result})))
        return grouped

    before, now = outcomes(recording.steps), outcomes(result.steps)
    differences = []
    for step_id, outcome in now.items():
        if step_id not in before:
            differences.append(f"{step_id}: not in the recording")
        elif [st for st, _ in before[step_id]] != [st for st, _ in outcome]:
            was = ", ".join(st for st, _ in before[step_id])
            differences.append(f"{step_id}: {was} in the recording, {', '.join(st for st, _ in outcome)} now")
        elif before[step_id] != outcome:
            differences.append(f"{step_id}: result differs")
    if _key("", {"r": recording.final_result}) != _key("", {"r": result.final_result}):
        differences.append("final result differs")
    return ReplayReport(result=result, differences=differences)
