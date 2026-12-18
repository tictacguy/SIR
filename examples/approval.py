"""Tools that change things ask before they run.

``archive_report`` is marked ``dangerous=True``. SIR calls ``approve`` before
each call of it and runs the call only if ``approve`` returns ``True``. Here
the decision is a rule (only reports of the current year may be archived);
in an application it would usually ask a person. Without ``approve``, every
call of a dangerous tool is refused.

Run it with ``python examples/approval.py``. No model or network is needed.
"""

from __future__ import annotations

from scripted import ScriptedProvider

from sir import SIR, ToolApprovalRequest, tool

ARCHIVED: list[str] = []


@tool
def find_reports(year: int) -> list[str]:
    """Names of the reports of a year."""
    return [f"report-{year}-q1", f"report-{year}-q2"]


@tool(dangerous=True)
def archive_report(name: str) -> str:
    """Move a report to the archive."""
    ARCHIVED.append(name)
    return f"archived {name}"


def approve(request: ToolApprovalRequest) -> bool:
    # The arguments come from the model and from other tools: check them
    print(f"approval asked: {request.tool}({request.args}) for step {request.step_id}")
    return isinstance(request.args.get("name"), str) and request.args["name"].startswith("report-2026-")


# Archive the reports of two years: the 2025 ones are refused by the rule
plan = {
    "s": [
        {"id": "s1", "t": "find_reports", "a": {"year": 2026}},
        {"id": "s2", "t": "archive_report", "a": {"name": "$item"}, "d": ["s1"], "f": "$s1.result"},
        {"id": "s3", "t": "archive_report", "a": {"name": "report-2025-q4"}},
    ],
    "fs": "s2",
}

sir = SIR(provider=ScriptedProvider(plan), enable_memory=False, enable_reasoning=False,
          enable_healing=False, approve=approve, deterministic=True)
result = sir.run("Archive the 2026 reports and the last 2025 one", tools=[find_reports, archive_report])

for step in result.steps:
    print(f"{step.step_id} {step.tool}{step.args} -> {step.status.value}: {step.result or step.error}")
print("archived:", ARCHIVED)
assert ARCHIVED == ["report-2026-q1", "report-2026-q2"]

# The same plan without an approve callback: nothing is archived
ARCHIVED.clear()
strict = SIR(provider=ScriptedProvider(plan), enable_memory=False, enable_reasoning=False,
             enable_healing=False, deterministic=True)
strict.run("Archive the 2026 reports and the last 2025 one", tools=[find_reports, archive_report])
print("archived without approve:", ARCHIVED)
assert ARCHIVED == []
