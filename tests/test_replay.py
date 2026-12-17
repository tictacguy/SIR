"""Replay of .sirx graphs with recorded tool outputs, and untrusted .sirx files and recordings."""

from __future__ import annotations

import json
from pathlib import Path

import msgpack
import pytest
from click.testing import CliRunner

from sir import SIR, BudgetExceededError, CompiledDAGError, Limits, tool
from sir.cli import cli
from sir.models import StepStatus
from sir.replay import load_recording, replay, save_recording

from tests.conftest import FakeProvider

calls: list[str] = []


@tool
def lookup(city: str) -> str:
    """Weather in a city."""
    calls.append(city)
    if city == "Atlantis":
        raise RuntimeError("no such city")
    return {"Lisbon": "sunny", "Oslo": "snow"}[city]


@tool
def report(text: str, n: int = 1) -> str:
    """Write a report."""
    calls.append("report")
    return f"report: {text} x{n}"


TOOLS = [lookup, report]
PLAN = {"s": [
    {"id": "s1", "t": "lookup", "a": {"city": "$item"}, "f": ["Lisbon", "Oslo", "Atlantis"]},
    {"id": "s2", "t": "lookup", "a": {"city": "Lisbon"}},
    {"id": "s3", "t": "report", "a": {"text": "$s2.result"}, "d": ["s2"],
     "c": {"ref": "$s2.result", "op": "equals", "val": "sunny"}},
], "fs": "s3"}


@pytest.fixture
async def recorded(tmp_path):
    """A compiled plan and the recording of a real run of it."""
    sirx = tmp_path / "plan.sirx"
    await SIR(provider=FakeProvider(PLAN), enable_memory=False).compile("x", TOOLS, path=sirx)
    result = await SIR.run_compiled(sirx, TOOLS, deterministic=True)
    rec = save_recording(result, tmp_path / "run.json")
    calls.clear()
    return sirx, rec, result


async def test_replay_matches_the_recording_without_calling_tools(recorded):
    sirx, rec, original = recorded
    report_ = await replay(sirx, TOOLS, rec)

    assert report_.matches, report_.differences
    assert calls == []  # the real tools never ran
    assert report_.result.final_result == original.final_result == "report: sunny x1"
    statuses = [sr.status for sr in report_.result.steps if sr.step_id == "s1"]
    assert statuses == [StepStatus.SUCCESS, StepStatus.SUCCESS, StepStatus.FAILED]


async def test_replay_reports_where_a_changed_output_leads(recorded, tmp_path):
    sirx, rec, _ = recorded
    data = json.loads(Path(rec).read_text())
    for step in data["steps"]:
        if step["step_id"] == "s2":
            step["result"] = "rain"  # the condition on s3 no longer holds
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(data))

    report_ = await replay(sirx, TOOLS, edited)
    # s2 replays the edited output, so only what follows from it differs
    assert report_.differences == ["s3: success in the recording, skipped now", "final result differs"]


async def test_a_call_that_was_not_recorded_fails_the_step(recorded, tmp_path):
    sirx, rec, _ = recorded
    data = json.loads(Path(rec).read_text())
    data["steps"] = [s for s in data["steps"] if s["step_id"] != "s3"]
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps(data))

    report_ = await replay(sirx, TOOLS, partial)
    s3 = next(sr for sr in report_.result.steps if sr.step_id == "s3")
    assert s3.status == StepStatus.FAILED and "no recorded call" in s3.error
    assert calls == []


# ── Untrusted .sirx files ──────────────────────────────────────────

def write_sirx(path: Path, payload) -> Path:
    path.write_bytes(b"SIRX" + msgpack.packb(payload, use_bin_type=True))
    return path


def payload(steps, tool_names=("lookup", "report"), **extra):
    return {"v": 1, "prompt": "x", "tool_names": list(tool_names),
            "graph": {"steps": steps, "final_step": steps[0]["id"] if steps else None}, **extra}


def step(sid, tool_name="lookup", args=None, **extra):
    return {"id": sid, "tool": tool_name, "args": args or {"city": "Lisbon"}, **extra}


@pytest.mark.parametrize("data, message", [
    (payload([step("s1", "shell")], tool_names=["lookup", "shell"]), "not provided"),  # asks for an unregistered tool
    (payload([step("s1", "shell")]), "does not declare"),                               # uses an undeclared tool
    (payload([step("s1", alternatives=[{"tool": "shell", "args": {}}])]), "does not declare"),
    (payload([step(f"s{i}") for i in range(60)]), "max_steps"),                         # beyond the step limit
    (payload([step("s1"), step("s1")]), "duplicate step ids"),
    (payload([step("s1", depends_on=["s2"]), step("s2", depends_on=["s1"])]), "not a valid graph"),
    (payload([step("s1", depends_on=["s9"])]), "not a valid graph"),
    (payload([step("s1", retry=99)]), "invalid graph"),                                 # schema: retry <= 5
    ({**payload([step("s1")]), "tool_names": "lookup"}, "bad prompt or tool list"),
    ({**payload([step("s1")]), "prompt": 42}, "bad prompt or tool list"),
    ({"v": 99}, "Unsupported .sirx version"),
    (["not", "a", "map"], "not a map"),
])
async def test_malicious_sirx_files_are_refused(tmp_path, data, message):
    path = write_sirx(tmp_path / "evil.sirx", data)
    with pytest.raises(CompiledDAGError, match=message):
        await SIR.run_compiled(path, TOOLS)
    with pytest.raises(CompiledDAGError, match=message):
        await replay(path, TOOLS, load_recording_from({"prompt": "x", "steps": []}, tmp_path))
    assert calls == []


async def test_corrupt_bytes_are_refused(tmp_path):
    path = tmp_path / "bad.sirx"
    path.write_bytes(b"SIRX\xc1\xff\x00")
    with pytest.raises(CompiledDAGError, match="Corrupt"):
        await SIR.run_compiled(path, TOOLS)


async def test_arguments_from_the_file_are_validated_before_any_call(tmp_path):
    path = write_sirx(tmp_path / "evil.sirx", payload([
        step("s1", args={"city": ["Lisbon"]}),                  # wrong type
        step("s2", "report", args={"text": "x", "cmd": "rm"}),  # unknown parameter
    ]))
    result = await SIR.run_compiled(path, TOOLS)
    assert [sr.status for sr in result.steps] == [StepStatus.FAILED, StepStatus.FAILED]
    assert all("Invalid arguments" in sr.error for sr in result.steps)
    assert calls == []


async def test_a_huge_fan_out_from_the_file_stops_at_the_tool_budget(tmp_path):
    path = write_sirx(tmp_path / "evil.sirx", payload([step("s1", args={"city": "$item"}, foreach=["Oslo"] * 10_000)]))
    with pytest.raises(BudgetExceededError, match="max_tool_calls"):
        await SIR.run_compiled(path, TOOLS, limits=Limits(max_tool_calls=20))
    # Never more calls than the budget; those still waiting for a slot were cancelled
    assert 0 < len(calls) <= 20


# ── Untrusted recordings ───────────────────────────────────────────

def load_recording_from(data, tmp_path):
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"steps": "x"}', '{"prompt": "x", "steps": [{"tool": 1}]}'])
def test_invalid_recordings_are_refused(tmp_path, content):
    path = tmp_path / "rec.json"
    path.write_text(content)
    with pytest.raises(ValueError, match="Not a SIR recording"):
        load_recording(path)


async def test_recorded_calls_to_unregistered_tools_are_ignored(recorded, tmp_path):
    sirx, rec, _ = recorded
    data = json.loads(Path(rec).read_text())
    data["steps"].append({"step_id": "s9", "tool": "shell", "args": {"cmd": "rm -rf /"}, "status": "success",
                          "result": "done"})
    report_ = await replay(sirx, TOOLS, load_recording_from(data, tmp_path))
    assert report_.matches
    assert "shell" not in {sr.tool for sr in report_.result.steps}


# ── Command line ───────────────────────────────────────────────────

def test_cli_replay(recorded, tmp_path):
    sirx, rec, _ = recorded
    tools_file = tmp_path / "tools.py"
    tools_file.write_text("from tests.test_replay import lookup, report\n")
    runner = CliRunner()

    ok = runner.invoke(cli, ["replay", str(sirx), str(rec), "--tools", str(tools_file)])
    assert ok.exit_code == 0, ok.output
    assert "matches the recording" in ok.output

    data = json.loads(Path(rec).read_text())
    data["final_result"] = "something else"
    changed = load_recording_from(data, tmp_path)
    differs = runner.invoke(cli, ["replay", str(sirx), str(changed), "--tools", str(tools_file)])
    assert differs.exit_code == 1 and "final result differs" in differs.output

    evil = write_sirx(tmp_path / "evil.sirx", payload([step("s1", "shell")], tool_names=["shell"]))
    refused = runner.invoke(cli, ["replay", str(evil), str(rec), "--tools", str(tools_file)])
    assert refused.exit_code == 1 and "not provided" in refused.output
    assert calls == []
