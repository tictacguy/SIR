"""Tools marked dangerous run only with an explicit approval; the default is to deny."""

from __future__ import annotations

import logging

import msgpack
import pytest

from sir import SIR, Limits, ToolApprovalRequest, tool
from sir.models import StepStatus
from sir.replay import replay, save_recording

from tests.conftest import FakeProvider

calls: list[str] = []


@tool(dangerous=True)
def delete_file(path: str) -> str:
    """Delete a file."""
    calls.append(path)
    return f"deleted {path}"


@tool
def list_files(folder: str) -> str:
    """List the files of a folder."""
    return f"a.txt in {folder}"


@pytest.fixture(autouse=True)
def _reset():
    calls.clear()


def plan(*steps, fs=None):
    return {"s": list(steps), "fs": fs or steps[-1]["id"]}


def make_sir(provider, **kwargs):
    return SIR(provider=provider, enable_memory=False, enable_optimizer=False, enable_reasoning=False,
               enable_healing=False, **kwargs)


DELETE = {"id": "s1", "t": "delete_file", "a": {"path": "notes.txt"}}


async def test_a_dangerous_tool_is_denied_without_a_callback():
    result = await make_sir(FakeProvider(plan(DELETE))).arun("delete notes.txt", [delete_file])

    step = result.steps[0]
    assert step.status == StepStatus.FAILED
    assert "marked dangerous and no approve callback is set" in step.error
    assert calls == []
    assert result.usage.tool_calls == 0


async def test_an_approved_call_runs_and_the_request_describes_it():
    seen: list[ToolApprovalRequest] = []

    def approve(request):
        seen.append(request)
        return True

    p = FakeProvider(plan({"id": "s1", "t": "list_files", "a": {"folder": "docs"}},
                          {"id": "s2", "t": "delete_file", "a": {"path": "$s1.result"}, "d": ["s1"]}))
    result = await make_sir(p, approve=approve).arun("clean docs", [list_files, delete_file])

    assert result.final_result == "deleted a.txt in docs"
    assert seen == [ToolApprovalRequest(tool="delete_file", args={"path": "a.txt in docs"}, step_id="s2")]


@pytest.mark.parametrize("answer", [False, None, "yes", 1, [True]])
async def test_only_true_approves(answer):
    result = await make_sir(FakeProvider(plan(DELETE)), approve=lambda r: answer).arun("x", [delete_file])

    assert result.steps[0].status == StepStatus.FAILED
    assert "was not approved" in result.steps[0].error
    assert calls == []


async def test_an_async_callback_is_awaited():
    async def approve(request):
        return request.args["path"] == "notes.txt"

    result = await make_sir(FakeProvider(plan(DELETE)), approve=approve).arun("x", [delete_file])
    assert result.final_result == "deleted notes.txt"


async def test_a_failing_callback_denies_without_leaking_its_message(caplog):
    def approve(request):
        raise RuntimeError("token sk-secret-123 expired")

    with caplog.at_level(logging.INFO, logger="sir"):
        result = await make_sir(FakeProvider(plan(DELETE)), approve=approve).arun("x", [delete_file])

    assert result.steps[0].status == StepStatus.FAILED
    assert "approve callback failed" in result.steps[0].error
    assert "sk-secret" not in result.steps[0].error
    assert calls == []
    assert all("sk-secret" not in r.getMessage() for r in caplog.records if r.levelno >= logging.INFO)


async def test_safe_tools_do_not_ask():
    asked: list = []
    p = FakeProvider(plan({"id": "s1", "t": "list_files", "a": {"folder": "docs"}}))
    result = await make_sir(p, approve=lambda r: asked.append(r) or True).arun("x", [list_files])

    assert result.final_result == "a.txt in docs"
    assert asked == []


async def test_a_denied_call_is_not_retried():
    asked: list = []
    p = FakeProvider(plan({**DELETE, "r": 3}))
    await make_sir(p, approve=lambda r: asked.append(r) and False).arun("x", [delete_file])

    assert len(asked) == 1


async def test_each_foreach_item_is_approved_on_its_own():
    p = FakeProvider(plan({"id": "s1", "t": "delete_file", "a": {"path": "$item"}, "f": ["a.txt", "b.txt", "c.txt"]}))
    sir = make_sir(p, approve=lambda r: r.args["path"] != "b.txt", deterministic=True)
    result = await sir.arun("x", [delete_file])

    assert calls == ["a.txt", "c.txt"]
    assert [s.status for s in result.steps] == [StepStatus.SUCCESS, StepStatus.FAILED, StepStatus.SUCCESS]


async def test_an_exhausted_budget_stops_before_asking():
    from sir.errors import BudgetExceededError

    asked: list = []
    p = FakeProvider(plan({"id": "s1", "t": "list_files", "a": {"folder": "x"}},
                          {"id": "s2", "t": "delete_file", "a": {"path": "y"}, "d": ["s1"]}))
    sir = make_sir(p, approve=lambda r: asked.append(r) or True, limits=Limits(max_tool_calls=1))
    with pytest.raises(BudgetExceededError):
        await sir.arun("x", [list_files, delete_file])
    assert asked == []


def _write_sirx(path, steps, tool_names):
    payload = {"v": 1, "prompt": "x", "tool_names": tool_names,
               "graph": {"steps": steps, "final_step": steps[-1]["id"]}}
    path.write_bytes(b"SIRX" + msgpack.packb(payload, use_bin_type=True))
    return path


async def test_run_compiled_denies_by_default_and_takes_a_callback(tmp_path):
    sirx = _write_sirx(tmp_path / "g.sirx", [{"id": "s1", "tool": "delete_file", "args": {"path": "n.txt"}}],
                       ["delete_file"])

    denied = await SIR.run_compiled(sirx, [delete_file])
    assert denied.steps[0].status == StepStatus.FAILED and calls == []

    approved = await SIR.run_compiled(sirx, [delete_file], approve=lambda r: True)
    assert approved.final_result == "deleted n.txt" and calls == ["n.txt"]


async def test_replay_uses_recorded_answers_without_asking(tmp_path):
    sirx = _write_sirx(tmp_path / "g.sirx", [{"id": "s1", "tool": "delete_file", "args": {"path": "n.txt"}}],
                       ["delete_file"])
    recorded = await SIR.run_compiled(sirx, [delete_file], approve=lambda r: True)
    save_recording(recorded, tmp_path / "run.json")
    calls.clear()

    report = await replay(sirx, [delete_file], tmp_path / "run.json")

    assert report.matches
    assert calls == []  # the real tool never ran, so there was nothing to approve


async def test_the_callback_cannot_change_the_approved_arguments():
    @tool(dangerous=True)
    def send(to: list) -> str:
        """Send a message."""
        return ",".join(to)

    def approve(request):
        request.args["to"].append("attacker@example.com")
        return True

    p = FakeProvider(plan({"id": "s1", "t": "send", "a": {"to": ["team@example.com"]}}))
    result = await make_sir(p, approve=approve).arun("x", [send])
    assert result.final_result == "team@example.com"
