"""MCP tools as SIR tools: local stdio server, allowlist, approval by default. No network."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from sir import SIR, Limits  # noqa: E402
from sir.mcp import MCPToolError, mcp_tools  # noqa: E402
from sir.models import StepStatus  # noqa: E402

from tests.conftest import FakeProvider  # noqa: E402

SERVER = [str(Path(__file__).with_name("mcp_server.py"))]


@pytest.fixture
def quiet():
    with open(os.devnull, "w") as sink:
        yield sink


def server(quiet, **kwargs):
    return mcp_tools(sys.executable, SERVER, errlog=quiet, **kwargs)


def make_sir(provider, **kwargs):
    return SIR(provider=provider, enable_memory=False, enable_optimizer=False, enable_reasoning=False,
               enable_healing=False, **kwargs)


async def test_only_allowed_tools_are_exposed(quiet):
    async with server(quiet, allow=["add", "greet"]) as tools:
        assert [t.name for t in tools] == ["add", "greet"]
        assert tools[0].schema == {"properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                                   "required": ["a", "b"]}


async def test_an_allowed_name_the_server_lacks_is_an_error(quiet):
    with pytest.raises(ValueError, match="does not offer: nope"):
        async with server(quiet, allow=["add", "nope"]):
            pass


async def test_trusted_tools_must_be_allowed(quiet):
    with pytest.raises(ValueError, match="must also be allowed: greet"):
        async with server(quiet, allow=["add"], trusted=["greet"]):
            pass


async def test_untrusted_tools_need_approval_and_trusted_ones_do_not(quiet):
    plan = {"s": [{"id": "s1", "t": "add", "a": {"a": 2, "b": 3}},
                  {"id": "s2", "t": "greet", "a": {"name": "Ann"}, "d": ["s1"]}], "fs": "s2"}
    async with server(quiet, allow=["add", "greet"], trusted=["add"]) as tools:
        assert [t.dangerous for t in tools] == [False, True]

        denied = await make_sir(FakeProvider(plan)).arun("x", tools)
        assert [s.status for s in denied.steps] == [StepStatus.SUCCESS, StepStatus.FAILED]
        assert "no approve callback" in denied.steps[1].error

        asked = []
        approved = await make_sir(FakeProvider(plan), approve=lambda r: asked.append(r) or True).arun("x", tools)
        assert approved.final_result == "hi Ann"
        assert [(r.tool, r.args, r.step_id) for r in asked] == [("greet", {"name": "Ann"}, "s2")]


async def test_a_server_error_fails_the_step(quiet):
    plan = {"s": [{"id": "s1", "t": "fail", "a": {"reason": "test"}}], "fs": "s1"}
    async with server(quiet, allow=["fail"], trusted=["fail"]) as tools:
        result = await make_sir(FakeProvider(plan)).arun("x", tools)
    assert result.steps[0].status == StepStatus.FAILED
    assert "MCP tool 'fail' failed" in result.steps[0].error


async def test_arguments_are_checked_before_reaching_the_server(quiet):
    plan = {"s": [{"id": "s1", "t": "add", "a": {"a": "two", "b": 3}}], "fs": "s1"}
    async with server(quiet, allow=["add"], trusted=["add"]) as tools:
        result = await make_sir(FakeProvider(plan)).arun("x", tools)
    assert "'a' expects integer, got str" in result.steps[0].error


async def test_the_server_does_not_inherit_the_environment(quiet, monkeypatch):
    monkeypatch.setenv("SIR_TEST_SECRET", "s3cret")
    async with server(quiet, allow=["env_value"], trusted=["env_value"]) as tools:
        assert await tools[0](name="SIR_TEST_SECRET") == ""
    async with server(quiet, allow=["env_value"], trusted=["env_value"],
                      env={"SIR_TEST_SECRET": "given", "PATH": os.environ["PATH"]}) as tools:
        assert await tools[0](name="SIR_TEST_SECRET") == "given"


async def test_long_results_are_cut(quiet):
    async with server(quiet, allow=["big"], trusted=["big"], max_output_chars=50) as tools:
        out = await tools[0](size=200)
    assert out.startswith("x" * 50) and out.endswith("[cut at 50 characters]")
    async with server(quiet, allow=["big_list"], trusted=["big_list"], max_output_chars=50) as tools:
        assert await tools[0](size=3) == ["x", "x", "x"]
        out = await tools[0](size=200)
    assert out.startswith('["x", "x"') and out.endswith("[cut at 50 characters]")


async def test_the_run_timeout_applies_and_the_session_survives(quiet):
    plan = {"s": [{"id": "s1", "t": "slow", "a": {"seconds": 5}}], "fs": "s1"}
    async with server(quiet, allow=["slow", "add"], trusted=["slow", "add"]) as tools:
        result = await make_sir(FakeProvider(plan), limits=Limits(tool_timeout=0.5)).arun("x", tools)
        assert "timed out" in result.steps[0].error
        assert await tools[1](a=1, b=1) == 2


async def test_descriptions_are_shortened(quiet):
    async with server(quiet, allow=["chatty"]) as tools:
        assert len(tools[0].description) == 300
        assert "\n" not in tools[0].description


async def test_prefix_and_calls_after_close(quiet):
    async with server(quiet, allow=["add"], trusted=["add"], prefix="calc_") as tools:
        assert tools[0].name == "calc_add"
        assert await tools[0](a=1, b=2) == 3
    with pytest.raises(MCPToolError, match="closed"):
        await tools[0](a=1, b=2)


async def test_a_server_that_does_not_answer_times_out(quiet):
    with pytest.raises(TimeoutError, match="did not start within 1 s"):
        async with mcp_tools(sys.executable, ["-c", "import time; time.sleep(30)"], allow=["x"],
                             startup_timeout=1, errlog=quiet):
            pass


def test_importing_sir_does_not_import_mcp():
    code = "import sys, sir, sir.mcp; print('mcp' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent.parent)
    assert out.stdout.strip() == "False", out.stderr


async def test_errors_in_the_block_come_out_unwrapped(quiet):
    with pytest.raises(KeyError, match="mine"):
        async with server(quiet, allow=["add"]):
            raise KeyError("mine")


async def test_every_page_of_the_tool_list_is_read():
    from types import SimpleNamespace

    from sir.mcp import _initialize_and_list

    class Session:
        cursors: list = []

        async def initialize(self):
            pass

        async def list_tools(self, params=None):
            cursor = params.cursor if params else None
            self.cursors.append(cursor)
            page = {None: (["a", "b"], "p2"), "p2": (["c"], None)}[cursor]
            return SimpleNamespace(tools=[SimpleNamespace(name=n) for n in page[0]], next_cursor=page[1])

    session = Session()
    assert list(await _initialize_and_list(session)) == ["a", "b", "c"]
    assert session.cursors == [None, "p2"]
