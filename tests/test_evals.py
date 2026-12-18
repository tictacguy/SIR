"""Tests for the evaluation harness in evals/ (skipped when it is not present, e.g. from the sdist)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("evals")

from evals.agents import CountingProvider, run_agent  # noqa: E402
from evals.summarize import table, wilson  # noqa: E402
from evals.tasks import TASKS, check  # noqa: E402
from evals.world import World, ToolError  # noqa: E402
from tests.conftest import FakeProvider  # noqa: E402

TASK = {t.id: t for t in TASKS}


def test_task_ids_unique_and_expected_nonempty():
    assert len(TASK) == len(TASKS)
    assert all(t.expected for t in TASKS)


def test_checker():
    t = TASK["chain-1"]  # expected -3
    assert check(t, "It is -3 C in Oslo")
    assert not check(t, "It is 3 C")
    assert check(TASK["fanout-1"], "Total: 172,000 EUR")
    assert check(TASK["fanout-2"], "toronto and oslo")
    assert not check(TASK["fanout-2"], "Oslo only")
    assert not check(t, None)


async def test_fault_injection_is_deterministic():
    def failures(seed):
        w = World(seed=seed, fault_rate=0.5)
        (spec,) = w.tools(["get_weather"])
        out = []
        for city in ["Oslo", "Berlin", "Madrid", "Lisbon", "Toronto"] * 2:
            try:
                spec.fn(city=city)
                out.append(0)
            except ToolError:
                out.append(1)
        return out

    assert failures(1) == failures(1)
    assert failures(1) != failures(2)
    assert 0 < sum(failures(1)) < 10


async def test_sir_agent_on_world():
    t = TASK["chain-1"]
    p = CountingProvider(FakeProvider({"s": [
        {"id": "s1", "t": "get_office", "a": {"employee": "alice"}},
        {"id": "s2", "t": "get_weather", "a": {"city": "$s1.result"}, "d": ["s1"]},
    ], "fs": "s2"}))
    answer = await run_agent("sir-no-reasoning", p, t.prompt, World().tools(t.tools))
    assert check(t, answer) and p.calls == 1


@pytest.mark.parametrize("agent", ["react", "react-par"])
async def test_react_agents_on_world(agent):
    t = TASK["parallel-1"]
    if agent == "react":
        script = [
            {"action": "get_salary", "args": {"employee": "alice"}},
            {"action": "get_salary", "args": {"employee": "bob"}},
            {"final_answer": "115000"},
        ]
    else:
        script = [
            {"actions": [{"action": "get_salary", "args": {"employee": "alice"}},
                         {"action": "get_salary", "args": {"employee": "bob"}}]},
            {"final_answer": "115000 EUR"},
        ]
    fake = FakeProvider(*script)
    p = CountingProvider(fake)
    answer = await run_agent(agent, p, t.prompt, World().tools(t.tools))
    assert check(t, answer)
    assert p.calls == len(script)
    assert "64000" in fake.calls[1][-1]["content"]  # observation fed back


async def test_react_sees_tool_errors_as_observations():
    fake = FakeProvider({"action": "get_weather", "args": {"city": "Atlantis"}}, {"final_answer": "unknown"})
    await run_agent("react", CountingProvider(fake), "weather in Atlantis?", World().tools(["get_weather"]))
    assert "error" in fake.calls[1][-1]["content"]


def test_summary_table():
    rows = [dict(agent="a", seed=s, success=s % 2 == 0, llm_calls=1, input_tokens=10,
                 output_tokens=5, wall_s=1.0, error=None) for s in range(4)]
    out = table(json.loads(json.dumps(rows)), ("agent",))
    assert "| a | 4 | 50% |" in out
    lo, hi = wilson(2, 4)
    assert 0 < lo < 0.5 < hi < 1


# ── runner: resume, server errors, pausing ─────────────────────────

class _ScriptedSirProvider(FakeProvider):
    """Answers every SIR planning call with the same one-step graph."""

    def __init__(self, fail_first: int = 0):
        super().__init__()
        self.fail_first = fail_first

    async def generate(self, messages, **kwargs):
        self.calls.append(list(messages))
        if self.fail_first:
            self.fail_first -= 1
            raise TimeoutError("timed out")
        return json.dumps({"s": [{"id": "s1", "t": "get_weather", "a": {"city": "Lisbon"}}], "fs": "s1"})


def _run_main(monkeypatch, tmp_path, provider, extra=()):
    import asyncio

    from evals import run

    monkeypatch.setattr(run, "make_provider", lambda *a, **k: provider)
    monkeypatch.setattr(run, "TASKS", [TASK["single-1"]])
    out = tmp_path / "r.jsonl"
    asyncio.run(run.main(["--provider", "ollama", "--model", "x", "--agents", "sir-no-reasoning",
                          "--seeds", "2", "--out", str(out), *extra]))
    return out


def test_runner_resumes_without_duplicates(monkeypatch, tmp_path):
    p = _ScriptedSirProvider()
    out = _run_main(monkeypatch, tmp_path, p)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 4 and all(r["success"] for r in rows)  # 2 seeds x 2 phases
    calls = len(p.calls)
    _run_main(monkeypatch, tmp_path, p)
    assert len(out.read_text().splitlines()) == 4
    assert len(p.calls) == calls  # nothing re-run


def test_runner_skips_server_errors(monkeypatch, tmp_path):
    p = _ScriptedSirProvider(fail_first=100)  # every call times out
    out = _run_main(monkeypatch, tmp_path, p, extra=["--seeds", "1"])
    assert out.read_text() == ""  # not recorded, will be retried on the next start


def test_runner_waits_for_pause_file_and_power(monkeypatch, tmp_path):
    import asyncio
    import types

    from evals import run

    pause = tmp_path / "r.jsonl.pause"
    pause.touch()
    states = iter([False, True])
    monkeypatch.setattr(run, "on_ac_power", lambda: next(states, True))
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)
        pause.unlink(missing_ok=True)

    monkeypatch.setattr(run.asyncio, "sleep", fake_sleep)
    args = types.SimpleNamespace(require_ac=True, pause_file=pause)
    asyncio.run(run.wait_until_allowed(args))
    assert sleeps  # it waited at least once
    assert not pause.exists()


def test_react_parser_ignores_reasoning_and_prose():
    from evals.agents import _parse_json

    raw = ('I will call {"employee": "alice"} first, see {"action": "get_salary"} draft.\n</think>\n'
           'Sure: {"thought": "t", "action": "get_office", "args": {"employee": "a}b"}} ok')
    assert _parse_json(raw) == {"thought": "t", "action": "get_office", "args": {"employee": "a}b"}}
    assert _parse_json('{"final_answer": "42"}') == {"final_answer": "42"}
    assert _parse_json("no json here") is None


def test_rows_carry_utc_times_and_resident_models(monkeypatch, tmp_path):
    from datetime import datetime

    p = _ScriptedSirProvider()
    p.loaded_models = lambda: ["other:1b", "x"]
    out = _run_main(monkeypatch, tmp_path, p, extra=["--seeds", "1"])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows
    for r in rows:
        start, end = datetime.fromisoformat(r["started_at"]), datetime.fromisoformat(r["finished_at"])
        assert start.utcoffset().total_seconds() == 0 and start <= end
        assert r["ollama_loaded"] == ["other:1b", "x"]


def test_rows_without_a_server_query_have_no_model_list(monkeypatch, tmp_path):
    out = _run_main(monkeypatch, tmp_path, _ScriptedSirProvider(), extra=["--seeds", "1"])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows and all(r["ollama_loaded"] is None and r["started_at"] for r in rows)


def test_loaded_models_returns_none_when_the_server_is_unreachable(monkeypatch):
    ollama = pytest.importorskip("ollama")  # optional: only the Ollama runner needs it

    from evals.run import LocalOllama

    class Down:
        def __init__(self, *a, **k):
            pass

        def ps(self):
            raise ConnectionError("no server")

    monkeypatch.setattr(ollama, "Client", Down)
    assert LocalOllama(model="x", think=False).loaded_models() is None
