"""Run the evaluation and write one JSON line per (task, agent, seed, phase).

Examples:
    python -m evals.run --provider ollama --model qwen3:4b --agents sir,react,react-par --seeds 3
    python -m evals.run --provider ollama --model qwen3:4b --agents sir,react-par --seeds 5 --fault-rate 0.2

Each seed runs every task twice: ``first`` with the original prompt, then
``repeat`` with a paraphrase. Agents ending in ``+mem`` keep one memory file
per seed, so ``repeat`` measures what the evolutionary memory buys.

Only local models (Ollama) are supported, so a run never costs money.

Long runs can be stopped and restarted with the same arguments: finished runs
are read back from ``--out`` and skipped. The runner also waits while the Mac is
on battery (``--require-ac``) or while a file ``<out>.pause`` exists. Runs that
fail because of the LLM server (timeouts, connection errors) are not recorded,
so they are retried on the next start instead of counting as agent failures.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import json
import platform
import subprocess

from sir.providers.llm import LLMProvider, OllamaProvider

from evals.agents import CountingProvider, RunRecord, run_agent
from evals.tasks import TASKS, check
from evals.world import World


def make_provider(name: str, model: str, think: bool = False, request_timeout: float = 300) -> LLMProvider:
    if name == "ollama":
        return LocalOllama(model=model, think=think, request_timeout=request_timeout)
    raise SystemExit(f"unknown provider {name!r}")


class LocalOllama(OllamaProvider):
    """Ollama with an explicit switch for the model's thinking mode.

    Thinking models (e.g. qwen3) otherwise spend hundreds of tokens per call on
    hidden reasoning; the switch makes that an explicit experimental variable.
    """

    def __init__(self, model: str, think: bool, request_timeout: float = 300):
        super().__init__(model=model)
        self.think = think
        # Timeout on the HTTP request itself: cancelling the asyncio task alone
        # would leave the request running and queue every later call behind it.
        self.request_timeout = request_timeout

    async def generate(self, messages, **kwargs):
        from ollama import Client

        # Cap the output: small models can fall into endless repetition, and
        # SIR's own OllamaProvider does not pass max_tokens on (issue to fix).
        options = {"num_predict": kwargs.get("max_tokens", 4096)}

        def _call():
            extra = {"think": True} if self.think else {}
            resp = Client(host=self.host, timeout=self.request_timeout).chat(
                model=self.model, messages=messages, options=options, **extra)
            self._track_tokens(resp.prompt_eval_count or 0, resp.eval_count or 0)
            return resp.message.content

        return await asyncio.to_thread(_call)

    def loaded_models(self) -> list[str] | None:
        """Models resident in the Ollama server right now, or None if it cannot say.

        Recorded with each run so that runs sharing the server with another
        model show up in the data.
        """
        from ollama import Client

        try:
            return sorted(m.model for m in Client(host=self.host, timeout=5).ps().models)
        except Exception:
            return None


def _metadata(args) -> dict:
    def git(*cmd):
        try:
            return subprocess.run(["git", *cmd], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None

    def portable(value):
        # Paths are recorded relative to the working directory, so the file
        # does not carry the user name or the layout of this machine.
        if isinstance(value, Path) and value.is_absolute():
            try:
                return str(value.resolve().relative_to(Path.cwd().resolve()))
            except ValueError:
                return value.name
        return str(value)

    import sir
    return {"args": {k: portable(v) for k, v in vars(args).items()}, "sir_version": sir.__version__,
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "sir", "evals")),
            "python": platform.python_version(), "platform": platform.platform(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}


INFRA_ERRORS = ("TimeoutException", "ReadTimeout", "ConnectError", "ConnectTimeout",
                "RemoteProtocolError", "ResponseError", "timed out")


def is_infra_error(error: str | None) -> bool:
    return bool(error) and any(marker in error for marker in INFRA_ERRORS)


def on_ac_power() -> bool:
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return True  # not a Mac, or pmset unavailable
    return "AC Power" in out


async def wait_until_allowed(args) -> None:
    announced = False
    while (args.require_ac and not on_ac_power()) or args.pause_file.exists():
        if not announced:
            reason = "pause file present" if args.pause_file.exists() else "on battery"
            print(f"Paused ({reason}), checking again every 60 s.", file=sys.stderr, flush=True)
            announced = True
        await asyncio.sleep(60)
    if announced:
        print("Resuming.", file=sys.stderr, flush=True)


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            keys.add((r["task"], r["agent"], r["seed"], r["phase"]))
    return keys


async def run_one(task, agent, seed, phase, inner, args, memory_path) -> RunRecord:
    load1 = os.getloadavg()[0]
    loaded = getattr(inner, "loaded_models", None)
    ollama_loaded = await asyncio.to_thread(loaded) if loaded else None
    started_at = _utc_now()
    world = World(seed=seed, fault_rate=args.fault_rate, latency=args.latency)
    provider = CountingProvider(inner)
    prompt = task.prompt if phase == "first" else task.paraphrase
    start = time.perf_counter()
    answer, error = None, None
    try:
        answer = await run_agent(agent, provider, prompt, world.tools(task.tools), memory_path)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
    return RunRecord(
        task=task.id, category=task.category, agent=agent, seed=seed, phase=phase,
        success=error is None and check(task, answer), answer=(answer or "")[:500],
        llm_calls=provider.calls, input_tokens=provider.total_input_tokens,
        output_tokens=provider.total_output_tokens, wall_s=round(time.perf_counter() - start, 3),
        llm_s=round(provider.llm_seconds, 3), tool_calls=len(world.calls),
        tool_faults=sum(1 for c in world.calls if c[2]), error=error, load1=round(load1, 2),
        started_at=started_at, finished_at=_utc_now(), ollama_loaded=ollama_loaded)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


async def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", required=True, choices=["ollama"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", default="sir,react,react-par")
    ap.add_argument("--categories", default="", help="comma-separated; empty = all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fault-rate", type=float, default=0.0)
    ap.add_argument("--latency", action="store_true", help="simulate per-tool latency")
    ap.add_argument("--timeout", type=float, default=900, help="seconds allowed for each LLM request")
    ap.add_argument("--max-llm-calls", type=int, default=0, help="stop once this many calls were made (0 = no cap)")
    ap.add_argument("--think", action="store_true", help="enable model thinking (Ollama only)")
    ap.add_argument("--require-ac", action="store_true", help="wait while the machine is on battery")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    cats = {c for c in args.categories.split(",") if c}
    tasks = [t for t in TASKS if not cats or t.category in cats]
    agents = [a for a in args.agents.split(",") if a]
    inner = make_provider(args.provider, args.model, args.think, request_timeout=args.timeout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.pause_file = args.out.with_suffix(args.out.suffix + ".pause")
    meta_path = args.out.with_suffix(args.out.suffix + ".meta.json")
    with meta_path.open("a") as mf:  # one JSON object per (re)start
        mf.write(json.dumps(_metadata(args)) + "\n")
    mem_dir = args.out.with_suffix(args.out.suffix + ".memory")
    mem_dir.mkdir(exist_ok=True)
    done = done_keys(args.out)
    if done:
        print(f"Resuming: {len(done)} runs already in {args.out}.", file=sys.stderr, flush=True)

    total_calls = 0
    with args.out.open("a") as fh:
        for seed in range(args.seeds):
            for agent in agents:
                memory_path = mem_dir / f"{agent}-{seed}.bin"
                backup = memory_path.with_suffix(".bak")
                if backup.exists():  # a run stopped half-way: undo its memory writes
                    shutil.copy2(backup, memory_path)
                for phase in ("first", "repeat"):
                    for task in tasks:
                        if (task.id, agent, seed, phase) in done:
                            continue
                        await wait_until_allowed(args)
                        if memory_path.exists():
                            shutil.copy2(memory_path, backup)
                        else:
                            backup.unlink(missing_ok=True)
                        rec = await run_one(task, agent, seed, phase, inner, args, str(memory_path))
                        if is_infra_error(rec.error):
                            print(f"seed={seed} {agent} {phase} {task.id}: server error, will retry "
                                  f"on next start ({rec.error[:80]})", file=sys.stderr, flush=True)
                            if backup.exists():
                                shutil.copy2(backup, memory_path)
                            else:
                                memory_path.unlink(missing_ok=True)
                            continue
                        fh.write(rec.to_json() + "\n")
                        fh.flush()
                        backup.unlink(missing_ok=True)
                        total_calls += rec.llm_calls
                        print(f"seed={seed} {agent:<18} {phase:<6} {task.id:<11} "
                              f"ok={int(rec.success)} calls={rec.llm_calls} "
                              f"tok={rec.input_tokens + rec.output_tokens} t={rec.wall_s:.1f}s"
                              + (f" err={rec.error[:60]}" if rec.error else ""), flush=True)
                        if args.max_llm_calls and total_calls >= args.max_llm_calls:
                            print("LLM call cap reached, stopping.", file=sys.stderr)
                            return


if __name__ == "__main__":
    asyncio.run(main())
