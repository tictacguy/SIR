"""Run the evaluation and write one JSON line per (task, agent, seed, phase).

Examples:
    python -m evals.run --provider ollama --model qwen3:8b --agents sir,react,react-par --seeds 3
    python -m evals.run --provider bedrock --model <model-id> --agents sir,react-par --seeds 5 --fault-rate 0.2

Each seed runs every task twice: ``first`` with the original prompt, then
``repeat`` with a paraphrase. Agents ending in ``+mem`` keep one memory file
per seed, so ``repeat`` measures what the evolutionary memory buys.

Credentials are read from the environment (for Bedrock: AWS_BEARER_TOKEN_BEDROCK
and AWS_REGION). Nothing is read from .env files.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

from evals.agents import CountingProvider, RunRecord, run_agent
from evals.tasks import TASKS, check
from evals.world import World


def make_provider(name: str, model: str):
    if name == "ollama":
        from sir.providers.llm import OllamaProvider
        return OllamaProvider(model=model)
    if name == "bedrock":
        from sir.providers.llm import BedrockProvider
        return BedrockProvider(model=model)
    raise SystemExit(f"unknown provider {name!r}")


async def run_one(task, agent, seed, phase, inner, args, memory_path) -> RunRecord:
    world = World(seed=seed, fault_rate=args.fault_rate, latency=args.latency)
    provider = CountingProvider(inner)
    prompt = task.prompt if phase == "first" else task.paraphrase
    start = time.perf_counter()
    answer, error = None, None
    try:
        answer = await asyncio.wait_for(
            run_agent(agent, provider, prompt, world.tools(task.tools), memory_path),
            timeout=args.timeout)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
    return RunRecord(
        task=task.id, category=task.category, agent=agent, seed=seed, phase=phase,
        success=error is None and check(task, answer), answer=(answer or "")[:500],
        llm_calls=provider.calls, input_tokens=provider.total_input_tokens,
        output_tokens=provider.total_output_tokens, wall_s=round(time.perf_counter() - start, 3),
        llm_s=round(provider.llm_seconds, 3), tool_calls=len(world.calls),
        tool_faults=sum(1 for c in world.calls if c[2]), error=error)


async def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", required=True, choices=["ollama", "bedrock"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", default="sir,react,react-par")
    ap.add_argument("--categories", default="", help="comma-separated; empty = all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fault-rate", type=float, default=0.0)
    ap.add_argument("--latency", action="store_true", help="simulate per-tool latency")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--max-llm-calls", type=int, default=0, help="stop once this many calls were made (0 = no cap)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    cats = {c for c in args.categories.split(",") if c}
    tasks = [t for t in TASKS if not cats or t.category in cats]
    agents = [a for a in args.agents.split(",") if a]
    inner = make_provider(args.provider, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    total_calls = 0
    with args.out.open("a") as fh, tempfile.TemporaryDirectory() as tmp:
        for seed in range(args.seeds):
            for agent in agents:
                memory_path = os.path.join(tmp, f"{agent}-{seed}.bin")
                for phase in ("first", "repeat"):
                    for task in tasks:
                        rec = await run_one(task, agent, seed, phase, inner, args, memory_path)
                        fh.write(rec.to_json() + "\n")
                        fh.flush()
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
