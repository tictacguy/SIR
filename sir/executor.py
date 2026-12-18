"""Async graph executor: dependency-driven scheduling, fan-out, retry, alternative racing."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator, Callable, Awaitable

from sir.errors import BudgetExceededError, ToolArgumentError
from sir.limits import RunBudget
from sir.log import event, failure
from sir.graph import evaluate_condition, resolve_refs, topological_sort
from sir.models import ActionGraph, GraphResult, Step, StepResult, StepStatus
from sir.tool import ToolSpec

StepCallback = Callable[[StepResult], Awaitable[None]] | None


async def execute_graph(
    graph: ActionGraph,
    tools: dict[str, ToolSpec],
    user_prompt: str,
    on_step: StepCallback = None,
    enable_speculation: bool = True,
    budget: RunBudget | None = None,
) -> GraphResult:
    """Run a graph and collect the results.

    ``enable_speculation`` keeps its name for compatibility. When True, each
    step starts as soon as all of its own dependencies have finished. When
    False, steps run in topological layers: a layer starts only when the whole
    previous layer has finished. In both modes a step never starts before its
    dependencies and runs once.

    ``budget`` carries the run's limits and counters; without one, the
    default ``Limits`` apply. ``BudgetExceededError`` propagates, after the
    steps still running have been cancelled.
    """
    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    step_results: list[StepResult] = []
    budget = budget or RunBudget()
    async for outcome in _run_steps(graph, tools, results, on_step, enable_speculation, budget):
        step_results.extend(outcome if isinstance(outcome, list) else [outcome])

    # Report steps in plan order, whatever order they finished in
    order = {s.id: i for i, s in enumerate(graph.steps)}
    step_results.sort(key=lambda sr: order.get(sr.step_id, len(order)))

    final = results.get(graph.final_step) if graph.final_step else None
    # Fallback chain: if designated final_step has no result, walk backwards
    if final is None:
        # Try leaf nodes (steps no one depends on)
        depended_on = set()
        for s in graph.steps:
            depended_on.update(s.depends_on)
        for s in reversed(graph.steps):
            if s.id not in depended_on and s.id in results:
                final = results[s.id]
                break
        # Last resort: last successful result in plan order
        if final is None:
            for sr in reversed(step_results):
                if sr.status == StepStatus.SUCCESS and sr.result is not None:
                    final = sr.result
                    break
    return GraphResult(
        prompt=user_prompt,
        steps=step_results,
        final_result=final,
        total_duration_ms=(time.perf_counter() - t0) * 1000,
        usage=budget.usage(),
    )


async def execute_graph_stream(
    graph: ActionGraph,
    tools: dict[str, ToolSpec],
    user_prompt: str,
    enable_speculation: bool = True,
    budget: RunBudget | None = None,
) -> AsyncIterator[StepResult]:
    """Like ``execute_graph``, but yield each step result as it finishes."""
    results: dict[str, Any] = {}
    async for outcome in _run_steps(graph, tools, results, None, enable_speculation, budget or RunBudget()):
        for sr in outcome if isinstance(outcome, list) else [outcome]:
            yield sr


# ── Scheduling ──────────────────────────────────────────────────────

async def _run_steps(
    graph: ActionGraph,
    tools: dict[str, ToolSpec],
    results: dict[str, Any],
    on_step: StepCallback,
    eager: bool,
    budget: RunBudget,
) -> AsyncIterator[StepResult | list[StepResult]]:
    """Start each step only after all its dependencies have finished.

    Yields the outcome of every step as it finishes (a list for ``foreach``)
    and records it in ``results``. Steps still running when the caller stops
    iterating, or when the surrounding task is cancelled, are cancelled and
    awaited before this generator returns.
    """
    topological_sort(graph.steps)  # raises GraphValidationError on a cycle
    ids = {s.id for s in graph.steps}
    failed_ids: set[str] = set()
    finished: set[str] = set()
    pending = list(graph.steps)
    running: dict[asyncio.Task, Step] = {}

    try:
        while pending or running:
            if eager or not running:
                ready = [s for s in pending if all(d in finished or d not in ids for d in s.depends_on)]
                for step in ready:
                    pending.remove(step)
                    task = asyncio.create_task(_execute_step(step, tools, results, failed_ids, budget, on_step))
                    running[task] = step
            if not running:
                break  # nothing can start: only possible with unknown dependencies
            done, _ = await asyncio.wait(
                running, return_when=asyncio.FIRST_COMPLETED if eager else asyncio.ALL_COMPLETED,
            )
            # Plan order within a batch keeps results deterministic
            for task in sorted(done, key=lambda t: graph.steps.index(running[t])):
                step = running.pop(task)
                exc = task.exception()
                if isinstance(exc, BudgetExceededError):
                    raise exc  # stops the run; the finally block cancels the rest
                outcome = task.result() if exc is None else StepResult(
                    step_id=step.id, tool=step.tool, args=step.args,
                    status=StepStatus.FAILED, error=str(exc),
                )
                _record(outcome, results, failed_ids)
                finished.add(step.id)
                yield outcome
    finally:
        await _cancel_and_wait(list(running))


def _record(outcome: StepResult | list[StepResult], results: dict[str, Any], failed_ids: set[str]) -> None:
    for sr in outcome if isinstance(outcome, list) else [outcome]:
        fields = {"step_id": sr.step_id, "tool": sr.tool, "status": sr.status.value,
                  "duration_ms": round(sr.duration_ms, 3)}
        if sr.status == StepStatus.FAILED:
            # The error text can quote tool output: only at DEBUG
            failure("step.finished", "Step %s (%s): failed", sr.step_id, sr.tool,
                    error=sr.error or "", level=logging.INFO, **fields)
        else:
            event("step.finished", "Step %s (%s): %s", sr.step_id, sr.tool, sr.status.value,
                  level=logging.DEBUG, error=sr.error, **fields)
    if isinstance(outcome, list):
        # Foreach results: collect all successes into a list under the step_id
        successes = [s.result for s in outcome if s.status == StepStatus.SUCCESS]
        if successes:
            results[outcome[0].step_id] = successes
        if any(s.status in (StepStatus.FAILED, StepStatus.SKIPPED) for s in outcome):
            failed_ids.add(outcome[0].step_id)
    elif outcome.status == StepStatus.SUCCESS:
        results[outcome.step_id] = outcome.result
    elif outcome.status in (StepStatus.FAILED, StepStatus.SKIPPED):
        failed_ids.add(outcome.step_id)


async def _gather_all(coros: list) -> list:
    """Like ``asyncio.gather``, but cancel the others as soon as one raises."""
    tasks = [asyncio.create_task(c) for c in coros]
    try:
        return await asyncio.gather(*tasks)
    finally:
        await _cancel_and_wait(tasks)


async def _cancel_and_wait(tasks: list[asyncio.Task]) -> None:
    pending = [t for t in tasks if not t.done()]
    for t in pending:
        t.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


# ── Alternative racing (DAG branching) ──────────────────────────────

async def _race_alternatives(
    step: Step,
    tools: dict[str, ToolSpec],
    results: dict[str, Any],
    budget: RunBudget,
    on_step: StepCallback = None,
) -> StepResult:
    """Run the primary tool + all alternatives in parallel, pick winner by select strategy."""
    candidates: list[tuple[str, dict[str, Any], ToolSpec]] = []

    # Primary
    tool_fn = tools.get(step.tool)
    if tool_fn:
        candidates.append((step.tool, step.args, tool_fn))

    # Alternatives
    for alt in step.alternatives:
        alt_fn = tools.get(alt.tool)
        if alt_fn:
            candidates.append((alt.tool, alt.args, alt_fn))

    if not candidates:
        return StepResult(
            step_id=step.id, tool=step.tool, args=step.args,
            status=StepStatus.FAILED, error="No valid tools for racing",
        )

    async def _run_candidate(tool_name: str, args: dict, fn: ToolSpec) -> StepResult:
        resolved = resolve_refs(args, results)
        t0 = time.perf_counter()
        try:
            result = await budget.call_tool(fn, resolved)
            return StepResult(
                step_id=step.id, tool=tool_name, args=resolved,
                status=StepStatus.SUCCESS, result=result,
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        except BudgetExceededError:
            raise
        except Exception as exc:
            return StepResult(
                step_id=step.id, tool=tool_name, args=resolved,
                status=StepStatus.FAILED, error=str(exc),
                duration_ms=(time.perf_counter() - t0) * 1000,
            )

    strategy = (step.select or "fastest").lower()

    if strategy == "fastest":
        # Return first successful result
        tasks = [asyncio.create_task(_run_candidate(*c)) for c in candidates]
        winner = None
        try:
            for coro in asyncio.as_completed(tasks):
                sr = await coro
                if sr.status == StepStatus.SUCCESS:
                    winner = sr
                    break
        finally:
            await _cancel_and_wait(tasks)
        if not winner:
            # All failed: return last
            winner = sr
    else:
        # Run all, pick by strategy
        all_results = await _gather_all([_run_candidate(*c) for c in candidates])
        successes = [r for r in all_results if r.status == StepStatus.SUCCESS]
        if not successes:
            winner = all_results[0]
        elif strategy == "shortest":
            winner = min(successes, key=lambda r: len(str(r.result or "")))
        elif strategy == "longest":
            winner = max(successes, key=lambda r: len(str(r.result or "")))
        else:
            winner = successes[0]

    if on_step and winner:
        await on_step(winner)
    return winner


# ── Main step execution ─────────────────────────────────────────────

async def _execute_step(
    step: Step,
    tools: dict[str, ToolSpec],
    results: dict[str, Any],
    failed_ids: set[str],
    budget: RunBudget,
    on_step: StepCallback = None,
) -> StepResult | list[StepResult]:
    # Skip if any dependency failed
    failed_deps = [d for d in step.depends_on if d in failed_ids]
    if failed_deps:
        sr = StepResult(
            step_id=step.id, tool=step.tool, args=step.args,
            status=StepStatus.SKIPPED,
            error=f"Skipped: dependency {', '.join(failed_deps)} failed",
        )
        if on_step:
            await on_step(sr)
        return sr

    # Condition check
    if step.condition and not evaluate_condition(step.condition, results):
        sr = StepResult(
            step_id=step.id, tool=step.tool, args=step.args,
            status=StepStatus.SKIPPED,
        )
        if on_step:
            await on_step(sr)
        return sr

    # DAG branching: race alternatives
    if step.alternatives:
        return await _race_alternatives(step, tools, results, budget, on_step)

    # Unknown tool
    tool_fn = tools.get(step.tool)
    if not tool_fn:
        sr = StepResult(
            step_id=step.id, tool=step.tool, args=step.args,
            status=StepStatus.FAILED, error=f"Unknown tool: {step.tool}",
        )
        if on_step:
            await on_step(sr)
        return sr

    # Fan-out (foreach)
    if step.foreach:
        if isinstance(step.foreach, list):
            # Inline array: foreach over literal values
            items = step.foreach
        elif isinstance(step.foreach, str) and step.foreach.startswith("$"):
            ref_id = step.foreach[1:].split(".")[0]
            items = results.get(ref_id, [])
            if not isinstance(items, list):
                items = [items]
        else:
            items = [step.foreach]
        if not items:
            sr = StepResult(
                step_id=step.id, tool=step.tool, args=step.args,
                status=StepStatus.SKIPPED, error="foreach: empty list",
            )
            if on_step:
                await on_step(sr)
            return [sr]
        coros = [
            _run_with_retry(step, tool_fn, {**results, "$item": item}, budget, on_step)
            for item in items
        ]
        return await _gather_all(coros)

    return await _run_with_retry(step, tool_fn, results, budget, on_step)


async def _run_with_retry(
    step: Step,
    tool_fn: ToolSpec,
    results: dict[str, Any],
    budget: RunBudget,
    on_step: StepCallback = None,
) -> StepResult:
    resolved = resolve_refs(step.args, results)
    last_err: str | None = None

    for attempt in range(step.retry + 1):
        t0 = time.perf_counter()
        try:
            result = await budget.call_tool(tool_fn, resolved)
            sr = StepResult(
                step_id=step.id, tool=step.tool, args=resolved,
                status=StepStatus.SUCCESS, result=result,
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
            if on_step:
                await on_step(sr)
            return sr
        except BudgetExceededError:
            raise
        except ToolArgumentError as exc:
            # Same arguments would fail the same way: do not retry
            last_err = f"[attempt {attempt + 1}] {exc}"
            break
        except Exception as exc:
            last_err = f"[attempt {attempt + 1}] {exc}"
            if attempt < step.retry:
                await asyncio.sleep(0.5 * (attempt + 1))

    sr = StepResult(
        step_id=step.id, tool=step.tool, args=resolved,
        status=StepStatus.FAILED, error=last_err,
    )
    if on_step:
        await on_step(sr)
    return sr
