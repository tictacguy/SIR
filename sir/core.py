"""SIR core engine: single-input-reasoning orchestrator."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, AsyncIterator

from sir.compiler import CompiledDAG, compile_graph
from sir.executor import execute_graph, execute_graph_stream
from sir.errors import BudgetExceededError, CompiledDAGError, GraphValidationError, ProviderError, SIRError
from sir.graph import graph_tools, parse_graph, topological_sort, validate_graph
from sir.healing import compile_heal_prompt, descendants, heal_state, restrict_heal_graph
from sir.limits import Limits, RunBudget
from sir.log import event, failure, run_context
from sir.tracing import span
from sir.memory.store import Memory
from sir.models import ActionGraph, GraphResult, StepResult, StepStatus
from sir.optimizer import optimize_graph
from sir.prompt import compile_prompt, fence_tool_data
from sir.providers.llm import LLMProvider, OllamaProvider
from sir.tool import Approver, ToolSpec

logger = logging.getLogger("sir")

DEFAULT_MAX_TOKENS = 4096
LLM_RETRIES = 2


class SIR:
    """Single-Input-Reasoning engine.

    ``approve`` is called before every call of a tool marked
    ``@tool(dangerous=True)`` with a ``ToolApprovalRequest``, and the call
    runs only if it returns ``True`` (it may be async). Without it, calls of
    dangerous tools are denied and their steps fail with
    ``ToolNotApprovedError``.
    """

    def __init__(
        self,
        provider: LLMProvider | None = None,
        *,
        model: str = "",
        embed_provider: LLMProvider | None = None,
        memory_path: str | Path | None = "dags.bin",
        enable_memory: bool = True,
        enable_optimizer: bool = True,
        enable_speculation: bool = True,
        enable_reasoning: bool = True,
        enable_healing: bool = True,
        tool_mode: str = "adaptive",
        deprecation_threshold: float = 3.0,
        similarity_threshold: float = 0.78,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        llm_retries: int = LLM_RETRIES,
        limits: Limits | None = None,
        deterministic: bool = False,
        approve: Approver | None = None,
    ):
        self.provider = provider or OllamaProvider(model=model or "qwen2.5:14b")
        if not isinstance(self.provider, LLMProvider):
            raise TypeError("provider must be an instance of LLMProvider")
        self.embed_provider = embed_provider
        self.enable_memory = enable_memory
        self.enable_optimizer = enable_optimizer
        self.enable_speculation = enable_speculation
        self.enable_reasoning = enable_reasoning
        self.enable_healing = enable_healing
        self.tool_mode = tool_mode
        self.max_tokens = max_tokens
        self.llm_retries = llm_retries
        self.limits = limits or Limits()
        self.deterministic = deterministic
        self.approve = approve
        self._last_graph: ActionGraph | None = None
        self._last_raw_output: str | None = None
        self._last_reasoning: str | None = None
        self._planning_messages: list[dict[str, str]] = []
        self.memory: Memory | None = None
        if enable_memory and memory_path:
            self.memory = Memory(
                path=memory_path,
                threshold=deprecation_threshold,
                similarity_threshold=similarity_threshold,
            )
            self.memory.set_embedder(embed_provider or self.provider)

    # ── Public API ──────────────────────────────────────────────────

    def run(self, prompt: str, tools: list[ToolSpec], **kwargs: Any) -> GraphResult:
        return asyncio.run(self.arun(prompt, tools, **kwargs))

    async def arun(self, prompt: str, tools: list[ToolSpec], **kwargs: Any) -> GraphResult:
        """Plan and run a task. Raises ``BudgetExceededError`` if a budget in ``limits`` runs out."""
        with run_context() as run_id, span("sir.run", **{"sir.run_id": run_id}) as run_span:
            budget = RunBudget(self.limits, self.approve)
            try:
                result = await self._arun(prompt, tools, budget, **kwargs)
            except Exception as exc:
                _log_run_failed(exc, budget)
                run_span.set_attributes(_usage_attributes(budget))
                raise
            run_span.set_attributes(_usage_attributes(budget))
            return _finish_run(result, budget, run_id)

    async def _arun(self, prompt: str, tools: list[ToolSpec], budget: RunBudget, **kwargs: Any) -> GraphResult:
        tool_map = {t.name: t for t in tools}
        tool_names = set(tool_map.keys())

        # 1. Memory lookup
        prior = await self.memory.find(prompt) if self.memory else None
        if prior:
            event("memory.hit", "Memory hit: %s (used %dx, avg=%.1f)",
                  prior.logic_id, prior.times_used, prior.avg_score,
                  logic_id=prior.logic_id, times_used=prior.times_used, avg_score=prior.avg_score)

        # 2. Compile prompt
        messages = compile_prompt(tools, prompt, prior_logic=prior, tool_mode=self.tool_mode)

        # 3. LLM call → parse → validate
        kwargs.setdefault("max_tokens", self.max_tokens)
        graph = await self._generate_graph(messages, tool_names, budget, **kwargs)

        # 4. Optimize graph (post-LLM compiler passes)
        optimizations: list[str] = []
        if self.enable_optimizer:
            graph, optimizations = optimize_graph(graph, tool_names)
            if optimizations:
                event("plan.optimized", "Optimizations: %s", "; ".join(optimizations),
                      optimizations=optimizations)

        event("plan.ready", "Graph: %d steps, final=%s", len(graph.steps), graph.final_step,
              steps=len(graph.steps), final_step=graph.final_step)

        self._last_graph = graph

        # 5. Execute: each step starts once its dependencies have finished
        result = await execute_graph(
            graph, tool_map, prompt,
            enable_speculation=self.enable_speculation,
            budget=budget,
            deterministic=self.deterministic,
        )
        result.from_memory = prior is not None
        result.optimizations_applied = optimizations

        # 6. Self-healing: repair failed branches
        if self.enable_healing and any(sr.status == StepStatus.FAILED for sr in result.steps):
            with span("sir.heal"):
                result = await self._heal(result, graph, tools, budget, **kwargs)

        # 7. Reasoning pass: LLM decides via nr, with heuristic fallback
        should_reason = graph.needs_reasoning
        if not should_reason and self.enable_reasoning and result.steps:
            should_reason = self._heuristic_needs_reasoning(prompt)
        if should_reason and result.steps:
            with span("sir.reasoning"):
                reasoning = await self._reasoning_pass(messages, result, budget)
            if reasoning:
                self._last_reasoning = reasoning
                result.reasoning = reasoning
                result.final_result = reasoning

        # 8. Memory
        if self.memory:
            if prior and graph.prior_scores:
                self.memory.update_scores(prior.logic_id, graph.prior_scores, result)
            elif prior:
                # Auto-score from execution results even without LLM scores
                self.memory.auto_score(prior.logic_id, result)
            if not prior:
                record = await self.memory.store(prompt, graph)
                # Auto-score the first run too
                self.memory.auto_score(record.logic_id, result)

        return result

    async def arun_stream(
        self, prompt: str, tools: list[ToolSpec], **kwargs: Any
    ) -> AsyncIterator[StepResult | GraphResult]:
        """Like ``arun``, but yield each step result as it finishes, then the ``GraphResult``."""
        with run_context() as run_id:
            budget = RunBudget(self.limits, self.approve)
            try:
                async for item in self._arun_stream(prompt, tools, budget, **kwargs):
                    if isinstance(item, GraphResult):
                        item = _finish_run(item, budget, run_id)
                    yield item
            except Exception as exc:
                _log_run_failed(exc, budget)
                raise

    async def _arun_stream(
        self, prompt: str, tools: list[ToolSpec], budget: RunBudget, **kwargs: Any
    ) -> AsyncIterator[StepResult | GraphResult]:
        tool_map = {t.name: t for t in tools}
        tool_names = set(tool_map.keys())

        prior = await self.memory.find(prompt) if self.memory else None
        messages = compile_prompt(tools, prompt, prior_logic=prior, tool_mode=self.tool_mode)
        kwargs.setdefault("max_tokens", self.max_tokens)
        graph = await self._generate_graph(messages, tool_names, budget, **kwargs)

        optimizations: list[str] = []
        if self.enable_optimizer:
            graph, optimizations = optimize_graph(graph, tool_names)

        self._last_graph = graph
        all_steps: list[StepResult] = []
        t0 = time.perf_counter()

        async for step_result in execute_graph_stream(
            graph, tool_map, prompt, enable_speculation=self.enable_speculation, budget=budget,
            deterministic=self.deterministic,
        ):
            all_steps.append(step_result)
            yield step_result

        final = None
        if graph.final_step:
            for sr in all_steps:
                if sr.step_id == graph.final_step and sr.status == StepStatus.SUCCESS:
                    final = sr.result
                    break
        if final is None:
            for sr in reversed(all_steps):
                if sr.status == StepStatus.SUCCESS and sr.result is not None:
                    final = sr.result
                    break

        # Reasoning pass
        reasoning = None
        temp_result = GraphResult(
            prompt=prompt, steps=all_steps, final_result=final,
            total_duration_ms=(time.perf_counter() - t0) * 1000,
        )
        if self.enable_reasoning and all_steps and (graph.needs_reasoning or self._heuristic_needs_reasoning(prompt)):
            with span("sir.reasoning"):
                reasoning = await self._reasoning_pass(messages, temp_result, budget)
            if reasoning:
                self._last_reasoning = reasoning
                final = reasoning

        result = GraphResult(
            prompt=prompt,
            steps=all_steps,
            final_result=final,
            reasoning=reasoning,
            total_duration_ms=(time.perf_counter() - t0) * 1000,
            from_memory=prior is not None,
            optimizations_applied=optimizations,
        )

        if self.memory:
            if prior and graph.prior_scores:
                self.memory.update_scores(prior.logic_id, graph.prior_scores, result)
            elif prior:
                self.memory.auto_score(prior.logic_id, result)
            if not prior:
                record = await self.memory.store(prompt, graph)
                self.memory.auto_score(record.logic_id, result)

        yield result

    # ── Reasoning pass ──────────────────────────────────────────

    @staticmethod
    def _heuristic_needs_reasoning(prompt: str) -> bool:
        """Lightweight fallback when the LLM doesn't set nr=true."""
        p = prompt.lower()
        signals = [
            "explain", "analyze", "analyse", "summarize", "summarise",
            "describe", "compare", "evaluate", "interpret", "conclude",
            "what do you think", "what does", "what is the", "why ",
            "in your own words", "your opinion", "insight", "recommend",
            "main idea", "core idea", "key takeaway", "overview",
            "sentiment", "implication", "significance", "meaning",
            "pros and cons", "relationship between", "difference between",
        ]
        return any(s in p for s in signals)

    async def _reasoning_pass(
        self,
        planning_messages: list[dict[str, str]],
        result: GraphResult,
        budget: RunBudget,
    ) -> str | None:
        """Inject tool results into the conversation and ask the LLM to reason.

        This is the second (and final) LLM call in the SIR pipeline.
        It reuses the planning conversation context, appends compressed
        tool results, and asks the LLM to produce a final answer.

        Returns None if all steps failed or reasoning is unnecessary.
        """
        successful = [
            sr for sr in result.steps
            if sr.status == StepStatus.SUCCESS and sr.result is not None
        ]
        if not successful:
            return None

        # Compress results: step_id -> truncated result
        results_compact = {}
        for sr in successful:
            val = str(sr.result)
            # Truncate large results to save tokens
            if len(val) > 2000:
                val = val[:1800] + "\n...[truncated]"
            results_compact[sr.step_id] = val

        # Tool outputs are untrusted: fence them and keep the instructions outside
        results_text, data_note = fence_tool_data(list(results_compact.items()))

        # Continue the same conversation
        reasoning_messages = list(planning_messages)
        reasoning_messages.append({
            "role": "assistant",
            "content": self._last_raw_output or "",
        })
        reasoning_messages.append({
            "role": "user",
            "content": (
                f"Tool execution complete. {data_note}\n\n"
                f"Results:\n{results_text}\n\n"
                "Based on these results, provide the final answer to the original request. "
                "Be concise and direct. Output ONLY the answer, no JSON, no metadata."
            ),
        })

        try:
            event("reasoning.start", "Reasoning pass: sending %d chars of tool results", len(results_text),
                  chars=len(results_text))
            reasoning = await self._llm(
                budget, reasoning_messages, json_mode=False, max_tokens=self.max_tokens,
            )
            event("reasoning.done", "Reasoning pass: %d chars", len(reasoning or ""), chars=len(reasoning or ""))
            logger.debug("Reasoning pass result: %s", reasoning[:200] if reasoning else "None")
            return reasoning.strip() if reasoning and reasoning.strip() else None
        except BudgetExceededError:
            raise
        except Exception as exc:
            failure("reasoning.failed", "Reasoning pass failed", error=exc)
            return None

    # ── Self-healing ────────────────────────────────────────────────

    async def _heal(
        self,
        result: GraphResult,
        graph: ActionGraph,
        tools: list[ToolSpec],
        budget: RunBudget,
        **kwargs: Any,
    ) -> GraphResult:
        """Repair failed steps in rounds, within the self-healing limits.

        Each round asks the model for a repair graph for the steps that are
        still failed, then runs it, with the steps below them, on top of the
        results so far. Rounds stop when no step fails, at
        ``max_heal_rounds``, or when ``max_heal_tokens`` is used up.
        """
        limits = self.limits
        tokens_at_start = budget.llm_tokens
        plan = graph
        rounds = 0
        while limits.max_heal_rounds is None or rounds < limits.max_heal_rounds:
            failed = {sr.step_id for sr in result.steps if sr.status == StepStatus.FAILED}
            if not failed:
                break
            spent = budget.llm_tokens - tokens_at_start
            if limits.max_heal_tokens is not None and spent >= limits.max_heal_tokens:
                event("heal.stopped", "Self-healing stopped: %d tokens used, max_heal_tokens is %d",
                      spent, limits.max_heal_tokens, reason="max_heal_tokens", tokens=spent)
                break
            rounds += 1
            try:
                plan = await self._heal_round(rounds, result, plan, failed, tools, budget)
            except BudgetExceededError:
                raise
            except Exception as exc:
                failure("heal.failed", "Self-healing failed", error=exc, round=rounds)

        completed, _ = heal_state(result, plan.steps)
        if graph.final_step in completed:
            result.final_result = completed[graph.final_step]
        return result

    async def _heal_round(
        self,
        round_no: int,
        result: GraphResult,
        plan: ActionGraph,
        failed: set[str],
        tools: list[ToolSpec],
        budget: RunBudget,
    ) -> ActionGraph:
        """One repair round. Updates ``result.steps`` and returns the plan with the repair applied."""
        tool_map = {t.name: t for t in tools}
        heal_messages = compile_heal_prompt(tools, result, plan)
        if not heal_messages:
            return plan
        event("heal.start", "Self-healing: repairing %d failed step(s)", len(failed),
              failed_steps=sorted(failed), round=round_no)
        raw = await self._llm(budget, heal_messages, max_tokens=self.max_tokens)
        repair = parse_graph(raw)
        restrict_heal_graph(repair, plan, failed)
        completed, unfinished = heal_state(result, plan.steps)
        validate_graph(repair, set(tool_map), max_steps=self.limits.max_heal_steps or self.limits.max_steps,
                       external=completed.keys() | unfinished)

        # The plan with the repair applied: failed steps replaced where they
        # were, new steps at the end
        repair_steps = {s.id: s for s in repair.steps}
        steps = [repair_steps.get(s.id, s) for s in plan.steps]
        steps += [s for s in repair.steps if s.id not in unfinished]
        plan = plan.model_copy(update={"steps": steps})

        # Run the repair and the steps below it, which did not run; the steps
        # that succeeded keep their results and are not called again
        rerun = repair_steps.keys() | (descendants(set(repair_steps), steps) - completed.keys())
        repair_run = await execute_graph(
            plan.model_copy(update={"steps": [s for s in steps if s.id in rerun]}),
            tool_map, result.prompt,
            enable_speculation=self.enable_speculation,
            budget=budget,
            deterministic=self.deterministic,
            completed=completed,
            failed=unfinished - rerun,
        )

        outcomes: dict[str, list[StepResult]] = {}
        for sr in (*[sr for sr in result.steps if sr.step_id not in rerun], *repair_run.steps):
            outcomes.setdefault(sr.step_id, []).append(sr)
        for sr in repair_run.steps:
            sr.healed = sr.status == StepStatus.SUCCESS
        result.steps = [sr for s in steps for sr in outcomes.get(s.id, [])]

        repaired = [sr.step_id for sr in repair_run.steps
                    if sr.step_id in repair_steps and sr.status == StepStatus.SUCCESS]
        if repaired:
            result.healed = True
            event("heal.done", "Self-healing: repaired %d step(s)", len(repaired),
                  repaired_steps=list(dict.fromkeys(repaired)), round=round_no)
        return plan

    # ── Compile-Once, Run-Anywhere ────────────────────────────────

    async def compile(self, prompt: str, tools: list[ToolSpec], path: str | Path = "compiled.sirx", **kwargs: Any) -> CompiledDAG:
        """Plan + optimise a DAG, then compile it to a binary .sirx file.

        The resulting file can be executed with ``run_compiled`` without
        any LLM call: zero inference latency, zero token cost.
        """
        tool_map = {t.name: t for t in tools}
        tool_names = set(tool_map.keys())

        prior = await self.memory.find(prompt) if self.memory else None
        messages = compile_prompt(tools, prompt, prior_logic=prior, tool_mode=self.tool_mode)
        kwargs.setdefault("max_tokens", self.max_tokens)
        graph = await self._generate_graph(messages, tool_names, RunBudget(self.limits), **kwargs)

        if self.enable_optimizer:
            graph, _ = optimize_graph(graph, tool_names)

        # The .sirx file records only the tools this plan uses
        compiled = compile_graph(graph, prompt, sorted(graph_tools(graph)))
        compiled.save(path)
        event("compile.saved", "Compiled DAG saved to %s (%d steps)", path, len(graph.steps),
              path=str(path), steps=len(graph.steps))
        return compiled

    @staticmethod
    async def run_compiled(
        path: str | Path,
        tools: list[ToolSpec],
        *,
        enable_speculation: bool = True,
        limits: Limits | None = None,
        deterministic: bool = False,
        approve: Approver | None = None,
    ) -> GraphResult:
        """Execute a pre-compiled .sirx DAG with zero LLM calls.

        ``limits`` applies the tool limits (timeouts, concurrency, tool-call
        budget, ``max_steps``); the defaults of ``Limits`` apply if omitted.
        ``deterministic`` runs one tool call at a time in a fixed order, as in
        ``execute_graph``. ``approve`` decides on calls of dangerous tools, as
        in ``SIR``; without it they are denied.
        """
        compiled = CompiledDAG.load(path)
        allowed = set(compiled.tool_names)
        budget = RunBudget(limits, approve)
        max_steps = budget.limits.max_steps
        if max_steps is not None and len(compiled.graph.steps) > max_steps:
            raise CompiledDAGError(f"Compiled DAG has {len(compiled.graph.steps)} steps, max_steps is {max_steps}")

        # The file is untrusted: reject, do not repair, what validation would fix
        ids = [s.id for s in compiled.graph.steps]
        if len(ids) != len(set(ids)):
            raise CompiledDAGError("Compiled DAG has duplicate step ids")
        try:
            topological_sort(compiled.graph.steps)
        except GraphValidationError as exc:
            raise CompiledDAGError(f"Compiled DAG is not a valid graph: {exc}") from exc
        undeclared = graph_tools(compiled.graph) - allowed
        if undeclared:
            raise CompiledDAGError(f"Compiled DAG uses tools it does not declare: {sorted(undeclared)}")
        provided = {t.name: t for t in tools}
        missing = allowed - provided.keys()
        if missing:
            raise CompiledDAGError(f"Compiled DAG requires tools not provided: {sorted(missing)}")
        # Only the declared tools are reachable, even if more were passed
        tool_map = {name: provided[name] for name in allowed}

        with run_context() as run_id, span("sir.run", **{"sir.run_id": run_id, "sir.compiled": True}) as run_span:
            try:
                result = await execute_graph(
                    compiled.graph, tool_map, compiled.prompt,
                    enable_speculation=enable_speculation,
                    budget=budget,
                    deterministic=deterministic,
                )
            except Exception as exc:
                _log_run_failed(exc, budget)
                run_span.set_attributes(_usage_attributes(budget))
                raise
            run_span.set_attributes(_usage_attributes(budget))
            return _finish_run(result, budget, run_id)

    async def _llm(self, budget: RunBudget, messages: list[dict[str, str]], *,
                   json_mode: bool = True, **kwargs: Any) -> str:
        """The single path to the provider: budget, timeout, token accounting.

        Providers receive ``max_tokens``, ``timeout`` (seconds or None) and
        ``json_mode`` (True when the answer must be a JSON graph).
        """
        budget.charge_llm_call()
        timeout = self.limits.llm_timeout
        with span("sir.llm", **{"sir.llm.json_mode": json_mode}) as llm_span:
            call = self.provider.generate(messages, timeout=timeout, json_mode=json_mode, **kwargs)
            t0 = time.perf_counter()
            try:
                raw = await (asyncio.wait_for(call, timeout) if timeout else call)
            except asyncio.TimeoutError:
                raise TimeoutError(f"LLM request timed out after {timeout:g} s") from None
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                budget.llm_ms += elapsed_ms
            input_tokens, output_tokens = self.provider.last_input_tokens, self.provider.last_output_tokens
            llm_span.set_attributes({"gen_ai.usage.input_tokens": input_tokens,
                                     "gen_ai.usage.output_tokens": output_tokens})
        event("llm.call", "LLM call: %d input, %d output tokens, %.0f ms",
              input_tokens, output_tokens, elapsed_ms, level=logging.DEBUG,
              input_tokens=input_tokens, output_tokens=output_tokens, duration_ms=round(elapsed_ms, 3))
        budget.charge_llm_tokens(input_tokens, output_tokens)
        return raw

    async def _generate_graph(self, messages, tool_names, budget: RunBudget, **kwargs):
        """Ask the provider for a graph, retrying on any failure.

        Raises ``ProviderError`` if the last attempt failed in the provider,
        ``GraphValidationError`` if it returned output that is not a valid graph,
        ``BudgetExceededError`` as soon as a budget runs out.
        """
        with span("sir.plan") as plan_span:
            return await self._plan_attempts(messages, tool_names, budget, plan_span, **kwargs)

    async def _plan_attempts(self, messages, tool_names, budget: RunBudget, plan_span: Any, **kwargs):
        last_err: SIRError | None = None
        for attempt in range(max(self.llm_retries, 0) + 1):
            plan_span.set_attribute("sir.plan.attempts", attempt + 1)
            try:
                raw = await self._llm(budget, messages, **kwargs)
            except BudgetExceededError:
                raise
            except Exception as exc:
                last_err = ProviderError(f"LLM provider call failed: {exc}")
                last_err.__cause__ = exc
            else:
                self._last_raw_output = raw
                try:
                    graph = parse_graph(raw)
                    validate_graph(graph, tool_names, max_steps=self.limits.max_steps)
                    plan_span.set_attribute("sir.plan.steps", len(graph.steps))
                    return graph
                except GraphValidationError as exc:
                    last_err = exc
                except Exception as exc:
                    last_err = GraphValidationError(f"Invalid action graph: {exc}")
                    last_err.__cause__ = exc
            failure("plan.attempt_failed", "LLM attempt %d failed", attempt + 1, error=last_err, attempt=attempt + 1)
            if attempt < self.llm_retries:
                await asyncio.sleep(1.0 * (attempt + 1))
        assert last_err is not None
        raise last_err


def _finish_run(result: GraphResult, budget: RunBudget, run_id: str) -> GraphResult:
    """Attach usage and run id to a finished run and log ``run.finished``."""
    result.usage = budget.usage()
    result.run_id = run_id
    statuses = [sr.status for sr in result.steps]
    event(
        "run.finished", "Run finished: %d steps (%d failed), LLM calls: %d, tool calls: %d",
        len(statuses), statuses.count(StepStatus.FAILED), budget.llm_calls, budget.tool_calls,
        steps=len(statuses), failed=statuses.count(StepStatus.FAILED), skipped=statuses.count(StepStatus.SKIPPED),
        healed=result.healed, from_memory=result.from_memory, **result.usage.model_dump(),
    )
    return result


def _log_run_failed(exc: Exception, budget: RunBudget) -> None:
    failure("run.failed", "Run failed", error=exc, **budget.usage().model_dump())


def _usage_attributes(budget: RunBudget) -> dict[str, Any]:
    return {f"sir.usage.{key}": value for key, value in budget.usage().model_dump().items()}
