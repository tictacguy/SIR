"""SIR core engine — single-input-reasoning orchestrator."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, AsyncIterator

from sir.executor import execute_graph, execute_graph_stream
from sir.graph import GraphValidationError, parse_graph, validate_graph
from sir.memory.store import Memory
from sir.models import GraphResult, StepResult, StepStatus
from sir.optimizer import optimize_graph
from sir.prompt import compile_prompt
from sir.providers.llm import LLMProvider, OllamaProvider
from sir.tool import ToolSpec

logger = logging.getLogger("sir")

DEFAULT_MAX_TOKENS = 4096
LLM_RETRIES = 2


class SIR:
    """Single-Input-Reasoning engine."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        *,
        model: str = "qwen2.5:14b",
        memory_path: str | Path | None = "dags.bin",
        enable_memory: bool = True,
        enable_optimizer: bool = True,
        enable_speculation: bool = True,
        tool_mode: str = "adaptive",
        deprecation_threshold: float = 3.0,
        similarity_threshold: float = 0.78,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        llm_retries: int = LLM_RETRIES,
    ):
        self.provider = provider or OllamaProvider(model=model)
        if not isinstance(self.provider, LLMProvider):
            raise TypeError("provider must be an instance of LLMProvider")
        self.enable_memory = enable_memory
        self.enable_optimizer = enable_optimizer
        self.enable_speculation = enable_speculation
        self.tool_mode = tool_mode
        self.max_tokens = max_tokens
        self.llm_retries = llm_retries
        self.memory: Memory | None = None
        if enable_memory and memory_path:
            self.memory = Memory(
                path=memory_path,
                threshold=deprecation_threshold,
                similarity_threshold=similarity_threshold,
            )
            self.memory.set_embedder(self.provider)

    # ── Public API ──────────────────────────────────────────────────

    def run(self, prompt: str, tools: list[ToolSpec], **kwargs: Any) -> GraphResult:
        return asyncio.run(self.arun(prompt, tools, **kwargs))

    async def arun(self, prompt: str, tools: list[ToolSpec], **kwargs: Any) -> GraphResult:
        tool_map = {t.name: t for t in tools}
        tool_names = set(tool_map.keys())

        # 1. Memory lookup
        prior = await self.memory.find(prompt) if self.memory else None
        if prior:
            logger.info("Memory hit: %s (used %dx, avg=%.1f)",
                        prior.logic_id, prior.times_used, prior.avg_score)

        # 2. Compile prompt
        messages = compile_prompt(tools, prompt, prior_logic=prior, tool_mode=self.tool_mode)

        # 3. LLM call → parse → validate
        kwargs.setdefault("max_tokens", self.max_tokens)
        graph = await self._generate_graph(messages, tool_names, **kwargs)

        # 4. Optimize graph (post-LLM compiler passes)
        optimizations = []
        if self.enable_optimizer:
            graph, optimizations = optimize_graph(graph, tool_names)
            if optimizations:
                logger.info("Optimizations: %s", "; ".join(optimizations))

        logger.info("Graph: %d steps, final=%s", len(graph.steps), graph.final_step)

        # 5. Execute with speculative execution
        result = await execute_graph(
            graph, tool_map, prompt,
            enable_speculation=self.enable_speculation,
        )
        result.from_memory = prior is not None
        result.optimizations_applied = optimizations

        # 6. Memory
        if self.memory:
            if prior and graph.prior_scores:
                self.memory.update_scores(prior.logic_id, graph.prior_scores, result)
            if not prior:
                await self.memory.store(prompt, graph)

        return result

    async def arun_stream(
        self, prompt: str, tools: list[ToolSpec], **kwargs: Any
    ) -> AsyncIterator[StepResult | GraphResult]:
        tool_map = {t.name: t for t in tools}
        tool_names = set(tool_map.keys())

        prior = await self.memory.find(prompt) if self.memory else None
        messages = compile_prompt(tools, prompt, prior_logic=prior, tool_mode=self.tool_mode)
        kwargs.setdefault("max_tokens", self.max_tokens)
        graph = await self._generate_graph(messages, tool_names, **kwargs)

        optimizations = []
        if self.enable_optimizer:
            graph, optimizations = optimize_graph(graph, tool_names)

        all_steps: list[StepResult] = []
        t0 = time.perf_counter()

        async for step_result in execute_graph_stream(graph, tool_map, prompt):
            all_steps.append(step_result)
            yield step_result

        final = None
        if graph.final_step:
            for sr in all_steps:
                if sr.step_id == graph.final_step and sr.status == StepStatus.SUCCESS:
                    final = sr.result
                    break

        result = GraphResult(
            prompt=prompt,
            steps=all_steps,
            final_result=final,
            total_duration_ms=(time.perf_counter() - t0) * 1000,
            from_memory=prior is not None,
            optimizations_applied=optimizations,
        )

        if self.memory:
            if prior and graph.prior_scores:
                self.memory.update_scores(prior.logic_id, graph.prior_scores, result)
            if not prior:
                await self.memory.store(prompt, graph)

        yield result

    # ── LLM call with retry ─────────────────────────────────────────

    async def _generate_graph(self, messages, tool_names, **kwargs):
        last_err = None
        for attempt in range(self.llm_retries + 1):
            try:
                raw = await self.provider.generate(messages, **kwargs)
                graph = parse_graph(raw)
                validate_graph(graph, tool_names)
                return graph
            except (GraphValidationError, Exception) as exc:
                last_err = exc
                logger.warning("LLM attempt %d failed: %s", attempt + 1, exc)
                if attempt < self.llm_retries:
                    await asyncio.sleep(1.0 * (attempt + 1))
        raise last_err
