"""Per-run limits: timeouts, plan size, concurrency and budgets."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, fields
from typing import Any

from sir.errors import BudgetExceededError
from sir.tool import ToolSpec


@dataclass(frozen=True)
class Limits:
    """Limits applied to every run of a ``SIR`` instance.

    ``None`` disables a limit. The defaults stop runaway runs without getting
    in the way of normal ones: a run usually makes one to five LLM calls.

    Attributes:
        llm_timeout: seconds allowed for each LLM request.
        tool_timeout: seconds allowed for each tool call. A synchronous tool
            runs in a thread, which Python cannot stop: after the timeout the
            step fails, but the thread finishes in the background.
        max_steps: steps allowed in a plan or in a repair graph.
        max_concurrency: tool calls allowed to run at the same time.
        max_llm_calls: LLM calls per run, counting planning, retries,
            self-healing and the reasoning pass.
        max_llm_tokens: input plus output tokens per run, as reported by the
            provider. Checked after each call.
        max_tool_calls: tool calls per run, counting every ``foreach`` item,
            retry, alternative, repair and replay.
    """

    llm_timeout: float | None = 300.0
    tool_timeout: float | None = 120.0
    max_steps: int | None = 50
    max_concurrency: int | None = 8
    max_llm_calls: int | None = 10
    max_llm_tokens: int | None = None
    max_tool_calls: int | None = 500

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if value is not None and value <= 0:
                raise ValueError(f"Limits.{f.name} must be positive or None, got {value!r}")


class RunBudget:
    """Counters for one run, checked against ``Limits``."""

    def __init__(self, limits: Limits | None = None):
        self.limits = limits or Limits()
        self.llm_calls = 0
        self.llm_tokens = 0
        self.tool_calls = 0
        self._slots = asyncio.Semaphore(self.limits.max_concurrency) if self.limits.max_concurrency else None

    def charge_llm_call(self) -> None:
        """Count an LLM call before it is made."""
        allowed = self.limits.max_llm_calls
        if allowed is not None and self.llm_calls >= allowed:
            raise BudgetExceededError("max_llm_calls", self.llm_calls + 1, allowed)
        tokens = self.limits.max_llm_tokens
        if tokens is not None and self.llm_tokens >= tokens:
            raise BudgetExceededError("max_llm_tokens", self.llm_tokens, tokens)
        self.llm_calls += 1

    def charge_llm_tokens(self, used: int) -> None:
        """Add the tokens of a finished call."""
        self.llm_tokens += used
        allowed = self.limits.max_llm_tokens
        if allowed is not None and self.llm_tokens > allowed:
            raise BudgetExceededError("max_llm_tokens", self.llm_tokens, allowed)

    async def call_tool(self, tool_fn: ToolSpec, args: dict[str, Any]) -> Any:
        """Call a tool within the tool-call budget, concurrency limit and timeout."""
        allowed = self.limits.max_tool_calls
        if allowed is not None and self.tool_calls >= allowed:
            raise BudgetExceededError("max_tool_calls", self.tool_calls + 1, allowed)
        self.tool_calls += 1
        if self._slots is None:
            return await self._timed(tool_fn, args)
        async with self._slots:
            return await self._timed(tool_fn, args)

    async def _timed(self, tool_fn: ToolSpec, args: dict[str, Any]) -> Any:
        timeout = self.limits.tool_timeout
        if timeout is None:
            return await tool_fn(**args)
        try:
            return await asyncio.wait_for(tool_fn(**args), timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"Tool '{tool_fn.name}' timed out after {timeout:g} s") from None
