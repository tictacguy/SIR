"""Per-run limits: timeouts, plan size, concurrency and budgets."""

from __future__ import annotations

import asyncio
import copy
import inspect
import time
from dataclasses import dataclass, fields
from typing import Any

from sir.errors import BudgetExceededError, ToolNotApprovedError
from sir.log import event, failure
from sir.models import Usage
from sir.tool import Approver, ToolApprovalRequest, ToolSpec
from sir.tracing import span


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
        max_steps: steps allowed in a plan, and in a repair graph unless
            ``max_heal_steps`` is set.
        max_concurrency: tool calls allowed to run at the same time.
        max_llm_calls: LLM calls per run, counting planning, retries,
            self-healing and the reasoning pass.
        max_llm_tokens: input plus output tokens per run, as reported by the
            provider. Checked after each call.
        max_tool_calls: tool calls per run, counting every ``foreach`` item,
            retry, alternative, repair and replay.
        max_heal_rounds: self-healing rounds per run. Each round is one LLM
            call that repairs the steps still failed, followed by the repair
            graph and the steps below it. ``None`` repeats rounds until no
            step fails or a run budget is reached.
        max_heal_steps: steps allowed in one repair graph. A larger repair is
            rejected, and the steps it would have repaired stay failed.
        max_heal_tokens: input plus output tokens that self-healing may use
            in a run. Checked before each round: when it is reached, no new
            round starts and the run goes on with what it has. The last round
            can go over it by up to one call.
    """

    llm_timeout: float | None = 300.0
    tool_timeout: float | None = 120.0
    max_steps: int | None = 50
    max_concurrency: int | None = 8
    max_llm_calls: int | None = 10
    max_llm_tokens: int | None = None
    max_tool_calls: int | None = 500
    max_heal_rounds: int | None = 1
    max_heal_steps: int | None = None
    max_heal_tokens: int | None = None

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if value is not None and value <= 0:
                raise ValueError(f"Limits.{f.name} must be positive or None, got {value!r}")


class RunBudget:
    """Counters for one run, checked against ``Limits`` and reported as ``Usage``.

    Every tool call of a run goes through ``call_tool``, which also asks
    ``approve`` before a call of a tool marked ``dangerous``.
    """

    def __init__(self, limits: Limits | None = None, approve: Approver | None = None):
        self.limits = limits or Limits()
        self.approve = approve
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.llm_ms = 0.0
        self.tool_calls = 0
        self.tool_ms = 0.0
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

    @property
    def llm_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def usage(self) -> Usage:
        return Usage(
            llm_calls=self.llm_calls, input_tokens=self.input_tokens, output_tokens=self.output_tokens,
            llm_ms=round(self.llm_ms, 3), tool_calls=self.tool_calls, tool_ms=round(self.tool_ms, 3),
        )

    def charge_llm_tokens(self, input_tokens: int, output_tokens: int) -> None:
        """Add the tokens of a finished call."""
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        allowed = self.limits.max_llm_tokens
        if allowed is not None and self.llm_tokens > allowed:
            raise BudgetExceededError("max_llm_tokens", self.llm_tokens, allowed)

    async def call_tool(self, tool_fn: ToolSpec, args: dict[str, Any], step_id: str | None = None) -> Any:
        """Call a tool within the tool-call budget, concurrency limit and timeout.

        A tool marked ``dangerous`` runs only if ``approve`` returns ``True``
        for this call; otherwise ``ToolNotApprovedError`` is raised and the
        call does not count against the budget.
        """
        allowed = self.limits.max_tool_calls
        if allowed is not None and self.tool_calls >= allowed:
            raise BudgetExceededError("max_tool_calls", self.tool_calls + 1, allowed)
        if tool_fn.dangerous:
            await self._require_approval(tool_fn, args, step_id)
        self.tool_calls += 1
        if self._slots is None:
            return await self._traced(tool_fn, args)
        async with self._slots:
            return await self._traced(tool_fn, args)

    async def _require_approval(self, tool_fn: ToolSpec, args: dict[str, Any], step_id: str | None) -> None:
        # Fail closed: only an explicit True from the callback lets the call run
        if self.approve is None:
            event("tool.denied", "Tool %s needs approval and no approve callback is set", tool_fn.name,
                  tool=tool_fn.name, step_id=step_id, reason="no_callback")
            raise ToolNotApprovedError(f"Tool '{tool_fn.name}' is marked dangerous and no approve callback is set")
        try:
            # A copy, so the callback cannot change what runs after approving it
            request = ToolApprovalRequest(tool=tool_fn.name, args=copy.deepcopy(args), step_id=step_id)
            answer = self.approve(request)
            if inspect.isawaitable(answer):
                answer = await answer
        except Exception as exc:
            failure("tool.denied", "Approval callback failed for tool %s", tool_fn.name, error=exc,
                    tool=tool_fn.name, step_id=step_id, reason="callback_error")
            raise ToolNotApprovedError(f"Tool '{tool_fn.name}' was not approved: the approve callback failed") from None
        if answer is not True:
            event("tool.denied", "Tool %s was not approved", tool_fn.name,
                  tool=tool_fn.name, step_id=step_id, reason="denied")
            raise ToolNotApprovedError(f"Tool '{tool_fn.name}' was not approved")
        event("tool.approved", "Tool %s approved", tool_fn.name, tool=tool_fn.name, step_id=step_id)

    async def _traced(self, tool_fn: ToolSpec, args: dict[str, Any]) -> Any:
        with span("sir.tool", **{"sir.tool.name": tool_fn.name}):
            return await self._timed(tool_fn, args)

    async def _timed(self, tool_fn: ToolSpec, args: dict[str, Any]) -> Any:
        timeout = self.limits.tool_timeout
        t0 = time.perf_counter()
        try:
            if timeout is None:
                return await tool_fn(**args)
            return await asyncio.wait_for(tool_fn(**args), timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"Tool '{tool_fn.name}' timed out after {timeout:g} s") from None
        finally:
            self.tool_ms += (time.perf_counter() - t0) * 1000
