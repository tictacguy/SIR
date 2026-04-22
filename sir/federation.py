"""Cross-Agent DAG Federation — multi-agent orchestration in a single planning cycle.

Multiple SIR instances collaborate on a single distributed DAG. The parent
agent sees child agents as regular tools (``delegate_<name>``). During
planning, the LLM can delegate sub-tasks to specialised agents whose results
flow back into the parent graph via normal ``$sN.result`` references.

Usage::

    from sir import SIR, tool
    from sir.federation import Federation

    # Child agents with specialised tools
    researcher = SIR(model="gpt-4o")
    writer     = SIR(model="claude-sonnet-4-20250514")

    @tool
    def search(query: str) -> str: ...

    @tool
    def write_article(topic: str, sources: str) -> str: ...

    fed = Federation(
        parent=SIR(model="gpt-4o"),
        agents={
            "researcher": (researcher, [search]),
            "writer":     (writer,     [write_article]),
        },
    )
    result = fed.run(
        "Research quantum computing breakthroughs and write a blog post",
        tools=[],  # parent-level tools (optional)
    )
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from sir.models import GraphResult
from sir.tool import ToolSpec

logger = logging.getLogger("sir")


class _AgentEntry:
    __slots__ = ("agent", "tools", "delegate_tool")

    def __init__(self, agent: Any, tools: list[ToolSpec]):
        self.agent = agent
        self.tools = tools
        self.delegate_tool: ToolSpec | None = None


def _make_delegate_tool(name: str, entry: _AgentEntry) -> ToolSpec:
    """Create a ToolSpec that delegates a sub-task to a child SIR agent."""

    async def _delegate(task: str) -> str:
        """Delegate a sub-task to a specialised agent and return its result."""
        result: GraphResult = await entry.agent.arun(task, entry.tools)
        return str(result.final_result) if result.final_result is not None else ""

    _delegate.__name__ = f"delegate_{name}"
    _delegate.__doc__ = (
        f"Delegate a sub-task to the '{name}' agent. "
        f"Available tools: {', '.join(t.name for t in entry.tools)}. "
        f"Pass a clear natural-language task description."
    )

    return ToolSpec(_delegate, name=f"delegate_{name}", description=_delegate.__doc__)


class Federation:
    """Orchestrates multiple SIR agents under a single parent DAG.

    The parent LLM plans the entire workflow in one shot, using
    ``delegate_<name>(task=...)`` to route sub-tasks to child agents.
    Each child agent independently plans and executes its own sub-DAG.
    """

    def __init__(
        self,
        parent: Any,  # SIR instance
        agents: dict[str, tuple[Any, list[ToolSpec]]],
    ):
        self.parent = parent
        self._agents: dict[str, _AgentEntry] = {}

        for name, (agent, tools) in agents.items():
            entry = _AgentEntry(agent, tools)
            entry.delegate_tool = _make_delegate_tool(name, entry)
            self._agents[name] = entry

    @property
    def delegate_tools(self) -> list[ToolSpec]:
        """All delegate_* tools for injection into the parent's tool list."""
        return [e.delegate_tool for e in self._agents.values() if e.delegate_tool]

    def run(
        self,
        prompt: str,
        tools: list[ToolSpec] | None = None,
        **kwargs: Any,
    ) -> GraphResult:
        return asyncio.run(self.arun(prompt, tools, **kwargs))

    async def arun(
        self,
        prompt: str,
        tools: list[ToolSpec] | None = None,
        **kwargs: Any,
    ) -> GraphResult:
        """Plan and execute a federated DAG.

        The parent sees both its own ``tools`` and the auto-generated
        ``delegate_<name>`` tools.  The LLM decides which agents to
        invoke and how to wire their outputs together.
        """
        all_tools = list(tools or []) + self.delegate_tools
        result = await self.parent.arun(prompt, all_tools, **kwargs)
        result.federated = True
        return result

    def add_agent(self, name: str, agent: Any, tools: list[ToolSpec]) -> None:
        """Register a new child agent at runtime."""
        entry = _AgentEntry(agent, tools)
        entry.delegate_tool = _make_delegate_tool(name, entry)
        self._agents[name] = entry

    def remove_agent(self, name: str) -> None:
        """Unregister a child agent."""
        self._agents.pop(name, None)
