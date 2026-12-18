"""Tools from a local MCP server, with an allowlist and approval.

The script starts itself a second time as a small MCP server (``--server``)
that keeps notes in memory and offers three tools: ``search_notes``,
``read_note`` and ``delete_note``. SIR is given only the two it needs.
``search_notes`` is trusted and runs freely; ``delete_note`` is not, so each
call goes to ``approve`` first.

Needs the mcp extra: ``pip install 'sir-agent[mcp]'``. Run it with
``python examples/mcp_notes.py``. No model or network is needed.
"""

from __future__ import annotations

import asyncio
import sys


def serve() -> None:
    from mcp.server.mcpserver import MCPServer

    notes = {"draft-intro": "...", "draft-outline": "...", "minutes-2026-12-01": "...", "plan-q1": "..."}
    server = MCPServer("notes")

    @server.tool()
    def search_notes(query: str) -> list[str]:
        """Names of the notes that contain the query in their name."""
        return sorted(name for name in notes if query in name)

    @server.tool()
    def read_note(name: str) -> str:
        """The text of a note."""
        return notes[name]

    @server.tool()
    def delete_note(name: str) -> str:
        """Delete a note."""
        del notes[name]
        return f"deleted {name}"

    server.run("stdio")


async def main() -> None:
    from scripted import ScriptedProvider

    from sir import SIR, ToolApprovalRequest
    from sir.mcp import mcp_tools

    def approve(request: ToolApprovalRequest) -> bool:
        # The arguments come from the model and from other tools: check them
        print(f"approval asked: {request.tool}({request.args}) for step {request.step_id}")
        name = request.args.get("name")
        return isinstance(name, str) and name.startswith("draft-")

    # The plan deletes the drafts, then one note that is not a draft
    plan = {
        "s": [
            {"id": "s1", "t": "search_notes", "a": {"query": "draft"}},
            {"id": "s2", "t": "delete_note", "a": {"name": "$item"}, "d": ["s1"], "f": "$s1.result"},
            {"id": "s3", "t": "delete_note", "a": {"name": "plan-q1"}},
        ],
        "fs": "s2",
    }

    async with mcp_tools(sys.executable, [__file__, "--server"],
                         allow=["search_notes", "delete_note"], trusted=["search_notes"]) as tools:
        print("tools:", [(t.name, "needs approval" if t.dangerous else "trusted") for t in tools])
        sir = SIR(provider=ScriptedProvider(plan), enable_memory=False, enable_reasoning=False,
                  enable_healing=False, approve=approve, deterministic=True)
        result = await sir.arun("Delete my draft notes and the Q1 plan", tools=tools)
        for step in result.steps:
            print(f"{step.step_id} {step.tool}{step.args} -> {step.status.value}: {step.result or step.error}")

        left = await tools[0](query="")
        print("notes left:", left)
        assert left == ["minutes-2026-12-01", "plan-q1"]


if __name__ == "__main__":
    if sys.argv[1:] == ["--server"]:
        serve()
    else:
        asyncio.run(main())
