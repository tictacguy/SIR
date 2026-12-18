"""Tools from MCP servers, as SIR tools.

Install the extra: ``pip install 'sir-agent[mcp]'``.

Only local servers are supported. SIR starts the server as a child process
from a command you give (no shell) and talks to it over stdin and stdout.
Nothing is exposed until you allow it by name, and every allowed tool is
treated as dangerous, so its calls go to the ``approve`` callback of ``SIR``,
unless you list it in ``trusted``.

```python
from sir import SIR
from sir.mcp import mcp_tools

async with mcp_tools("python", ["my_server.py"], allow=["search_notes", "delete_note"],
                     trusted=["search_notes"]) as tools:
    result = await SIR(provider=provider, approve=approve).arun("...", tools)
```
"""

from __future__ import annotations

import asyncio
import inspect
import json
import keyword
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Mapping, Sequence, TextIO

from sir.errors import MCPToolError
from sir.log import event
from sir.tool import ToolSpec

# JSON Schema types that map to a checked Python type. Anything else,
# including unions and missing types, is passed through unchecked.
_JSON_TYPES: dict[str, type] = {
    "string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict,
}
_MAX_DESCRIPTION = 300


@asynccontextmanager
async def mcp_tools(
    command: str,
    args: Sequence[str] = (),
    *,
    allow: Iterable[str],
    trusted: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    prefix: str = "",
    startup_timeout: float = 30.0,
    max_output_chars: int = 100_000,
    errlog: TextIO | None = None,
) -> AsyncIterator[list[ToolSpec]]:
    """Start a local MCP server and yield its allowed tools as SIR tools.

    The server process runs while the ``async with`` block is open and is
    stopped when it closes; the tools cannot be called after that.

    Args:
        command: executable that starts the server. It is run directly,
            without a shell.
        args: its arguments.
        allow: names of the server's tools to expose. Required: no tool is
            exposed by default. A name the server does not offer raises
            ``ValueError``.
        trusted: allowed tools that run without approval. Every other allowed
            tool is marked ``dangerous``. Hints a server sends about its own
            tools (such as read-only) are not used, because the server is the
            one making the claim.
        env: environment of the server process. By default it gets only a
            few basic variables (``HOME``, ``PATH``, ``USER`` and similar),
            not the environment of your program, so secrets are not passed
            on unless you pass them here.
        cwd: working directory of the server process.
        prefix: added to every tool name, to avoid clashes with other tools.
        startup_timeout: seconds allowed to start the server and list its
            tools, after which ``TimeoutError`` is raised. Calls are limited
            by ``Limits.tool_timeout`` of the run.
        max_output_chars: longer tool results are cut to this length.
        errlog: where the server's stderr goes; the default is ``sys.stderr``.
    """
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("MCP support needs the mcp package: pip install 'sir-agent[mcp]'") from exc

    allowed = list(dict.fromkeys(allow))
    trusted_set = set(trusted)
    if not trusted_set <= set(allowed):
        raise ValueError(f"trusted tools must also be allowed: {', '.join(sorted(trusted_set - set(allowed)))}")

    params = StdioServerParameters(command=command, args=list(args), env=dict(env) if env is not None else None,
                                   cwd=cwd)
    try:
        async with AsyncExitStack() as stack:
            client = stdio_client(params) if errlog is None else stdio_client(params, errlog=errlog)
            read, write = await stack.enter_async_context(client)
            session = await stack.enter_async_context(ClientSession(read, write))
            try:
                listed = await asyncio.wait_for(_initialize_and_list(session), startup_timeout)
            except asyncio.TimeoutError:  # not the builtin TimeoutError before Python 3.11
                raise TimeoutError(f"The MCP server did not start within {startup_timeout} s") from None

            missing = [name for name in allowed if name not in listed]
            if missing:
                raise ValueError(f"The MCP server does not offer: {', '.join(missing)}")

            closed = False
            tools = [
                _wrap(session, listed[name], prefix + name, name in trusted_set, max_output_chars, lambda: closed)
                for name in allowed
            ]
            event("mcp.connected", "MCP server started with %d allowed tools", len(tools),
                  tools=[t.name for t in tools], offered=len(listed))
            try:
                yield tools
            finally:
                closed = True
    except Exception as exc:
        # The MCP client runs in an anyio task group, which wraps any error,
        # ours or the caller's, in an exception group. Raise the error itself.
        inner = exc
        while len(getattr(inner, "exceptions", ())) == 1:
            inner = inner.exceptions[0]  # type: ignore[attr-defined]
        if inner is exc:
            raise
        raise inner from None


async def _initialize_and_list(session: Any) -> dict[str, Any]:
    await session.initialize()
    listed: dict[str, Any] = {}
    cursor = None
    while True:
        page = await (session.list_tools() if cursor is None else _list_page(session, cursor))
        for t in page.tools:
            listed[t.name] = t
        cursor = getattr(page, "next_cursor", None)
        if not cursor:
            return listed


async def _list_page(session: Any, cursor: str) -> Any:
    from mcp.types import PaginatedRequestParams

    return await session.list_tools(params=PaginatedRequestParams(cursor=cursor))


def _wrap(session: Any, spec: Any, local_name: str, trusted: bool, max_output_chars: int,
          is_closed: Any) -> ToolSpec:
    schema = spec.input_schema or {}
    properties: dict[str, Any] = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    bad = [n for n in properties if not n.isidentifier() or keyword.iskeyword(n)]
    if bad:
        raise ValueError(f"MCP tool '{spec.name}' has parameter names SIR cannot use: {', '.join(bad)}")

    parameters = []
    annotations: dict[str, Any] = {}
    for name, prop in properties.items():
        json_type = prop.get("type") if isinstance(prop, dict) else None
        kind = _JSON_TYPES.get(json_type) if isinstance(json_type, str) else None
        annotation = kind if kind is not None else Any
        annotations[name] = annotation
        default = inspect.Parameter.empty if name in required else None
        parameters.append(inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY,
                                            default=default, annotation=annotation))

    remote_name = spec.name

    async def call(**kwargs: Any) -> Any:
        if is_closed():
            raise MCPToolError(f"The MCP session for '{local_name}' is closed")
        result = await session.call_tool(remote_name, kwargs)
        return _result_value(local_name, result, max_output_chars)

    call.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    call.__annotations__ = {**annotations, "return": Any}
    call.__name__ = local_name
    description = " ".join((spec.description or f"MCP tool {remote_name}").split())[:_MAX_DESCRIPTION]
    return ToolSpec(call, name=local_name, description=description, dangerous=not trusted)


def _result_value(name: str, result: Any, max_output_chars: int) -> Any:
    if not hasattr(result, "is_error"):
        raise MCPToolError(f"MCP tool '{name}' asked for input, which SIR does not support")
    texts = [getattr(c, "text", None) or f"[{getattr(c, 'type', 'unknown')} content omitted]"
             for c in result.content or []]
    if result.is_error:
        raise MCPToolError(f"MCP tool '{name}' failed: {' '.join(texts)[:500]}")
    value: Any
    structured = result.structured_content
    if isinstance(structured, dict) and set(structured) == {"result"}:
        value = structured["result"]  # how the SDK wraps a plain return value
    elif structured is not None:
        value = structured
    else:
        value = "\n".join(texts)
    # Structured results are capped by their JSON size, and come back as cut JSON text.
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) > max_output_chars:
        return text[:max_output_chars] + f"\n[cut at {max_output_chars} characters]"
    return value
