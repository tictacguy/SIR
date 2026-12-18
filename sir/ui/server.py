"""SIR UI: FastAPI backend with WebSocket for real-time DAG execution.

The dashboard is meant for the person who started it, on the same machine.
Because a browser lets any web page open connections to ``localhost``, the
server does not trust a request just because it arrives on the loopback
interface:

* the tools module is chosen once, on the command line, never by the client;
* every API call and WebSocket session must present a random token that is
  generated at start-up and shown only in the URL printed to the terminal;
* WebSocket connections from other web origins are refused, and requests whose
  ``Host`` header is not the dashboard's own are rejected (DNS rebinding);
* static files are served from one fixed directory, never outside it;
* nothing is read from ``.env`` files on behalf of a client.
"""

from __future__ import annotations

import asyncio
import ipaddress
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from sir.memory.store import Memory
from sir.models import GraphResult, StepResult
from sir.tool import ToolSpec

app = FastAPI(title="SIR UI")

# Static assets (logo, icons). Requests can never leave this directory.
STATIC_DIR = (Path(__file__).resolve().parent.parent.parent / "docs" / "static").resolve()
TOKEN_HEADER = "x-sir-token"
WS_POLICY_VIOLATION = 1008


@dataclass
class _Settings:
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    memory_path: str = "dags.bin"
    tools: list[ToolSpec] = field(default_factory=list)
    tools_source: str | None = None
    allowed_hosts: set[str] = field(default_factory=set)
    allowed_origins: set[str] = field(default_factory=set)


_settings = _Settings()


def load_tools(path: str | Path) -> list[ToolSpec]:
    """Import a Python file chosen by the operator and return its @tool functions."""
    import importlib.util

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Tools file not found: {path}")
    spec = importlib.util.spec_from_file_location("_sir_ui_tools", resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import tools from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tools = [v for v in vars(mod).values() if isinstance(v, ToolSpec)]
    if not tools:
        raise ValueError(f"No @tool functions found in {path}")
    return tools


def configure(
    *,
    host: str = "127.0.0.1",
    port: int = 7437,
    memory: str = "dags.bin",
    tools: list[ToolSpec] | None = None,
    tools_source: str | None = None,
    token: str | None = None,
) -> str:
    """Set up the dashboard for one server process and return its access token."""
    global _settings
    names = {"127.0.0.1", "localhost", "[::1]", host}
    _settings = _Settings(
        memory_path=memory,
        tools=list(tools or []),
        tools_source=tools_source,
        allowed_hosts={f"{n}:{port}" for n in names} | (names if port == 80 else set()),
        allowed_origins={f"http://{n}:{port}" for n in names} | ({f"http://{n}" for n in names} if port == 80 else set()),
    )
    if token:
        _settings.token = token
    return _settings.token


def _host_allowed(host_header: str | None) -> bool:
    return bool(host_header) and host_header.lower() in _settings.allowed_hosts


def _token_ok(candidate: str | None) -> bool:
    return bool(candidate) and secrets.compare_digest(candidate, _settings.token)


@app.middleware("http")
async def _check_host(request: Request, call_next):
    if not _host_allowed(request.headers.get("host")):
        return JSONResponse({"error": "invalid host"}, status_code=400)
    return await call_next(request)


def _require_token(request: Request) -> None:
    if not _token_ok(request.headers.get(TOKEN_HEADER)):
        raise HTTPException(status_code=401, detail="missing or invalid token")


def _get_frontend() -> str:
    frontend_path = Path(__file__).parent / "frontend.html"
    return frontend_path.read_text()


@app.get("/static/{filepath:path}")
async def serve_static(filepath: str):
    """Serve static files (logo, icons) from STATIC_DIR only."""
    target = (STATIC_DIR / filepath).resolve()
    if not target.is_relative_to(STATIC_DIR) or not target.is_file():
        return HTMLResponse(status_code=404, content="Not found")
    return FileResponse(target)


@app.get("/", response_class=HTMLResponse)
async def index():
    return _get_frontend()


@app.get("/api/tools")
async def get_tools(request: Request):
    _require_token(request)
    return {
        "source": _settings.tools_source,
        "tools": [{"name": t.name, "description": t.description} for t in _settings.tools],
    }


@app.get("/api/memory")
async def get_memory(request: Request):
    _require_token(request)
    mem = Memory(path=_settings.memory_path)
    records = []
    for rec in mem.records:
        steps = []
        for sr in rec.steps:
            steps.append({
                "id": sr.step.id,
                "tool": sr.step.tool,
                "args": sr.step.args,
                "depends_on": sr.step.depends_on,
                "score": round(sr.score, 1),
                "executions": sr.executions,
                "deprecated": sr.deprecated,
                "notes": sr.notes[-3:] if sr.notes else [],
            })
        records.append({
            "logic_id": rec.logic_id,
            "prompt": rec.prompt_text,
            "times_used": rec.times_used,
            "avg_score": round(rec.avg_score, 1),
            "created_at": rec.created_at,
            "last_used_at": rec.last_used_at,
            "steps": steps,
        })
    return {"records": records}


@app.get("/api/memory/{logic_id}")
async def get_memory_detail(logic_id: str, request: Request):
    _require_token(request)
    mem = Memory(path=_settings.memory_path)
    rec = next((r for r in mem.records if r.logic_id == logic_id), None)
    if not rec:
        return {"error": "not found"}
    steps = []
    for sr in rec.steps:
        steps.append({
            "id": sr.step.id,
            "tool": sr.step.tool,
            "args": sr.step.args,
            "depends_on": sr.step.depends_on,
            "condition": sr.step.condition.model_dump() if sr.step.condition else None,
            "foreach": sr.step.foreach,
            "score": round(sr.score, 1),
            "executions": sr.executions,
            "deprecated": sr.deprecated,
            "notes": sr.notes,
        })
    return {
        "logic_id": rec.logic_id,
        "prompt": rec.prompt_text,
        "times_used": rec.times_used,
        "avg_score": round(rec.avg_score, 1),
        "created_at": rec.created_at,
        "last_used_at": rec.last_used_at,
        "steps": steps,
    }


@app.get("/api/memory/timeline/{logic_id}")
async def get_memory_timeline(logic_id: str, request: Request):
    """Return score evolution data for a logic record."""
    _require_token(request)
    mem = Memory(path=_settings.memory_path)
    rec = next((r for r in mem.records if r.logic_id == logic_id), None)
    if not rec:
        return {"error": "not found"}
    timeline = []
    for sr in rec.steps:
        timeline.append({
            "id": sr.step.id,
            "tool": sr.step.tool,
            "score": round(sr.score, 1),
            "executions": sr.executions,
            "deprecated": sr.deprecated,
            "notes": sr.notes,
        })
    return {
        "logic_id": rec.logic_id,
        "prompt": rec.prompt_text,
        "times_used": rec.times_used,
        "avg_score": round(rec.avg_score, 1),
        "steps": timeline,
    }


@app.websocket("/ws/run")
async def ws_run(ws: WebSocket):
    """WebSocket endpoint for real-time DAG execution.

    Client sends: {"token": "...", "prompt": "...", "model": "...", "provider": "ollama"}
    Server streams: {"type": "planning"}, {"type": "step", ...}, {"type": "result", ...}, {"type": "error", ...}

    The tools come from the module given on the command line. A ``tools_module``
    field sent by the client is ignored.
    """
    origin = ws.headers.get("origin")
    if not _host_allowed(ws.headers.get("host")) or (origin is not None and origin not in _settings.allowed_origins):
        await ws.close(code=WS_POLICY_VIOLATION)
        return
    await ws.accept()
    try:
        data = await ws.receive_json()
        if not isinstance(data, dict) or not _token_ok(data.get("token")):
            await ws.send_json({"type": "error", "message": "missing or invalid token"})
            await ws.close(code=WS_POLICY_VIOLATION)
            return
        prompt = data.get("prompt", "")
        model = data.get("model", "qwen2.5:14b")
        provider_name = data.get("provider", "ollama")
        api_key = data.get("api_key", "") or None
        embed_provider_name = data.get("embed_provider", "same")
        embed_model = data.get("embed_model", "") or None
        embed_api_key = data.get("embed_api_key", "") or None
        embed_host = data.get("embed_host", "") or None
        host = data.get("host", "") or None

        if not prompt:
            await ws.send_json({"type": "error", "message": "prompt required"})
            return
        tool_list = _settings.tools
        if not tool_list:
            await ws.send_json({"type": "error",
                                "message": "No tools loaded. Restart the dashboard with: sir ui --tools path/to/tools.py"})
            return

        # Send tool info
        await ws.send_json({
            "type": "tools",
            "tools": [{"name": t.name, "description": t.description} for t in tool_list],
        })

        # Build provider
        provider = _make_provider(provider_name, model, api_key=api_key, host=host)

        # Build embed provider
        embed_prov = _make_embed_provider(
            embed_provider_name or "ollama",
            embed_model or "nomic-embed-text",
            embed_api_key,
            embed_host,
        )

        from sir.core import SIR
        sir = SIR(provider=provider, embed_provider=embed_prov,
                  memory_path=_settings.memory_path, enable_memory=True)

        import logging
        logger = logging.getLogger("sir")
        logger.setLevel(logging.INFO)
        logging.basicConfig(level=logging.INFO, force=True)

        # Planning phase
        await ws.send_json({"type": "planning"})

        t0 = time.perf_counter()
        all_steps: list[dict] = []

        # Execute planning phase first to get the graph
        # We need to start the stream to trigger planning
        stream = sir.arun_stream(prompt, tool_list)
        first_item = None
        async for item in stream:
            if isinstance(item, StepResult):
                # Planning is done, graph is available
                if sir._last_graph:
                    g = sir._last_graph
                    await ws.send_json({
                        "type": "graph",
                        "steps": [
                            {"id": s.id, "tool": s.tool, "depends_on": s.depends_on}
                            for s in g.steps
                        ],
                        "final_step": g.final_step,
                    })
                    # Small delay to let frontend render the graph
                    await asyncio.sleep(0.05)
                first_item = item
                break
            elif isinstance(item, GraphResult):
                first_item = item
                break

        # Process first item
        if isinstance(first_item, StepResult):
            step_data = {
                "type": "step",
                "step_id": first_item.step_id,
                "tool": first_item.tool,
                "args": first_item.args,
                "status": first_item.status.value,
                "result": str(first_item.result)[:500] if first_item.result else None,
                "error": first_item.error,
                "duration_ms": round(first_item.duration_ms, 1),
                "speculative": first_item.speculative,
                "healed": first_item.healed,
            }
            all_steps.append(step_data)
            await ws.send_json(step_data)

        # Continue with remaining items
        if not isinstance(first_item, GraphResult):
            async for item in stream:
                if isinstance(item, StepResult):
                    step_data = {
                        "type": "step",
                        "step_id": item.step_id,
                        "tool": item.tool,
                        "args": item.args,
                        "status": item.status.value,
                        "result": str(item.result)[:500] if item.result else None,
                        "error": item.error,
                        "duration_ms": round(item.duration_ms, 1),
                        "speculative": item.speculative,
                        "healed": item.healed,
                    }
                    all_steps.append(step_data)
                    await ws.send_json(step_data)
                elif isinstance(item, GraphResult):
                    if item.reasoning:
                        await ws.send_json({"type": "reasoning", "text": item.reasoning})
                    n_steps = len(item.steps)
                    healed_ids = [sr.step_id for sr in item.steps if sr.healed]
                    await ws.send_json({
                        "type": "result",
                        "final_result": str(item.final_result) if item.final_result else None,
                        "reasoning": item.reasoning,
                        "raw_llm_output": sir._last_raw_output,
                        "total_duration_ms": round(item.total_duration_ms, 1),
                        "from_memory": item.from_memory,
                        "optimizations": item.optimizations_applied,
                        "steps_count": n_steps,
                        "total_input_tokens": provider.total_input_tokens,
                        "total_output_tokens": provider.total_output_tokens,
                        "healed": item.healed,
                        "healed_steps": healed_ids,
                    })
                    await ws.close(1000)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


def _make_provider(name: str, model: str, api_key: str | None = None,
                   host: str | None = None):
    if name == "openai":
        from sir.providers import OpenAIProvider
        return OpenAIProvider(model=model, api_key=api_key)
    if name == "claude":
        from sir.providers import ClaudeProvider
        return ClaudeProvider(model=model, api_key=api_key)
    if name == "bedrock":
        from sir.providers import BedrockProvider
        return BedrockProvider(model=model)
    if name == "gemini":
        from sir.providers import GeminiProvider
        return GeminiProvider(model=model, api_key=api_key)
    if name == "openrouter":
        from sir.providers import OpenRouterProvider
        return OpenRouterProvider(model=model, api_key=api_key)
    if name == "perplexity":
        from sir.providers import PerplexityProvider
        return PerplexityProvider(model=model, api_key=api_key)
    if name == "mistral":
        from sir.providers import MistralProvider
        return MistralProvider(model=model, api_key=api_key)
    from sir.providers import OllamaProvider
    return OllamaProvider(model=model, host=host)


def _make_embed_provider(name: str, embed_model: str | None,
                         api_key: str | None = None, host: str | None = None):
    """Build a provider specifically for embeddings."""
    if name == "openai":
        from sir.providers import OpenAIProvider
        return OpenAIProvider(model="unused", api_key=api_key,
                              embed_model=embed_model or "text-embedding-3-small")
    if name == "ollama":
        from sir.providers import OllamaProvider
        return OllamaProvider(model="unused", host=host,
                              embed_model=embed_model or "nomic-embed-text")
    return None


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def start(host: str = "127.0.0.1", port: int = 7437, memory: str = "dags.bin",
          tools: str | None = None) -> None:
    """Run the dashboard. ``tools`` is the path of the Python file with the @tool functions."""
    import uvicorn

    tool_list = load_tools(tools) if tools else []
    token = configure(host=host, port=port, memory=memory, tools=tool_list, tools_source=tools)
    if not _is_loopback(host):
        print(f"Warning: the dashboard is listening on {host}, not only on this machine. "
              "Anyone who can reach it and knows the token can run your tools.", flush=True)
    print(f"Open http://{host}:{port}/#token={token}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
