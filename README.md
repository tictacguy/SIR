<p align="center">
  <img src="https://raw.githubusercontent.com/tictacguy/SIRAgent/main/docs/static/logo.png" alt="SIR Logo" width="200">
</p>

<h1 align="center">SIR: Single-Input-Reasoning</h1>

<p align="center">
  <strong>One LLM call. Full action graph. Evolutionary memory.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/sir-agent/"><img src="https://img.shields.io/pypi/v/sir-agent" alt="PyPI"></a>
  <a href="https://pypi.org/project/sir-agent/"><img src="https://img.shields.io/pypi/pyversions/sir-agent" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue.svg" alt="License"></a>
  <a href="https://tictacguy.github.io/SIRAgent/"><img src="https://img.shields.io/badge/website-tictacguy.github.io%2FSIRAgent-informational" alt="Website"></a>
</p>

---

SIR is a Python SDK that delegates complex multi-step tasks to an LLM with a **single inference call**. The LLM produces an entire **Directed Acyclic Graph (DAG)** of actions in one shot. SIR then executes it locally with parallelism, fan-out, retry, conditional branching and DAG branching. Each step starts as soon as the steps it depends on have finished.

🌐 Visit the [SIR website](https://tictacguy.github.io/SIRAgent/) for a clear and easy introduction.

## Table of Contents

- [What Makes SIR Different](#what-makes-sir-different)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [Benchmarks](#benchmarks)
- [Architecture](#architecture)
- [Tool Modes](#tool-modes)
- [Evolutionary Memory](#evolutionary-memory)
- [Advanced Features](#advanced-features)
- [Cross-Agent DAG Federation](#cross-agent-dag-federation)
- [Providers](#providers)
- [Configuration](#configuration)
- [Limits and Budgets](#limits-and-budgets)
- [Usage and Logging](#usage-and-logging)
- [Tracing and Replay](#tracing-and-replay)
- [Errors](#errors)
- [CLI](#cli)
- [Web Dashboard](#web-dashboard)
- [DAG Visualization](#dag-visualization)
- [Roadmap](#roadmap)
- [Versioning](#versioning)
- [License](#license)

## What Makes SIR Different

<table width="100%">
<thead>
<tr>
<th align="left" width="25%">Feature</th>
<th align="center" width="15%">ReAct</th>
<th align="center" width="15%">Plan & Execute</th>
<th align="center" width="15%">Chain-of-Tools</th>
<th align="center" width="15%"><strong>SIR</strong></th>
</tr>
</thead>
<tbody>
<tr><td>LLM calls per task</td><td align="center">N (one per step)</td><td align="center">1 + N</td><td align="center">1</td><td align="center"><strong>1 or 1+1</strong></td></tr>
<tr><td>Parallel execution</td><td align="center">No</td><td align="center">No</td><td align="center">No</td><td align="center"><strong>Full DAG</strong></td></tr>
<tr><td>Adaptive tool selection</td><td align="center">Yes (slow)</td><td align="center">Yes (slow)</td><td align="center">No, hardcoded</td><td align="center"><strong>Yes (1 call)</strong></td></tr>
<tr><td>Conditional branching</td><td align="center">Via LLM re-call</td><td align="center">Via LLM re-call</td><td align="center">No</td><td align="center"><strong>Local eval</strong></td></tr>
<tr><td>Fan-out (map-reduce)</td><td align="center">Manual</td><td align="center">Manual</td><td align="center">No</td><td align="center"><strong>Built-in</strong></td></tr>
<tr><td>DAG branching (multi-path)</td><td align="center">No</td><td align="center">No</td><td align="center">No</td><td align="center"><strong>Yes</strong></td></tr>
<tr><td>Post-execution reasoning</td><td align="center">No</td><td align="center">No</td><td align="center">No</td><td align="center"><strong>Yes (same session)</strong></td></tr>
<tr><td>Post-LLM graph optimization</td><td align="center">No</td><td align="center">No</td><td align="center">No</td><td align="center"><strong>Yes</strong></td></tr>
<tr><td>Evolutionary memory</td><td align="center">No</td><td align="center">No</td><td align="center">No</td><td align="center"><strong>dags.bin</strong></td></tr>
<tr><td>Token efficiency</td><td align="center">Low</td><td align="center">Low</td><td align="center">Medium</td><td align="center"><strong>Compressed</strong></td></tr>
<tr><td>Cost</td><td align="center">High (N calls)</td><td align="center">High (1+N)</td><td align="center">Medium (1)</td><td align="center"><strong>Minimal (1)</strong></td></tr>
</tbody>
</table>

## Installation

```bash
pip install sir-agent                # core only
pip install 'sir-agent[ollama]'      # + Ollama support
pip install 'sir-agent[openai]'      # + OpenAI support
pip install 'sir-agent[claude]'      # + Anthropic Claude support
pip install 'sir-agent[gemini]'      # + Google Gemini support
pip install 'sir-agent[bedrock]'     # + AWS Bedrock support
pip install 'sir-agent[openrouter]'  # + OpenRouter support
pip install 'sir-agent[perplexity]'  # + Perplexity support
pip install 'sir-agent[mistral]'     # + Mistral support
pip install 'sir-agent[mcp]'         # + tools from MCP servers
pip install 'sir-agent[all]'         # everything
```

Requires Python 3.10+. Quote the extras as shown, otherwise shells like zsh treat the brackets as a glob pattern.

To try changes on `main` that are not on PyPI yet, install straight from the repository:

```bash
pip install 'sir-agent @ git+https://github.com/tictacguy/SIRAgent'
```

## Quick Start

```python
from sir import SIR, tool

@tool
def search_web(query: str) -> str:
    """Search the web."""
    return requests.get(f"https://api.search.com?q={query}").text

@tool
def summarize(text: str) -> str:
    """Summarize text."""
    return text[:200] + "..."

@tool
def translate(text: str, lang: str) -> str:
    """Translate text."""
    return translated_text

sir = SIR(model="qwen2.5:14b")
result = sir.run(
    "Search latest AI news, summarize, and translate to Italian",
    tools=[search_web, summarize, translate],
)
print(result.final_result)
```

One LLM call. Full DAG. Parallel execution. Result.

The [examples/](https://github.com/tictacguy/SIRAgent/tree/main/examples) folder has small scripts that run offline, with a provider that replays a fixed plan: [basic.py](https://github.com/tictacguy/SIRAgent/blob/main/examples/basic.py) (parallel steps and a join), [memory.py](https://github.com/tictacguy/SIRAgent/blob/main/examples/memory.py) (evolutionary memory), [federation.py](https://github.com/tictacguy/SIRAgent/blob/main/examples/federation.py) (delegating to other agents), [compiled.py](https://github.com/tictacguy/SIRAgent/blob/main/examples/compiled.py) (compile once, run without LLM calls), [approval.py](https://github.com/tictacguy/SIRAgent/blob/main/examples/approval.py) (tools that need approval before they run) and [mcp_notes.py](https://github.com/tictacguy/SIRAgent/blob/main/examples/mcp_notes.py) (tools from a local MCP server, needs the `mcp` extra). Run one with `python examples/basic.py`. CI runs all of them.

The [API reference](https://tictacguy.github.io/SIRAgent/reference/sir/) and a [production checklist](https://tictacguy.github.io/SIRAgent/production/) (limits, logging, tool design, secrets, memory) are on the documentation site.

## How It Works

```
sir.run(prompt, tools)
        |
        v
+----------------------------------+
| 1. Memory Lookup                 |  Semantic vector search in dags.bin
| 2. Prompt Compilation            |  Compressed tool schemas + memory
| 3. Single LLM Call               |  One inference -> full action graph
| 4. Graph Optimization            |  Dead-step elimination, dedup, dep inference
| 5. Parallel Graph Execution      |  Each step starts when its deps finish
| 6. Reasoning Pass (if needed)    |  LLM reasons on real tool results
| 7. Evolutionary Scoring          |  Score steps, deprecate bad ones
| 8. Memory Persistence            |  Save to dags.bin
+----------------------------------+
```

## Benchmarks

These are early, small measurements. Each approach ran once on each of 5 tasks, with simulated tools that return fixed outputs and the same LLM for every approach. They show how many LLM calls, tokens and seconds each approach spent. They do not show whether the answers were correct: task accuracy was not measured, so these numbers say nothing about which approach solves tasks better. A larger evaluation that checks answers is in progress.

### Overview: LLM calls, tokens and time

<p align="center">
  <img src="https://raw.githubusercontent.com/tictacguy/SIRAgent/main/docs/static/plots/benchmark_overview.png" alt="Benchmark Overview" width="100%">
</p>

### SIR vs Chain-of-Tools

Chain-of-Tools follows a fixed pipeline that the LLM is told to run. SIR plans the graph itself, so it can leave out tools the task does not need.

<p align="center">
  <img src="https://raw.githubusercontent.com/tictacguy/SIRAgent/main/docs/static/plots/sir_vs_chain.png" alt="SIR vs Chain-of-Tools" width="100%">
</p>

Totals over the same 5 tasks (L1: 2 tools, L5: 11 parallel steps), one run each:

<table width="100%">
<thead>
<tr>
<th align="left" width="40%">Metric</th>
<th align="center" width="30%"><strong>SIR</strong></th>
<th align="center" width="30%">Chain-of-Tools</th>
</tr>
</thead>
<tbody>
<tr><td>Total tokens</td><td align="center"><strong>5,693</strong></td><td align="center">6,769</td></tr>
<tr><td>Total wall time</td><td align="center"><strong>17s</strong></td><td align="center">28s</td></tr>
</tbody>
</table>

## Architecture

### Graph Optimization (post-LLM)

After the LLM generates the DAG, SIR runs three compiler passes before execution:

- **Dependency inference** -- adds missing dependencies by analyzing `$sN` references in step arguments
- **Dead-step elimination** -- removes steps whose output is never referenced
- **Duplicate merge** -- merges steps calling the same tool with identical args

### Dependency-Driven Scheduling

Each step starts as soon as all the steps it depends on (`d`) have finished, without waiting for unrelated steps that are still running. A step never starts before its dependencies, and it runs once (retries aside). The `enable_speculation` setting (default `True`) controls this; the name is kept for compatibility. With `enable_speculation=False`, steps run in layers, and a layer starts only when the whole previous layer has finished.

### Deterministic Runs

`SIR(deterministic=True)`, `run_compiled(..., deterministic=True)` and `execute_graph(..., deterministic=True)` run one tool call at a time, in a fixed order: the first step in plan order whose dependencies have finished, then `foreach` items in list order, then the primary tool of a step before its alternatives. With `select="fastest"` the first alternative that succeeds wins, instead of the first to finish. If your tools return the same output for the same input, a plan gives the same tool calls, results and callbacks, in the same order, on every run. This is meant for tests and debugging; runs take longer because nothing runs in parallel.

The mode covers execution only. The plan itself comes from the model: for repeatable plans in tests, use a scripted provider or run a compiled `.sirx` file.

### Reasoning Pass

When a task requires understanding, analysis, or synthesis of tool results, SIR automatically activates a reasoning pass. After all tools execute, their results are injected back into the same conversation and the LLM produces a final reasoned answer. The LLM decides during planning whether reasoning is needed (via the `nr` flag in the DAG). For pure data pipelines (fetch, transform, translate), no reasoning pass is triggered and SIR stays at 1 LLM call.

As a fallback, SIR includes a lightweight heuristic that detects reasoning intent in the prompt. This is critical for smaller local models (7B-14B parameters) that may not reliably set the `nr` flag. The heuristic ensures that prompts like "explain", "summarize in your own words", or "what is the sentiment" always trigger the reasoning pass, regardless of model capability. The goal is for the reasoning pass to behave the same way with small local models and with large hosted ones.

### DAG Branching (Multi-Path)

Steps can define `alternatives` -- multiple tool strategies that race in parallel:

```json
{
  "id": "s1",
  "tool": "search",
  "args": {"query": "AI news"},
  "alternatives": [{"tool": "fetch_details", "args": {"entity": "AI"}}],
  "select": "fastest"
}
```

Strategies: `fastest` (first to succeed wins), `shortest`, `longest`.

### Token Compression

SIR uses compressed JSON aliases to minimize token usage:

<table width="100%">
<thead>
<tr>
<th align="left" width="40%">Full key</th>
<th align="center" width="30%">Alias</th>
<th align="center" width="30%">Savings</th>
</tr>
</thead>
<tbody>
<tr><td><code>tool</code></td><td align="center"><code>t</code></td><td align="center">3 tokens</td></tr>
<tr><td><code>args</code></td><td align="center"><code>a</code></td><td align="center">3 tokens</td></tr>
<tr><td><code>depends_on</code></td><td align="center"><code>d</code></td><td align="center">9 tokens</td></tr>
<tr><td><code>condition</code></td><td align="center"><code>c</code></td><td align="center">8 tokens</td></tr>
<tr><td><code>foreach</code></td><td align="center"><code>f</code></td><td align="center">6 tokens</td></tr>
<tr><td><code>final_step</code></td><td align="center"><code>fs</code></td><td align="center">9 tokens</td></tr>
</tbody>
</table>

The parser auto-expands aliases and is fully backward-compatible with full key names.

## Tool Modes

SIR gives developers control over how much autonomy the LLM has in selecting tools:

<table width="100%">
<thead>
<tr>
<th align="left" width="20%">Mode</th>
<th align="left" width="45%">Behavior</th>
<th align="left" width="35%">Use case</th>
</tr>
</thead>
<tbody>
<tr><td><code>adaptive</code> (default)</td><td>LLM picks the minimum tools needed</td><td>Generic prompts, many tools available</td></tr>
<tr><td><code>strict</code></td><td>ALL tools passed must be used; LLM decides order and parallelism only</td><td>Predictable pipelines</td></tr>
<tr><td><code>required</code></td><td>Tools marked <code>required=True</code> are mandatory, others optional</td><td>Mix of fixed and flexible</td></tr>
</tbody>
</table>

```python
# Adaptive -- LLM chooses
sir = SIR(tool_mode="adaptive")

# Strict -- all tools must be used
sir = SIR(tool_mode="strict")

# Required -- mark optional tools
@tool(required=False)
def cache(key: str, value: str) -> str: ...

sir = SIR(tool_mode="required")
```

## Evolutionary Memory

SIR persists every executed action graph in a binary file (`dags.bin`) using msgpack with vector embeddings for semantic retrieval.

```
Run 1: LLM generates plan -> execute -> score -> store in dags.bin
Run 2: Load prior plan -> LLM sees scores/notes -> improves plan -> update
Run 3: Step X scored 2.1 -> DEPRECATED -> LLM replaces with better alternative
Run N: Converges to optimal action graph for this task
```

Each step stores:
- **score** (0-10) -- exponential moving average
- **notes** -- LLM annotations from previous runs
- **executions** -- how many times it ran
- **deprecated** -- true if score falls below threshold after 3 or more runs

## Advanced Features

### Conditional Branching
```json
{"id":"s3","t":"notify","a":{"msg":"$s2.result"},"d":["s2"],
 "c":{"ref":"$s2.result","op":"contains","val":"error"}}
```

### Fan-out (Map-Reduce)
```json
{"id":"s2","t":"process","a":{"item":"$item"},"d":["s1"],"f":"$s1.result"}
```

Supports both `$sN.result` references and inline arrays:
```json
{"id":"s1","t":"search","a":{"query":"$item"},"f":["topic A","topic B"]}
```

`$item` can also appear inside a longer string, for example `{"url":"https://example.com/$item"}`. When it is the whole value, the tool receives the item with its type (a number stays a number); inside a string, it receives the item as text. `$sN.result` references work the same way. The substitution is plain text: SIR does not evaluate expressions or format strings, and does not look for references inside the text it inserts.

Substituted values come from other tools and from the model, so treat them as untrusted input. Tools must validate their arguments before using them in a shell command, a database query, a file path or a URL.

### Retry Policy
```json
{"id":"s1","t":"unreliable_api","a":{"url":"..."},"r":3}
```

### Self-Healing
When steps fail after their retries, SIR asks the model for a small repair graph in one more LLM call. The model sees the failed steps with their arguments and errors, and the results of the steps that succeeded, all marked as untrusted data. A repair can only replace failed steps or add new ones: steps that succeeded keep their results and are not called again. The repair runs on top of those results, and the steps below the repaired ones, which were skipped, then run as planned.

By default there is one repair round. `Limits` sets more, and bounds what they cost:

```python
sir = SIR(limits=Limits(
    max_heal_rounds=3,      # repair rounds per run; None repeats until nothing fails or a budget is reached
    max_heal_steps=5,       # steps in one repair graph (default: max_steps)
    max_heal_tokens=4000,   # tokens self-healing may use per run
))
```

Each round repairs the steps that are still failed, including repair steps of earlier rounds, and the model sees the errors of the previous attempt. A repair larger than `max_heal_steps` is discarded. When `max_heal_tokens` is used up, no new round starts and the run returns what it has. Every round is also an LLM call within `max_llm_calls`. Turn self-healing off with `SIR(enable_healing=False)`.

### Tool Arguments and Allowed Tools
Before a tool runs, SIR checks the arguments against the function signature: required parameters must be present, unknown parameters are rejected unless the function takes `**kwargs`, and parameters annotated as `str`, `int`, `float`, `bool`, `list` or `dict` must have a value of that type. An `int` passed to a `float` parameter becomes a float, and a number passed to a `str` parameter becomes its string form. Parameters with other annotations (`Any`, `Optional[...]`, unions, custom classes) or none are not checked.

A failed check marks the step as failed with a `ToolArgumentError` message, without calling the tool and without retries, so self-healing can repair it. You can run the same check yourself with `my_tool.validate_args({...})`.

Only the tools passed to `run` can be called, by the plan, by alternatives and by self-healing. A `.sirx` file records the tools its graph uses, and `run_compiled` refuses a file whose graph calls any other tool.

### Dangerous Tools and Approval
Mark a tool that changes things outside the program, such as deleting files, sending messages or spending money, with `dangerous=True`. Before each call of such a tool, SIR passes a `ToolApprovalRequest` (tool name, arguments, step id) to the `approve` callback, and the call runs only if the callback returns `True`. Any other answer, an exception in the callback, or no callback at all denies the call: the step fails with `ToolNotApprovedError`, without retries.

```python
from sir import SIR, ToolApprovalRequest, tool

@tool(dangerous=True)
def delete_file(path: str) -> str:
    """Delete a file."""
    ...

def approve(request: ToolApprovalRequest) -> bool:
    answer = input(f"Run {request.tool} with {request.args}? [y/N] ")
    return answer.strip().lower() == "y"

sir = SIR(provider=provider, approve=approve)
```

The callback may be async. It is called once per call: each `foreach` item and each alternative is approved on its own, and parallel steps can ask at the same time, so a callback that prompts a person should take one request at a time. The arguments in the request come from the model and from other tools, so treat them as untrusted input. `run_compiled` takes the same `approve` argument. `sir replay` needs no approval, because it answers from the recording and runs no tool. The CLI commands `sir run` and `sir run-compiled` have no approval prompt yet, so they deny every call of a dangerous tool. Each decision is logged as a `tool.approved` or `tool.denied` event with the tool name and step id, without the arguments. See [examples/approval.py](https://github.com/tictacguy/SIRAgent/blob/main/examples/approval.py).

### Tools from MCP Servers
With the `mcp` extra, SIR can use the tools of a local [MCP](https://modelcontextprotocol.io) server. `mcp_tools` starts the server as a child process, without a shell, talks to it over stdin and stdout, and gives you the tools you allow by name as ordinary SIR tools:

```python
from sir import SIR
from sir.mcp import mcp_tools

async with mcp_tools("python", ["notes_server.py"],
                     allow=["search_notes", "delete_note"], trusted=["search_notes"]) as tools:
    result = await SIR(provider=provider, approve=approve).arun("Delete my draft notes", tools)
```

The defaults assume the server may be careless or hostile:

- `allow` is required, and nothing else the server offers is exposed. A name the server does not offer raises `ValueError`.
- Every allowed tool is dangerous, so its calls go through the `approve` callback (see above) and are denied without one, unless you list it in `trusted`. Hints the server sends about its own tools, such as "read-only", are ignored.
- The server gets a minimal environment (`HOME`, `PATH`, `USER` and similar), not the one of your program, so API keys in your environment do not reach it. Pass `env=` to give it what it needs.
- Starting the server and listing its tools must finish within `startup_timeout` (30 s). Each call is bounded by `Limits.tool_timeout` like any other tool, and counts against the tool call budget.
- Arguments are checked against the tool's input schema before the call. Results longer than `max_output_chars` (100,000) are cut, and descriptions are cut to 300 characters before they reach the planning prompt.
- An error reported by the server, or a request from the server for user input, fails the step with `MCPToolError`.

Tool descriptions and results still come from the server and reach the model, so treat them as untrusted text, as with any other tool output. Only stdio servers are supported; remote (HTTP) servers are not. The server is stopped when the `async with` block ends. See [examples/mcp_notes.py](https://github.com/tictacguy/SIRAgent/blob/main/examples/mcp_notes.py).

## Cross-Agent DAG Federation

Multiple SIR instances collaborate on a single distributed DAG. The parent agent sees child agents as regular `delegate_<name>` tools. During planning, the LLM delegates sub-tasks to specialised agents whose results flow back into the parent graph via normal `$sN.result` references.

```python
from sir import SIR, tool, Federation

@tool
def search(query: str) -> str:
    """Search the web."""
    return requests.get(f"https://api.search.com?q={query}").text

@tool
def write_article(topic: str, sources: str) -> str:
    """Write a blog post."""
    return f"Article about {topic}..."

researcher = SIR(model="gpt-4o")
writer = SIR(model="claude-sonnet-4-20250514")

fed = Federation(
    parent=SIR(model="gpt-4o"),
    agents={
        "researcher": (researcher, [search]),
        "writer":     (writer,     [write_article]),
    },
)
result = fed.run("Research quantum computing and write a blog post")
print(result.final_result)
```

The parent LLM produces a DAG like:

```json
{"s":[
  {"id":"s1","t":"delegate_researcher","a":{"task":"Find latest quantum computing breakthroughs"}},
  {"id":"s2","t":"delegate_writer","a":{"task":"Write a blog post using these sources: $s1.result"},"d":["s1"]}
],"fs":"s2"}
```

Each `delegate_*` call spawns a full child SIR pipeline (plan → optimise → execute) with its own tools and model. You can also mix delegate tools with parent-level tools:

```python
@tool
def publish(content: str) -> str:
    """Publish to CMS."""
    return "published"

result = fed.run(
    "Research AI news, write a post, and publish it",
    tools=[publish],  # parent-level tools
)
```

Agents can be added or removed at runtime:

```python
fed.add_agent("translator", SIR(model="qwen2.5:14b"), [translate])
fed.remove_agent("translator")
```

## Providers

All providers read API keys from environment variables by default. You can also pass them explicitly.

### Ollama (default)
```python
from sir.providers import OllamaProvider
sir = SIR(provider=OllamaProvider(model="qwen2.5:14b"))
```

### OpenAI
```python
from sir.providers import OpenAIProvider
sir = SIR(provider=OpenAIProvider(model="gpt-4o"))  # reads OPENAI_API_KEY
```

### Claude (Anthropic)
```python
from sir.providers import ClaudeProvider
sir = SIR(provider=ClaudeProvider(model="claude-sonnet-4-20250514"))  # reads ANTHROPIC_API_KEY
```

### Gemini (Google)
```python
from sir.providers import GeminiProvider
sir = SIR(provider=GeminiProvider(model="gemini-2.5-flash"))  # reads GEMINI_API_KEY
```

### AWS Bedrock
```python
from sir.providers import BedrockProvider
sir = SIR(provider=BedrockProvider(model="anthropic.claude-sonnet-4-20250514-v1:0"))  # reads AWS_REGION + AWS_BEARER_TOKEN_BEDROCK
```

### OpenRouter
```python
from sir.providers import OpenRouterProvider
sir = SIR(provider=OpenRouterProvider(model="openai/gpt-4o"))  # reads OPENROUTER_API_KEY
```

### Perplexity
```python
from sir.providers import PerplexityProvider
sir = SIR(provider=PerplexityProvider(model="sonar-pro"))  # reads PERPLEXITY_API_KEY
```

### Mistral
```python
from sir.providers import MistralProvider
sir = SIR(provider=MistralProvider(model="mistral-large-latest"))  # reads MISTRAL_API_KEY
```

### Custom Provider
```python
from sir.providers.llm import LLMProvider

class MyProvider(LLMProvider):
    async def generate(self, messages, **kwargs) -> str:
        return await my_custom_llm(messages)
```

SIR calls `generate` with `max_tokens`, `timeout` (seconds, or `None`) and `json_mode` (`True` when the answer must be a JSON graph, `False` for the reasoning pass). Use the ones your backend supports and ignore the rest. SIR also enforces `Limits.llm_timeout` around the call. Call `self._track_tokens(input_tokens, output_tokens)` after each request if you want the token budget to count your provider.

## Configuration

```python
sir = SIR(
    provider=OllamaProvider(model="qwen2.5:14b"),
    embed_provider=OpenAIProvider(model="unused", embed_model="text-embedding-3-small"),
    memory_path="dags.bin",           # binary memory file
    enable_memory=True,               # toggle memory system
    enable_optimizer=True,            # toggle graph compression
    enable_speculation=True,          # start steps as soon as their deps finish
    enable_reasoning=True,            # toggle reasoning pass
    tool_mode="adaptive",             # "adaptive" | "strict" | "required"
    deprecation_threshold=3.0,        # score below this -> deprecated
    similarity_threshold=0.78,        # semantic memory match threshold
    max_tokens=4096,                  # LLM output limit
    llm_retries=2,                    # retry on LLM/parse failure
    limits=Limits(),                  # timeouts, plan size, concurrency, budgets
    deterministic=False,              # one tool call at a time, in a fixed order
)
```

## Limits and Budgets

Every run is bounded by a `Limits` object. Pass your own to change the defaults; `None` turns a limit off.

```python
from sir import SIR, Limits

sir = SIR(limits=Limits(
    llm_timeout=300,      # seconds per LLM request
    tool_timeout=120,     # seconds per tool call
    max_steps=50,         # steps in a plan or a repair graph
    max_concurrency=8,    # tool calls running at the same time
    max_llm_calls=10,     # LLM calls per run: planning, retries, healing, reasoning
    max_llm_tokens=None,  # input + output tokens per run, as reported by the provider
    max_tool_calls=500,   # tool calls per run, every foreach item and retry included
    max_heal_rounds=1,    # self-healing rounds per run
    max_heal_steps=None,  # steps in one repair graph (None: max_steps applies)
    max_heal_tokens=None, # tokens self-healing may use per run
))
```

The values above are the defaults. A run usually needs one to five LLM calls, so the defaults only stop runs that have gone wrong, for example a planner that never returns a valid graph or a `foreach` over a very long list returned by a tool.

| Limit | When it is reached |
|---|---|
| `llm_timeout` | The request is abandoned. During planning this counts as a failed attempt; after the last retry, `ProviderError` is raised. The reasoning pass and self-healing log a warning and the run continues. |
| `tool_timeout` | The step fails with a timeout message, and retries apply. A synchronous tool runs in a thread that Python cannot stop, so the thread finishes in the background. |
| `max_steps` | A longer plan is rejected like an invalid one (`GraphValidationError` after the retries). A longer repair graph is discarded. `run_compiled` raises `CompiledDAGError`. |
| `max_concurrency` | Further tool calls wait for a free slot. The timeout starts when the call starts. |
| `max_heal_rounds`, `max_heal_steps`, `max_heal_tokens` | Self-healing stops, or discards a repair that is too large, and the run goes on with the results it has. Nothing is raised. See [Self-Healing](#self-healing). |
| `max_llm_calls`, `max_llm_tokens`, `max_tool_calls` | `BudgetExceededError` is raised and the run stops. Steps still running are cancelled. The token budget is checked after each call, so the call that crosses it has already happened. |

`run_compiled` takes `limits=` too and applies the tool limits. Federated child agents use their own `limits`; for the parent, each delegation is one tool call subject to `tool_timeout`.

## Usage and Logging

Every `GraphResult` reports what the run used in `result.usage`, across planning, retries, steps, self-healing and the reasoning pass:

```python
result = sir.run("...", tools)
u = result.usage
print(u.llm_calls, u.input_tokens, u.output_tokens, u.llm_ms, u.tool_calls, u.tool_ms)
```

Token counts are the ones reported by the provider. `llm_ms` and `tool_ms` add up the time of each call, so `tool_ms` can be larger than the run time when tools run in parallel. `run_compiled` reports tool usage and no LLM calls. In a `Federation` run, the usage covers the parent; each child run has its own.

SIR logs to the `sir` logger. Each record carries the run id (`record.sir_run_id`, also in `result.run_id`) and, for the records below, an event name (`record.sir_event`) and event fields as `sir_<field>` attributes:

| Event | Level | Fields |
|---|---|---|
| `memory.hit` | INFO | `logic_id`, `times_used`, `avg_score` |
| `llm.call` | DEBUG | `input_tokens`, `output_tokens`, `duration_ms` |
| `plan.repaired` | INFO | `repair`: `bare_step` or `numeric_ids` (see the CHANGELOG) |
| `plan.attempt_failed` | WARNING | `attempt`, `error_type` |
| `plan.optimized` | INFO | `optimizations` |
| `plan.ready` | INFO | `steps`, `final_step` |
| `step.finished` | DEBUG, INFO if failed | `step_id`, `tool`, `status`, `duration_ms` |
| `mcp.connected` | INFO | `tools` (the allowed names), `offered` (how many tools the server offers) |
| `tool.approved`, `tool.denied` | INFO, WARNING if the callback failed | `tool`, `step_id`, `reason` (`denied`, `no_callback` or `callback_error`), `error_type` |
| `heal.start`, `heal.done`, `heal.failed` | INFO, INFO, WARNING | `round`, `failed_steps`, `repaired_steps`, `error_type` |
| `heal.stopped` | INFO | `reason` (`max_heal_tokens`), `tokens` |
| `replay.failed` | WARNING | `step_id`, `error_type` |
| `reasoning.start`, `reasoning.done`, `reasoning.failed` | INFO, INFO, WARNING | `chars`, `error_type` |
| `compile.saved` | INFO | `path`, `steps` |
| `run.finished` | INFO | `steps`, `failed`, `skipped`, `healed`, `from_memory`, and the `usage` fields |
| `run.failed` | WARNING | `error_type`, and the `usage` fields so far |

`JsonFormatter` writes one JSON object per line, ready for a log collector:

```python
import logging
from sir import JsonFormatter

handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logging.getLogger("sir").addHandler(handler)
logging.getLogger("sir").setLevel(logging.INFO)
```

```json
{"time": "2026-12-17T21:30:00.120000+00:00", "level": "INFO", "logger": "sir", "message": "Run finished: 3 steps (0 failed), LLM calls: 1, tool calls: 3", "run_id": "4f1c2a9b7e10", "event": "run.finished", "steps": 3, "failed": 0, "skipped": 0, "healed": false, "from_memory": false, "llm_calls": 1, "input_tokens": 812, "output_tokens": 96, "llm_ms": 1450.2, "tool_calls": 3, "tool_ms": 35.7}
```

Records at INFO and above carry metadata only: ids, tool names, counts, durations and error types. Content that can include user data is logged only at DEBUG: the start of the reasoning answer, and the error messages, which can quote tool output, model output or the prompt. Each failure event has a `<event>.detail` record at DEBUG with the message in `error`. Turn on DEBUG for the `sir` logger only where its records may hold the data your tools handle.

## Tracing and Replay

### OpenTelemetry

With the `otel` extra installed and an OpenTelemetry SDK configured in your application, SIR reports spans under the tracer `sir`:

```bash
pip install 'sir-agent[otel]'
```

| Span | Attributes |
|---|---|
| `sir.run` | `sir.run_id`, `sir.compiled` for `run_compiled`, and the usage at the end (`sir.usage.llm_calls`, `sir.usage.input_tokens`, ...) |
| `sir.plan` | `sir.plan.attempts`, `sir.plan.steps` |
| `sir.llm` | `sir.llm.json_mode`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` |
| `sir.step` | `sir.step.id`, `sir.step.tool`, `sir.step.status` (or `sir.step.items` and `sir.step.failed_items` for `foreach`) |
| `sir.tool` | `sir.tool.name` |
| `sir.heal`, `sir.reasoning` | none |

A failed span has status ERROR and `error.type`, without the exception message. Like log records at INFO, spans never carry prompts, model output, tool arguments or tool results. Without the extra or without an SDK, nothing is recorded. `arun_stream` reports the inner spans but no `sir.run` span.

### Replay

A replay runs a compiled `.sirx` graph again with the tool outputs of a recorded run: no LLM call, and no call to the real tools. Use it to see how a plan behaves on the data of a past run, for example after a failure.

```bash
sir run-compiled plan.sirx --tools tools.py --record run.json   # or: sir run "..." --tools tools.py --record run.json
sir replay plan.sirx run.json --tools tools.py
```

From Python, `sir.replay.save_recording(result, "run.json")` writes the recording and `await sir.replay.replay("plan.sirx", tools, "run.json")` returns the replayed result and the differences from the recording. `sir replay` exits with 1 if there are differences.

Both files are treated as untrusted input. The `.sirx` file is decoded as data (msgpack) and checked: schema, step limit, unique ids, no cycles, and only tools that it declares and that you pass with `--tools`. The recording is JSON checked against the `GraphResult` schema. Each call is answered from the recording only if a tool you passed has that name, and its arguments pass the usual validation. A recording holds your tools' results: keep it like the data your tools return.

## Errors

Every exception SIR raises on purpose derives from `SIRError`, and all of them can be imported from `sir`.

| Exception | Raised when |
|---|---|
| `SIRError` | Base class. Catch it to handle any SIR failure. |
| `PlanningError` | The planner did not produce a usable graph. Base class of `GraphValidationError`. |
| `GraphValidationError` | After all `llm_retries`, the last model output was not a valid graph: no JSON object, only unknown tools, wrong field types, or a cycle that cannot be repaired. Still importable from `sir.graph`. |
| `ProviderError` | After all `llm_retries`, the last planning call failed inside the provider (network, timeout, authentication). The original exception is in `__cause__`. |
| `ToolArgumentError` | Arguments for a tool do not match its signature. During a run it is recorded on the failed step, not raised. Also a `TypeError`. |
| `ToolNotApprovedError` | A call of a tool marked `dangerous=True` was not approved. During a run it is recorded on the failed step, not raised. |
| `MCPToolError` | A tool from an MCP server failed: the server reported an error, asked for user input, or the `mcp_tools` block had already closed. During a run it is recorded on the failed step, not raised. |
| `BudgetExceededError` | A run reached `max_llm_calls`, `max_llm_tokens` or `max_tool_calls`. `limit`, `used` and `allowed` tell which and by how much. |
| `CompiledDAGError` | A `.sirx` file is invalid or from a newer format, its graph calls a tool it does not declare, or `run_compiled` is missing tools the DAG needs. It is also a `ValueError`. |

Failing tools do not raise. The step is marked `StepStatus.FAILED` with the error message, self-healing may repair it, and the run returns a `GraphResult`. Failures of the reasoning pass and of self-healing are logged as warnings and the run continues with the tool results.

```python
from sir import SIR, GraphValidationError, ProviderError

try:
    result = sir.run("Search AI news and summarize", tools=[search, summarize])
except ProviderError as exc:
    print("LLM not reachable:", exc.__cause__)
except GraphValidationError:
    print("The model did not return a valid plan")
```

## CLI

```bash
sir run "Search AI news and summarize" -t tools.py
sir run "..." -t tools.py --stream     # live streaming
sir ui                                  # launch web dashboard
sir ui --port 8080                      # custom port
sir inspect                             # view evolutionary memory
sir clear                               # clear memory
```

## Web Dashboard

SIR includes a local web dashboard for real-time DAG visualization, execution monitoring, and memory inspection.

```bash
pip install 'sir-agent[ui]'
sir ui --tools tools.py
```

The dashboard listens on `127.0.0.1:7437` and prints a link with a one-time access token, for example `http://127.0.0.1:7437/#token=...`. Open that link: requests without the token are refused. It can only run the tools in the file passed with `--tools`. Provider keys are read from the environment of the `sir ui` process, so export them before starting it. Features:

- **Playground** -- enter a prompt, select provider/model, and run. View the reasoning output, raw LLM JSON, token count, and whether the task was completed in 1 or 1+1 LLM calls.
- **Evolution explorer** -- browse all stored DAGs with an interactive canvas visualization. Inspect step scores, execution counts, deprecated steps, and score evolution over time.
- **Raw LLM output** -- view the exact JSON the LLM produced for debugging.

<p align="center">
  <img src="https://raw.githubusercontent.com/tictacguy/SIRAgent/main/docs/static/playground.png" alt="SIR DAG Example" width="100%">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/tictacguy/SIRAgent/main/docs/static/evolution.png" alt="SIR DAG Example" width="100%">
</p>

### Environment Variables

The dashboard does not read `.env` files. Providers take their settings from the environment of the `sir ui` process, so export the variables before starting it (or load your `.env` into the shell yourself). Supported variables:

```bash
# Ollama (default, no key needed)
OLLAMA_HOST=http://localhost:11434

# OpenAI
OPENAI_API_KEY=sk-...

# Anthropic Claude
ANTHROPIC_API_KEY=sk-ant-...

# Google Gemini
GEMINI_API_KEY=...

# AWS Bedrock
AWS_REGION=us-east-1
AWS_BEARER_TOKEN_BEDROCK=...

# OpenRouter
OPENROUTER_API_KEY=sk-or-...

# Perplexity
PERPLEXITY_API_KEY=pplx-...

# Mistral
MISTRAL_API_KEY=...
```

The chat provider and embedding provider can be configured independently -- for example, use Bedrock for chat and OpenAI for embeddings.

### Tools File

The dashboard loads tools from a Python file. Create a file with `@tool` decorated functions:

```python
# tools.py
from sir import tool

@tool
def search(query: str) -> str:
    """Search the web."""
    return requests.get(f"https://api.example.com?q={query}").text

@tool
def summarize(text: str) -> str:
    """Summarize text."""
    return text[:200]
```

Then enter `tools.py` in the Tools file field.

## DAG Visualization

The following diagram shows an example of a DAG generated by SIR from a single LLM call. Each node represents a tool invocation, and edges represent data dependencies between steps.

<p align="center">
  <img src="https://raw.githubusercontent.com/tictacguy/SIRAgent/main/docs/static/dag.png" alt="SIR DAG Example" width="100%">
</p>

🌐 For more details visit the [SIR website](https://tictacguy.github.io/SIRAgent/).

## Roadmap

The following features are under active development.

### ~~Cross-Agent DAG Federation~~ ✅

~~Multiple SIR instances collaborating on a single distributed DAG. Steps can be delegated to specialized agents, with results flowing back into the parent graph. Multi-agent orchestration in a single-shot planning cycle.~~

### ~~Self-Healing DAGs~~ ✅

~~When a step fails, SIR generates a targeted micro-DAG in one additional LLM call per round to repair only the broken branch -- without re-executing the entire graph. A natural extension of evolutionary memory applied to runtime fault recovery.~~

### ~~Compile-Once, Run-Anywhere DAG Caching~~ ✅

~~Optimized DAGs are compiled into a binary executable format that no longer requires the LLM. For recurring tasks, SIR becomes a pure runtime with zero inference latency and zero token cost.~~

## Versioning

Versions follow Semantic Versioning, with the rules for 0.x releases described in [API stability](https://github.com/tictacguy/SIRAgent/blob/main/docs/api-stability.md). That page also lists what counts as public API and how deprecations are announced. Every change is recorded in the [changelog](https://github.com/tictacguy/SIRAgent/blob/main/CHANGELOG.md).

## License

SIR is released under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later). See [LICENSE](LICENSE) for the full text.
