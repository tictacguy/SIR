# Changelog

Notable changes to `sir-agent`. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow [Semantic Versioning](https://semver.org/) as described in [API stability](docs/api-stability.md), and releases are published on [PyPI](https://pypi.org/project/sir-agent/).

## [Unreleased]

## [0.0.5] - 2026-12-18

This release adds two features for agents whose tools change things outside the program: approval for dangerous tools (`@tool(dangerous=True)` with `SIR(approve=...)`; calls are denied when no callback is given) and tools from local MCP servers (`sir.mcp.mcp_tools`, with the new `mcp` extra; every MCP tool needs approval unless you trust it). It also adds per-run limits and budgets, usage reporting, structured logs, OpenTelemetry spans, replay of recorded runs, and self-healing in rounds, and it fixes several bugs in scheduling and self-healing. Before upgrading, read the **Behaviour change** entry under Changed: runs are now bounded by default.

### Added
- Tool arguments are checked against the function signature before each call: missing and unknown parameters, and values of the wrong basic type. A failed check fails the step with `ToolArgumentError` (exported from `sir`), without calling the tool or retrying. `ToolSpec.validate_args` runs the same check. See "Tool Arguments and Allowed Tools" in the README.
- `Limits` (exported from `sir`), passed as `SIR(limits=...)` and `run_compiled(..., limits=...)`: timeouts per LLM request and per tool call, a maximum plan size, a maximum number of concurrent tool calls, and per-run budgets of LLM calls, tokens and tool calls. Exceeding a budget raises `BudgetExceededError` and cancels the steps still running. See "Limits and Budgets" in the README.
- `GraphResult.usage` (a `Usage`, exported from `sir`): LLM calls, input and output tokens, time in LLM calls, tool calls and time in tools for the whole run, including retries, self-healing and the reasoning pass. `GraphResult.run_id` identifies the run in the logs. See "Usage and Logging" in the README.
- Structured log records: every record of the `sir` logger carries the run id, and the main steps of a run are logged as named events with their fields (`plan.ready`, `step.finished`, `run.finished`, `run.failed` and others). `JsonFormatter` (exported from `sir`) writes them as JSON lines.
- Deterministic mode: `SIR(deterministic=True)`, and the `deterministic` argument of `run_compiled`, `execute_graph` and `execute_graph_stream`, run one tool call at a time in a fixed order, so the same plan and tools give the same calls and results on every run. See "Deterministic Runs" in the README.
- Property-based tests (hypothesis) for graph handling: validation of random plans, topological order, reference resolution, and deterministic runs under random timings and hash seeds.
- Runnable examples in `examples/` (basic run, memory, federation, compiled graphs) that work offline with a scripted provider. CI runs them.
- An API reference generated from the docstrings, and a production checklist, published on the website next to the existing landing page. The `docs` extra installs what is needed to build them (`mkdocs build --strict`).
- Optional OpenTelemetry spans for runs, planning, LLM calls, steps and tool calls, with metadata only. Install the `otel` extra and configure an SDK. See "Tracing and Replay" in the README.
- `sir replay`: runs a compiled `.sirx` graph with the tool outputs of a recorded run, without LLM or real tool calls, and lists the differences. `sir run` and `sir run-compiled` take `--record` to save a run. The same from Python with `sir.replay`.
- Approval for dangerous tools. `@tool(dangerous=True)` marks a tool whose calls need approval; `SIR(approve=...)` and `run_compiled(..., approve=...)` take a callback (sync or async) that receives a `ToolApprovalRequest` (exported from `sir`) and must return `True` for the call to run. Without a callback, calls of dangerous tools are denied and the step fails with `ToolNotApprovedError` (exported from `sir`), without retries. Decisions are logged as `tool.approved` and `tool.denied` events. See "Dangerous Tools and Approval" in the README and `examples/approval.py`.
- Tools from local MCP servers, with the new `mcp` extra. `sir.mcp.mcp_tools` starts a server as a child process over stdio, without a shell, and yields the tools named in `allow` as SIR tools; nothing else the server offers is exposed. Every allowed tool needs approval unless it is listed in `trusted`, and the server gets a minimal environment unless you pass `env`. Arguments are checked against the tool's input schema, results and descriptions are cut to a maximum length, and server errors fail the step with `MCPToolError` (exported from `sir`). Remote (HTTP) servers are not supported. See "Tools from MCP Servers" in the README and `examples/mcp_notes.py`.
- Self-healing in rounds, with budgets. `Limits.max_heal_rounds` (default 1, as before) sets how many repair rounds a run may make; each round repairs the steps that are still failed and sees the errors of the previous attempt. `Limits.max_heal_steps` caps the size of one repair graph (default: `max_steps`), and `Limits.max_heal_tokens` caps the tokens self-healing may use per run; when it is used up, no new round starts and a `heal.stopped` event is logged. `heal.start`, `heal.done` and `heal.failed` carry the round number. See "Self-Healing" in the README.
- `execute_graph` takes `completed` (results of steps that already succeeded) and `failed` (ids of steps that did not), to continue an earlier run: the graph's steps can depend on and reference those steps, which are not run again. `validate_graph` and `topological_sort` take the matching `external` ids.

### Security
- Tool outputs and tool error messages are treated as untrusted data when they go back into a prompt. In the reasoning pass, the self-healing call and the memory notes of the planning prompt they are wrapped in a block with a random tag, and the model is told not to follow instructions found inside it. In the self-healing call they moved from the system prompt to the user message.
- A self-healing repair graph can no longer replace steps that did not fail. Before, a repair could reuse the id of a step that had succeeded and overwrite its result with a new call. Steps that try this are now dropped.
- Failure notes stored in the evolutionary memory are cut to 100 characters on every path.
- `SECURITY.md` with the private reporting process, and a [threat model](docs/security/threat-model.md).
- `.sirx` files are treated as untrusted input: decoding errors and invalid contents raise `CompiledDAGError` instead of other exceptions, and `run_compiled` refuses graphs with duplicate step ids, cycles or dependencies on missing steps instead of running them.

### Changed
- `.sirx` files record only the tools their graph uses, not every tool available at compile time, so `run_compiled` no longer needs unused tools. `run_compiled` refuses a file whose graph calls a tool it does not declare, and passes only the declared tools to the executor.
- Alternatives (`alt`) that name an unknown tool are removed when the graph is validated, like steps with unknown tools.
- The schema of a tool no longer lists `*args` or `**kwargs` as required parameters.
- `enable_speculation` now means dependency-driven scheduling: each step starts as soon as its own dependencies have finished. With `False`, steps run layer by layer. `StepStatus.SPECULATIVE` and `StepResult.speculative` are no longer produced. `GraphResult.steps` lists steps in plan order.
- `execute_graph_stream` takes `enable_speculation`, and `arun_stream` passes the instance setting.
- `hypothesis` added to the `dev` extra, for property-based tests of the scheduler.
- **Behaviour change:** runs are bounded by default: 300 s per LLM request, 120 s per tool call, 50 steps per plan, 8 concurrent tool calls, 10 LLM calls and 500 tool calls per run. To turn a limit off, set it to `None`, for example `SIR(limits=Limits(tool_timeout=None, max_tool_calls=None))`. Setting every field to `None` restores the unlimited behaviour of earlier versions.
- Providers now receive `timeout` and `json_mode` besides `max_tokens`. `OllamaProvider` passes `max_tokens` as `num_predict` and sets the request timeout; before, a model stuck in a repetition could generate without end. The OpenAI-compatible providers (OpenAI, Gemini, OpenRouter, Perplexity, Mistral) pass `max_tokens` and `timeout`, and ask for JSON output only for planning and self-healing, no longer for the free-text reasoning pass. `ClaudeProvider` and `BedrockProvider` pass the timeout ([#34](https://github.com/tictacguy/SIRAgent/issues/34)).
- CI checks types with mypy and measures test coverage (floor 65%). `mypy` and `pytest-cov` are in the `dev` extra.
- Log records at INFO and above no longer contain the start of the reasoning answer or error messages, which can quote tool output, model output or the prompt. Those are now logged at DEBUG; the warnings keep the error type.
- The plan parser repairs two shapes that small models often produce, and logs a `plan.repaired` event for each: a single step written without the `s` list (`{"t": "search", "a": {...}}`) becomes a plan of one step, if it is the only JSON object in the output; integer step ids, dependencies and `fs` become `"sN"`. Values are only moved or renamed, never evaluated. Other malformed plans are rejected as before.
- In a `foreach` step, `$item` inside a longer string argument is now replaced with the item as text, like `$sN.result` references already were: `{"url": "https://example.com/$item"}` calls the tool with each URL. Before, the tool received the literal `$item`. A whole-value `$item` keeps the item's type. The replacement is a plain text substitution in one pass: nothing is evaluated, and text inserted from an item or a step result is not scanned for further references ([#48](https://github.com/tictacguy/SIRAgent/issues/48)).
- `GraphResult.steps` also lists the steps of a repair graph that failed or were skipped, after the steps of the plan. A repaired step that fails again shows the error of the repair, not the first one.

### Fixed
- A plan with an inline `foreach` list crashed with `AttributeError` when the optimizer merged duplicate steps. Found by the new type check.
- Steps could run before the step they depend on, and then run a second time. With speculative execution on (the default), a step whose dependency was only an ordering one (`d` without `$sN.result`) was started while that dependency was still running, even if the dependency then failed. Its result was thrown away and the step ran again. A tool with side effects, such as sending an email, could act twice and in the wrong order. The executor now starts each step only after all its dependencies have finished, and runs it once ([#35](https://github.com/tictacguy/SIRAgent/issues/35)).
- A step that listed the same dependency twice made the run fail with "Unresolvable dependencies (cycle?)", although the plan had no cycle. A repeated dependency now counts once, and validation removes the duplicates ([#45](https://github.com/tictacguy/SIRAgent/issues/45)).
- When validation removed a step with an unknown tool, the steps depending on it kept the dependency, and validation crashed with `KeyError`. These dependencies are now dropped; a dependency on a step that does not exist raises `GraphValidationError` naming the step ([#46](https://github.com/tictacguy/SIRAgent/issues/46)).
- Steps in the same layer of the topological order came out in an order that depended on Python's string hashing, so it could change between processes. They now keep plan order.
- A repair graph from self-healing can now use the results of the steps that succeeded. It ran without them, so a `$sN.result` reference in a repair reached the tool as literal text.
- After a repair, the skipped steps below it run through the executor, with `foreach`, conditions, alternatives, retries and argument checks. Before, a simplified replay called the tool once with the raw arguments, so a `foreach` step got the literal `$item`.
- New steps in a repair graph get ids of the form `sN`. The prompt used to suggest `h1`, `h2`, but references to such ids are not resolved, so a repair step could not use the result of another one.

## [0.0.4] - 2026-12-18

### Added
- Cross-Agent DAG Federation. `Federation` (exported from `sir`) lets a parent SIR instance delegate sub-tasks to child agents. Each child shows up in the parent's plan as a `delegate_<name>` tool, plans and runs its own sub-DAG, and its result flows back through the usual `$sN.result` references. Agents can be added or removed at runtime with `add_agent` and `remove_agent`.
- `GraphResult.federated`, set to `True` when a result comes from a federated run.
- Exception hierarchy, exported from `sir`: `SIRError` as the base, `PlanningError`, `GraphValidationError` (now a subclass of `PlanningError`, still importable from `sir.graph`), `ProviderError` and `CompiledDAGError` (also a `ValueError`). See the Errors section of the README.
- An offline test suite in `tests/` that uses a scripted fake provider, so it needs no network access or API keys. Run it with `pip install -e '.[dev]'` and `pytest`.

### Security
- The web dashboard (`sir ui`, from 0.0.2) no longer trusts requests just because they come from the local machine. A web page open in the same browser could previously connect to it, run Python code from a file path of its choice, read files outside the static folder, and point the planner at a model server of its choice. The dashboard now requires a random access token shown at start-up, refuses WebSocket connections from other origins and requests with a foreign `Host` header, serves static files from one folder only, and loads tools only from the file given with the new `--tools` option.

### Changed
- **Behaviour change:** `sir ui` takes the tools file with `--tools` at start-up; the tools path field in the dashboard is gone. The dashboard no longer reads a `.env` file from the working directory: export provider keys before starting it.
- Planning failures are typed. When all retries fail, `run`, `arun`, `arun_stream` and `compile` raise `ProviderError` if the last attempt failed in the provider, and `GraphValidationError` if the model output was not a valid graph. Before, they re-raised whatever the last attempt raised, for example a `ConnectionError` from the HTTP client or a pydantic `ValidationError`. Code that caught those specific types should catch `ProviderError` or `GraphValidationError`, or `SIRError` for both.
- The repository moved to [tictacguy/SIRAgent](https://github.com/tictacguy/SIRAgent) and the website to [tictacguy.github.io/SIRAgent](https://tictacguy.github.io/SIRAgent/). The package metadata now points to the new URLs. The old addresses redirect.
- README: documentation for federation, website badge, quoted install commands for shells like zsh, instructions for installing from the repository, and an explicit license section.
- Releases are built and uploaded to PyPI by a GitHub Actions workflow with Trusted Publishing, after a maintainer publishes a GitHub release and approves the deployment. No PyPI token is stored. See [docs/releasing.md](docs/releasing.md).
- Small wording fixes in docstrings, CLI help, the web dashboard and the website. Failed-step notes in the evolutionary memory now read `auto: failed: <error>`.

### Fixed
- The planner output parser no longer picks a JSON fragment from the model's reasoning. With reasoning models (for example qwen3 through Ollama), the text before the graph can quote pieces of the plan; SIR used to take the first JSON object it found, often a single step's arguments, and the run failed. Text up to `</think>` is now dropped, braces inside JSON strings are handled, and the last object that looks like a graph is used.
- The planner's request for a reasoning pass (`nr: true`) was ignored whenever the graph optimizer was on, which is the default. The optimizer rebuilt the graph without that flag, so tasks that needed a comparison or a summary returned the raw output of the last tool instead, unless the keyword heuristic happened to match the prompt. The optimizer now keeps every field of the graph.

## 0.0.3 and earlier

See the [commit history](https://github.com/tictacguy/SIRAgent/commits/main).

[Unreleased]: https://github.com/tictacguy/SIRAgent/compare/v0.0.5...HEAD
[0.0.5]: https://github.com/tictacguy/SIRAgent/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/tictacguy/SIRAgent/releases/tag/v0.0.4
