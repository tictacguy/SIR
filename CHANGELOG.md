# Changelog

Notable changes to `sir-agent`. Versions follow the releases published on [PyPI](https://pypi.org/project/sir-agent/).

## 0.0.4 (unreleased)

### Added
- Cross-Agent DAG Federation. `Federation` (exported from `sir`) lets a parent SIR instance delegate sub-tasks to child agents. Each child shows up in the parent's plan as a `delegate_<name>` tool, plans and runs its own sub-DAG, and its result flows back through the usual `$sN.result` references. Agents can be added or removed at runtime with `add_agent` and `remove_agent`.
- `GraphResult.federated`, set to `True` when a result comes from a federated run.
- Exception hierarchy, exported from `sir`: `SIRError` as the base, `PlanningError`, `GraphValidationError` (now a subclass of `PlanningError`, still importable from `sir.graph`), `ProviderError` and `CompiledDAGError` (also a `ValueError`). See the Errors section of the README.
- Tool arguments are checked against the function signature before each call: missing and unknown parameters, and values of the wrong basic type. A failed check fails the step with `ToolArgumentError` (exported from `sir`), without calling the tool or retrying. `ToolSpec.validate_args` runs the same check. See "Tool Arguments and Allowed Tools" in the README.
- An offline test suite in `tests/` that uses a scripted fake provider, so it needs no network access or API keys. Run it with `pip install -e '.[dev]'` and `pytest`.

### Security
- Tool outputs and tool error messages are treated as untrusted data when they go back into a prompt. In the reasoning pass, the self-healing call and the memory notes of the planning prompt they are wrapped in a block with a random tag, and the model is told not to follow instructions found inside it. In the self-healing call they moved from the system prompt to the user message.
- A self-healing repair graph can no longer replace steps that did not fail. Before, a repair could reuse the id of a step that had succeeded and overwrite its result with a new call. Steps that try this are now dropped.
- Failure notes stored in the evolutionary memory are cut to 100 characters on every path.
- `SECURITY.md` with the private reporting process, and a [threat model](docs/security/threat-model.md).

### Changed
- Planning failures are typed. When all retries fail, `run`, `arun`, `arun_stream` and `compile` raise `ProviderError` if the last attempt failed in the provider, and `GraphValidationError` if the model output was not a valid graph. Before, they re-raised whatever the last attempt raised, for example a `ConnectionError` from the HTTP client or a pydantic `ValidationError`. Code that caught those specific types should catch `ProviderError` or `GraphValidationError`, or `SIRError` for both.
- `.sirx` files record only the tools their graph uses, not every tool available at compile time, so `run_compiled` no longer needs unused tools. `run_compiled` refuses a file whose graph calls a tool it does not declare, and passes only the declared tools to the executor.
- Alternatives (`alt`) that name an unknown tool are removed when the graph is validated, like steps with unknown tools.
- The schema of a tool no longer lists `*args` or `**kwargs` as required parameters.
- `enable_speculation` now means dependency-driven scheduling: each step starts as soon as its own dependencies have finished. With `False`, steps run layer by layer. `StepStatus.SPECULATIVE` and `StepResult.speculative` are no longer produced. `GraphResult.steps` lists steps in plan order.
- `execute_graph_stream` takes `enable_speculation`, and `arun_stream` passes the instance setting.
- `hypothesis` added to the `dev` extra, for property-based tests of the scheduler.
- The repository moved to [tictacguy/SIRAgent](https://github.com/tictacguy/SIRAgent) and the website to [tictacguy.github.io/SIRAgent](https://tictacguy.github.io/SIRAgent/). The package metadata now points to the new URLs. The old addresses redirect.
- README: documentation for federation, website badge, quoted install commands for shells like zsh, instructions for installing from the repository, and an explicit license section.
- Small wording fixes in docstrings, CLI help, the web dashboard and the website. Failed-step notes in the evolutionary memory now read `auto: failed: <error>`.

### Fixed
- Steps could run before the step they depend on, and then run a second time. With speculative execution on (the default), a step whose dependency was only an ordering one (`d` without `$sN.result`) was started while that dependency was still running, even if the dependency then failed. Its result was thrown away and the step ran again. A tool with side effects, such as sending an email, could act twice and in the wrong order. The executor now starts each step only after all its dependencies have finished, and runs it once ([#35](https://github.com/tictacguy/SIRAgent/issues/35)).

## 0.0.3 and earlier

See the [commit history](https://github.com/tictacguy/SIRAgent/commits/main).
