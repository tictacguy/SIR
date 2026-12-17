# Production checklist

Points to check before SIR runs unattended or for other people. Each one links to the part of the documentation that explains it.

## Limits and budgets

- [ ] Keep `Limits` on. The defaults stop runaway runs: 300 s per LLM request, 120 s per tool call, 50 steps per plan, 8 concurrent tool calls, 10 LLM calls and 500 tool calls per run. Tighten them to what your tasks need, and set `max_llm_tokens` if you pay per token. See [Limits](reference/limits.md).
- [ ] Catch `BudgetExceededError` where you call SIR, and decide what the user sees when a run is stopped. The steps still running are cancelled before the error reaches you.
- [ ] A synchronous tool that times out keeps running in its thread until it returns. Make slow tools `async`, or give them their own timeout, if they hold resources.
- [ ] Pass the same `limits` to `run_compiled`: compiled graphs make no LLM calls, but the tool limits still apply.

## Errors

- [ ] Catch `SIRError` around runs. Planning failures raise `ProviderError` (the provider failed) or `GraphValidationError` (the model's output was not a usable plan); a `.sirx` file that cannot be used raises `CompiledDAGError`. See [Errors](reference/errors.md).
- [ ] A failed step does not raise: check `StepResult.status` and `error` in `GraphResult.steps`, and `GraphResult.healed` if self-healing repaired something.

## Logging and usage

- [ ] Read `GraphResult.usage` (LLM calls, tokens, time in LLM and tools) and record it with your own metrics. See [Results](reference/results.md).
- [ ] Send the `sir` logger to your log collector, with `JsonFormatter` if it reads JSON lines. Every record carries the run id (`sir_run_id`), which is also in `GraphResult.run_id`. See [Logging](reference/logging.md).
- [ ] If you use OpenTelemetry, install the `otel` extra: SIR then reports spans for runs, planning, LLM calls, steps and tool calls, with metadata only. See [Tracing](reference/tracing.md).
- [ ] To investigate a failed run of a compiled plan, record it (`sir run-compiled ... --record`) and replay it offline with `sir replay`. See [Replay](reference/replay.md).
- [ ] Keep the `sir` logger at INFO or above in production. At that level records carry metadata only. At DEBUG they can contain error messages and model output, which can include data from your tools and prompts.

## Tool design

- [ ] Treat tool arguments as untrusted input. They are written by a model, and can contain text that came from other tools or from the user. Validate them inside the tool before using them in a shell command, a database query, a file path or a URL. SIR checks names and basic types against the signature, not meaning.
- [ ] Give each tool only the permissions it needs: a read-only database user for a lookup tool, a fixed directory for a file tool, an allow-list of hosts for an HTTP tool.
- [ ] Make tools with side effects (sending an email, writing a record, paying) safe to call twice, or keep their `retry` at 0. A retry calls the tool again with the same arguments.
- [ ] Pass only the tools a task needs. A compiled `.sirx` file records the tools its plan uses, and `run_compiled` passes only those to the plan.
- [ ] Tool outputs go back into prompts as untrusted data, inside a fenced block. Keep tool outputs short and factual anyway: they are the main way text from outside reaches the model. See the [threat model](security/threat-model.md).

## Secrets

- [ ] Give provider credentials through environment variables or your secret manager, never in code or in tool descriptions. Tool descriptions and arguments are sent to the model.
- [ ] Do not return secrets from tools. Tool results are sent to the model in the reasoning pass, and error messages can end up in memory notes and in DEBUG logs.
- [ ] Keep `.env` files out of version control.

## Memory

- [ ] The memory file (`dags.bin` by default) stores prompts and plans. Put it where only the service can read it, or turn memory off with `enable_memory=False` if prompts may contain personal data.
- [ ] Use one memory file per tenant or per kind of workload. A plan learned for one user's prompts is offered as a starting point for similar prompts.

## Web dashboard

- [ ] The dashboard (`sir ui`) is a tool for local development. Do not run it on servers or shared machines, do not expose its port, and stop it when you are not using it.

## Before each release of your service

- [ ] Pin `sir-agent` to an exact version, and read the [changelog](https://github.com/tictacguy/SIRAgent/blob/main/CHANGELOG.md) before upgrading. Until 1.0, any 0.0.x release can change the API; see [API stability](api-stability.md).
- [ ] Run your tests with a scripted provider and `deterministic=True`, so they do not depend on a model or on timing. The [examples](https://github.com/tictacguy/SIRAgent/tree/main/examples) show the scripted provider.
