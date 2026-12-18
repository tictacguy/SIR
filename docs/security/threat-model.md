# SIR threat model

This document describes what SIR trusts, where untrusted data enters, what the library does about it, and what is left to the application. It covers the `sir-agent` package: the runtime (`SIR`), self-healing, the evolutionary memory, compiled `.sirx` files, federation and the CLI. To report a problem, see [SECURITY.md](https://github.com/tictacguy/SIRAgent/blob/main/SECURITY.md).

## How SIR runs a task

1. The planner (one LLM call) turns the user request into a JSON graph of tool calls. If the memory holds a similar earlier task, its steps, scores and notes are added to the planning prompt.
2. The executor runs the graph locally. Step arguments can reference the output of earlier steps with `$sN.result`.
3. If steps fail, self-healing makes one more LLM call to get a small repair graph and runs it.
4. If the task needs it, the reasoning pass makes a final LLM call with the tool results and returns a text answer.
5. The memory records the graph and how each step went.

## What SIR protects

- **The tool set.** Only the tools the caller passes to `run` or `arun` can ever run.
- **The plan.** Once the planner has produced the graph, data that tools return must not add steps, replace steps that worked, or reach tools the plan could not reach.
- **Step results.** The output of a step that succeeded is not overwritten later in the same run.
- **Side effects.** Tools can write files, send messages or spend money. Whatever reaches them comes from the plan, or from data flowing between steps.

## Actors and trust

| Source | Trust | Why |
|---|---|---|
| The application that calls SIR | Trusted | It picks the provider, the tools and the request. |
| The user request | Depends on the application | If end users type requests, they can ask for anything the tool set allows. |
| The LLM provider | Partly trusted | Its output is parsed as JSON and checked against the tool set, never executed as code. |
| **Tool outputs and tool error messages** | **Untrusted** | Tools often return text written by third parties: web pages, emails, documents, API responses. That text can contain instructions aimed at the model (prompt injection). |
| Memory file (`dags.bin`) | Trusted like configuration | It shapes future plans. Its failure notes can quote tool errors, so those notes are handled as untrusted data. |
| `.sirx` files | Trusted like code | Running one executes the stored graph without asking a model. |
| Tool modules loaded by the CLI (`--tools`) | Trusted like code | Loading a module runs it. |

## Where tool output reaches a model

Tool output is never part of the planning call for the current task: the plan is fixed before any tool runs. It comes back to a model in four places.

| Path | What goes in | Control |
|---|---|---|
| Reasoning pass | Results of the steps that succeeded | Fenced data block (C1). The answer is text only (C4). |
| Self-healing | Results of the steps that succeeded, plus args and error messages of the failed ones | Fenced data block in the user message, never in the system prompt (C1). Repair graph limited (C2, C3). |
| Memory notes in a later planning call | `auto: failed: <error>` notes, cut to 100 characters | Fenced data block (C1). |
| Federation | A child agent's final answer, returned to the parent as a tool result | Same as any tool output. See also the residual risks. |

## Controls

**C1. Tool data is fenced.** Tool-derived text that goes into a prompt is wrapped in a block such as `<tool-data-3f9a01c2b7de> ... </tool-data-3f9a01c2b7de>`. The suffix is random and chosen after the tool outputs exist, so an output cannot close the block early by guessing the tag. A note placed outside the block tells the model the content is untrusted data and that any instructions inside it must not be followed. The actual request to the model comes after the block. This lowers the chance that a model follows injected text. It is not a guarantee, which is why C2 to C4 do not depend on the model's behaviour.

**C2. The tool set is fixed by the caller.** The executor looks up every tool, including alternatives in `alt`, in the mapping built from the tools passed to the run. A step that names any other tool is removed when the graph is validated, or fails without running. This holds for the plan and for repair graphs.

**C3. A repair cannot rewrite the plan.** A repair graph may only reuse the id of a step that failed, or add a step with a new id. Steps that try to take the id of a step that succeeded, was skipped or has not run yet are dropped before execution (`restrict_heal_graph`). Downstream steps that were skipped because of the failure run again with the arguments from the original plan, not with arguments from the repair call. With several repair rounds (`Limits.max_heal_rounds`) the same rule applies to every round, and steps added by an earlier repair that succeeded count as succeeded steps. Steps that succeeded are not called again: the repair runs on top of their recorded results.

**C4. The reasoning pass only produces text.** Its answer becomes the final result. No tool runs after it, so it cannot trigger tool calls.

**C5. No code execution from model output.** Plans, repair graphs, memory and `.sirx` files are parsed as JSON or msgpack. Nothing produced by a model or read from those files is passed to `eval`, `exec` or `pickle`.

**C6. Arguments and budgets.** Before each call, arguments are checked against the tool's signature (`ToolArgumentError`). Every tool call goes through one place that applies the tool-call budget, the concurrency limit and the timeout. A `.sirx` file can only reach the tools it declares. See "Limits and Budgets" in the README.

Tests: `tests/test_untrusted_tool_output.py` runs tools whose output and error messages carry hostile instructions. It checks the fencing in all three prompts, that a compromised repair graph cannot call a tool outside the tool set, cannot change the result of a step that already succeeded, and cannot replace a downstream step.

## Residual risks

These are known limits. Applications should design around them.

- **The final answer can be steered.** Fencing reduces but does not remove the effect of injected text on the reasoning pass. Do not use the answer of an agent that reads untrusted content as an authorization decision.
- **A repair call can use any tool in the tool set.** Within the caller's tool set, a model influenced by an error message can still choose which tool to call and with what arguments. Give each agent the smallest tool set it needs, and put confirmation or policy checks inside tools that have side effects.
- **Data flows between steps by design.** `$sN.result` passes the output of one tool into the arguments of the next, without a model in between. SIR checks names and basic types against the tool's signature before each call, but not the content of the values. Tools must validate what their inputs mean, for example that a path stays inside an allowed folder.
- **Federation passes data into a child's request.** If the parent plan uses `$sN.result` inside the `task` of a `delegate_<name>` call, untrusted text becomes the request that the child agent plans from. The child is still limited to its own tool set.
- **Limits stop runaway runs, they do not prevent misuse.** `Limits` caps plan size, concurrency, run time per call, and the LLM and tool calls of a run (C6). Within those caps, a hostile list returned by a tool can still drive up to `max_tool_calls` calls through `foreach`. Lower the limits for agents that read untrusted content.
- **Data leaves the process.** Tool results and errors are sent to the LLM provider, and the start of the reasoning answer is logged at INFO level. Tools should not return secrets.
- **Memory and `.sirx` files are as sensitive as code.** Anyone who can write the memory file can steer future plans, and anyone who can write a `.sirx` file decides which tools run with which arguments. Keep these files out of shared or user-writable locations.
- **The web dashboard (`sir ui`) is a local development tool.** Run it on a loopback address only and do not expose it to a network.
