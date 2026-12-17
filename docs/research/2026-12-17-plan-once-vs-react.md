# Planning once vs. acting step by step: an evaluation of SIR with a small local model

*Draft, 2026-12-17. Results sections are filled in as runs complete. Every number in this document comes from the files in `evals/results/`; nothing is estimated.*

## Abstract

SIR asks an LLM for a complete graph of tool calls in a single inference and then executes it locally. Earlier measurements of SIR counted LLM calls, tokens and time on five tasks, but never checked whether the answers were correct. This study adds that check. We build a deterministic tool world with 14 tasks whose answers are known, and compare SIR against two ReAct baselines that share the same tools and model: one tool call per turn, and several tool calls per turn. We measure task success with 95% intervals, LLM calls, tokens and wall time over several seeds, and run ablations of SIR's reasoning pass, self-healing, optimizer and evolutionary memory. All runs use a small open model (qwen2.5:3b) on a laptop, so the findings describe small models and may not transfer to larger ones. Building the evaluation also exposed four defects in SIR itself, which we report and fix before measuring the fixed version.

*(Findings: to be written from the data.)*

## 1. Questions

1. **H1.** On tasks whose tool calls can be planned in advance (single lookups, independent lookups, chains), does SIR reach the same success rate as ReAct while using fewer LLM calls, fewer tokens and less time?
2. **H2.** On tasks where the next call depends on a value only known at run time (aggregating over a list returned by a tool, if/else on an observed value), how much success does a plan-once agent lose, and can an optional second planning call that sees the observations recover it at a lower cost than ReAct?
3. **H3.** With transient tool failures, how much do SIR's per-step retry and self-healing recover, and at what extra cost?
4. **H4.** Does SIR's evolutionary memory change success or cost when a task is asked again in different words?

## 2. Related work

Only sources we opened are listed. For most 2026 papers we read the abstract, not the full text.

- **Plan first, then execute.** LLMCompiler ([Kim et al., ICML 2024](https://arxiv.org/abs/2312.04511)) plans a dependency graph of function calls and runs it in parallel. Compared with ReAct it reports up to 3.7x lower latency, up to 6.7x lower cost and up to about 9% higher accuracy. SIR follows the same basic design: one planning call, a graph with dependencies, parallel local execution. Agentic Plan Caching ([NeurIPS 2025](https://arxiv.org/abs/2506.14852)) reuses plan templates across requests and reports about 50% lower cost and 27% lower latency at similar performance. SkillDroid ([2026](https://arxiv.org/abs/2604.14872)) compiles successful trajectories into templates replayed without LLM calls and reports 85.3% success with 49% fewer LLM calls than a stateless baseline. These are the closest counterparts to SIR's memory and to its compiled `.sirx` graphs.
- **Where planning first falls short.** On AppWorld ([Trivedi et al., 2024](https://arxiv.org/abs/2407.18901)), with GPT-4o, task goal completion on the normal test set is 48.8 for ReAct and 44.6 for Plan & Execute; on the challenge set it is 30.2 and 19.7. Tasks that need intermediate observations favour step-by-step agents.
- **Memory that scores itself.** [Zhou et al. (2026)](https://arxiv.org/abs/2610.17544) find that memories which judge their entries by counting successes and failures serve 7.0 to 13.5 times more stale answers than certified memories on multi-hop questions over edited facts, and 35 to 73 times more on code tasks. SIR's step scores are this kind of counter.
- **Repairing failures.** [Suresh Babu and Agrawal (2026)](https://arxiv.org/abs/2606.01416) route failures to targeted fixes and report 98.8% task success against 94.5% for retry only and 93.8% for full replanning, on a benchmark of 100 fault-injected tasks. [ParaRecover (EMNLP 2026)](https://arxiv.org/abs/2609.12345) shows that error propagation across dependent parallel branches remains hard for current models.
- **Several agents or one.** On τ²-bench, [Yang and Shi (2026)](https://arxiv.org/abs/2610.27655) find a centralized multi-agent system worse than a single agent in 12 of 13 settings, by 28 points on average, and only level at 5.5 times the tokens. This is relevant to SIR's federation feature, which we do not evaluate here.

## 3. Method

### 3.1 Tool world

`evals/world.py` defines seven tools over a small synthetic company: an employee's office city, manager and salary, the members of a project, the temperature of a city, currency conversion and arithmetic. Every tool is a pure function, so every task has exactly one correct answer. The world can add a fixed per-tool delay and transient failures. Whether a call fails depends only on the seed, the tool, its arguments and the attempt number, so runs are reproducible even when tools execute concurrently.

### 3.2 Tasks

`evals/tasks.py` holds 14 tasks in five categories:

| Category | Tasks | What it needs |
|---|---|---|
| single | 2 | one tool call |
| parallel | 3 | independent lookups, then a combination |
| chain | 3 | each call needs the previous result |
| fanout | 3 | a call returns a list, then one call per item and an aggregate |
| adaptive | 3 | the right next call depends on a value known only at run time |

Each task also has a paraphrase. Expected answers are computed from the world, not written by hand. The checker accepts a number within 0.5% of the expected value and matches strings as whole words. Its known weakness is that an answer listing many values can pass by including the right one; we report how often answers look like that.

### 3.3 Agents

All agents receive the same tool descriptions and talk to the model through the same wrapper, which counts calls, tokens and time.

- **sir**: SIR 0.0.4 with default settings and memory off.
- **sir+mem**: SIR with evolutionary memory, one memory file per seed that persists from the first round of tasks to the paraphrased round.
- **react**: ReAct with one tool call per turn and the tool result fed back as an observation, at most 12 turns.
- **react-par**: the same loop, but a turn may request several tool calls, which run concurrently. This is the closest prompt-level analogue of native parallel function calling and is the stronger baseline.

Ablations, run in a second phase on the fixed code (section 3.6): SIR without the reasoning pass, without self-healing, without the optimizer, and with layer-by-layer scheduling instead of starting each step as soon as its own dependencies finish.

### 3.4 Protocol

Each seed runs every task twice: first with the original prompt, then with the paraphrase. Sampling randomness comes from the model, so seeds are repeated runs rather than different task sets. Runs whose failure was caused by the LLM server (timeouts, connection errors) are discarded and repeated; failures caused by the agent are kept.

The number of seeds was planned as 3 for every agent. For SIR 0.0.4 (phase A1) we stopped after one seed: it solved 0 of 28 runs, a 95% Wilson interval of [0, 12.1%], so more seeds of the same code would only narrow an interval that already answers the question, at a cost of shared GPU time. The ReAct baselines run on all 3 seeds. The change is logged with its time in `NOTES.md` next to the results.

### 3.5 Setup

- Model: qwen2.5:3b (instruct, Q4_K_M, 1.9 GB) served by Ollama 0.40.21 on an Apple M4 laptop with 16 GB of memory. We first tried qwen3:4b with thinking mode off; it still wrote 1,300 to 5,500 tokens of reasoning inline per call (100 to 380 s each), which made a full run infeasible and polluted the JSON the agents had to parse, so we dropped it.
- Output cap: every call is limited to the agent's `max_tokens` (4096 for SIR, 1024 for ReAct) through Ollama's `num_predict`. Without it, one call fell into an endless repetition and passed 5,400 tokens before the request timeout. SIR's own Ollama provider ignored `max_tokens` at the time (defect 3 below), so the cap is applied by the evaluation runner for all agents alike.
- Other projects used the same Ollama server during the runs. Success, calls and tokens do not depend on load; wall time does, so each record stores the one-minute load average, and latency claims are limited to runs repeated with the machine otherwise idle.
- Reproduction: `evals/results/2026-12-17-phase-a/run-a1.sh` (first launch) and `run-night.sh` (the rest of A1 and phase A2). The arguments, git commit and versions of each start are in the `.meta.json` file next to the results, and `NOTES.md` records every interruption and change of plan.

### 3.6 Code versions, and defects found while building the evaluation

Phase A1 measures SIR as released in 0.0.4 (commit 05ebcb2). While writing the harness and the tests around it we found four defects in that code. Each one has a public issue, a regression test that fails on 0.0.4, and a fix under review:

1. **The planner parser picked JSON fragments out of the model's reasoning** instead of the final graph, when a model wrote text before its answer (#14, fix #15).
2. **Speculative execution ran steps before their dependencies and then ran them again** (#35, fix #36). A step whose dependency was ordering-only started while that dependency was still running, even if it then failed; its result was discarded and the step ran a second time. With side-effecting tools this means repeated and out-of-order actions. The fix replaces speculation with dependency-driven scheduling.
3. **Providers ignored the output cap** (#34, fix #39): the Ollama and OpenAI-compatible providers did not pass `max_tokens` to the server.
4. **The optimizer dropped the planner's request for a reasoning pass** (#37, fix #38). With the optimizer on, which is the default, `nr: true` was lost, and the reasoning pass ran only when a keyword heuristic matched the prompt.

Defect 4 matters for interpretation. In A1, SIR's reasoning pass was effectively off for most prompts, so A1 SIR numbers are not valid for any comparison that depends on reasoning, nor as an optimizer ablation. They remain valid for planning success, LLM calls and tokens. Phase A2 runs from branch `research/phase-a2`, which is 0.0.4 plus fixes 1, 2 and 4, plus typed errors and tool argument validation (#32, #33). All A2 runs started after every fix was in place.

## 4. Results

*(Pending.)*

## 5. Limitations

- One small model. Larger models plan better, and the gap between agents may shrink or change sign.
- A synthetic world with 14 tasks. It isolates the control loop well, but it is not a public benchmark. Public benchmarks that fit a plan-once agent (NESTful, BFCL parallel_multiple) are the next step.
- ReAct baselines use prompt-level JSON actions, not the model's native function calling.
- *(More to be added from the results.)*
