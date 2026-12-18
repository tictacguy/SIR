# Planning once vs. acting step by step: an evaluation of SIR with a small local model

*Draft, 2026-12-17, results of phase A added 2026-12-18. Results sections are filled in as runs complete. Every number in this document comes from the files in `evals/results/`; nothing is estimated.*

## Abstract

SIR asks an LLM for a complete graph of tool calls in a single inference and then executes it locally. Earlier measurements of SIR counted LLM calls, tokens and time on five tasks, but never checked whether the answers were correct. This study adds that check. We build a deterministic tool world with 14 tasks whose answers are known, and compare SIR against two ReAct baselines that share the same tools and model: one tool call per turn, and several tool calls per turn. We measure task success with 95% intervals, LLM calls, tokens and wall time over several seeds, and run ablations of SIR's reasoning pass, self-healing, optimizer and evolutionary memory. All runs use a small open model (qwen2.5:3b) on a laptop, so the findings describe small models and may not transfer to larger ones. Building the evaluation also exposed four defects in SIR itself, which we report and fix before measuring the fixed version.

Findings so far (phase A, qwen2.5:3b). With this model SIR almost never produces a usable plan: 0 of 84 runs succeed on the current code (A2), against 75.0% and 77.4% for the two ReAct agents in A1. The main cause is the shape of the model's output, usually a single step without the list of steps. A parser that repairs that shape, and nothing else, lifts SIR to 13.1% (A3), all of it on single-tool tasks; on tasks that need more than one call SIR stays at 0, because the model writes one step where several are needed. The ablations planned for SIR were not run: with no multi-step plan getting through, they would measure nothing. Under 20% injected tool failures, both ReAct agents drop from about 77% to 58.3%, a loss of 18 to 19 points measured on one commit.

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

Ablations, planned for a second phase on the fixed code (section 3.6) and not run so far (section 4.4): SIR without the reasoning pass, without self-healing, without the optimizer, and with layer-by-layer scheduling instead of starting each step as soon as its own dependencies finish.

### 3.4 Protocol

Each seed runs every task twice: first with the original prompt, then with the paraphrase. Sampling randomness comes from the model, so seeds are repeated runs rather than different task sets. Runs whose failure was caused by the LLM server (timeouts, connection errors) are discarded and repeated; failures caused by the agent are kept.

The number of seeds was planned as 3 for every agent. For SIR 0.0.4 (phase A1) we stopped after one seed: it solved 0 of 28 runs, a 95% Wilson interval of [0, 12.1%], so more seeds of the same code would only narrow an interval that already answers the question, at a cost of shared GPU time. The ReAct baselines run on all 3 seeds. The change is logged with its time in `NOTES.md` next to the results.

### 3.5 Setup

- Model: qwen2.5:3b (instruct, Q4_K_M, 1.9 GB) served by Ollama 0.40.21 on an Apple M4 laptop with 16 GB of memory. We first tried qwen3:4b with thinking mode off; it still wrote 1,300 to 5,500 tokens of reasoning inline per call (100 to 380 s each), which made a full run infeasible and polluted the JSON the agents had to parse, so we dropped it.
- Output cap: every call is limited to the agent's `max_tokens` (4096 for SIR, 1024 for ReAct) through Ollama's `num_predict`. Without it, one call fell into an endless repetition and passed 5,400 tokens before the request timeout. SIR's own Ollama provider ignored `max_tokens` at the time (defect 3 below), so the cap is applied by the evaluation runner for all agents alike.
- Other projects used the same Ollama server during the runs. Success, calls and tokens do not depend on load; wall time does, so each record stores the one-minute load average, and latency claims are limited to runs repeated with the machine otherwise idle.
- Reproduction: `evals/results/2026-12-17-phase-a/run-a1.sh` (first launch), `run-night.sh` (the rest of A1 and phase A2) and `run-a3.sh` (the command line of phase A3, started by hand as logged in `NOTES.md`). The arguments, git commit and versions of each start are in the `.meta.json` file next to the results, and `NOTES.md` records every interruption and change of plan.

### 3.6 Code versions, and defects found while building the evaluation

Phase A1 measures SIR as released in 0.0.4 (commit 05ebcb2). While writing the harness and the tests around it we found four defects in that code. Each one has a public issue, a regression test that fails on 0.0.4, and a fix under review:

1. **The planner parser picked JSON fragments out of the model's reasoning** instead of the final graph, when a model wrote text before its answer (#14, fix #15).
2. **Speculative execution ran steps before their dependencies and then ran them again** (#35, fix #36). A step whose dependency was ordering-only started while that dependency was still running, even if it then failed; its result was discarded and the step ran a second time. With side-effecting tools this means repeated and out-of-order actions. The fix replaces speculation with dependency-driven scheduling.
3. **Providers ignored the output cap** (#34, fix #39): the Ollama and OpenAI-compatible providers did not pass `max_tokens` to the server.
4. **The optimizer dropped the planner's request for a reasoning pass** (#37, fix #38). With the optimizer on, which is the default, `nr: true` was lost, and the reasoning pass ran only when a keyword heuristic matched the prompt.

Defect 4 matters for interpretation. In A1, SIR's reasoning pass was effectively off for most prompts, so A1 SIR numbers are not valid for any comparison that depends on reasoning, nor as an optimizer ablation. They remain valid for planning success, LLM calls and tokens. Phase A2 runs from branch `research/phase-a2`, which is 0.0.4 plus fixes 1, 2 and 4, plus typed errors and tool argument validation (#32, #33). All A2 runs started after every fix was in place.

Phase A3 runs from branch `research/phase-a3` (201e8b5): the A2 code plus one change, a parser repair for two output shapes that small models produce (#50, fix #51). A plan written as a single step without the list of steps becomes a one-step plan, if it is the only JSON object in the output; integer step ids, dependencies and final step become `"sN"`. Nothing is evaluated and nothing else is repaired. A3 was registered in `NOTES.md`, with its question, hypothesis and metrics, before it started. It does not replace A2: both are reported.

## 4. Results

All intervals are 95% Wilson intervals. Each row of a table is one agent in one phase: 14 tasks, each asked in two phrasings, per seed. Tokens are input plus output, median per run. The code column gives the commit the run used; A1 ran the harness at 1b9e6af with uncommitted local changes, on SIR 0.0.4 (05ebcb2).

### 4.1 Task success without tool faults

| Phase | Code | Agent | Seeds | Success | LLM calls (median) | Tokens (median) |
|---|---|---|---|---|---|---|
| A1 | 05ebcb2, harness 1b9e6af* | react | 3 | 63/84 = 75.0% [64.8, 83.0] | 4 | 2077 |
| A1 | 05ebcb2, harness 1b9e6af* | react-par | 3 | 65/84 = 77.4% [67.4, 85.0] | 3 | 1570.5 |
| A1 | 05ebcb2, harness 1b9e6af* | sir | 1 | 0/28 = 0.0% [0.0, 12.1] | 3 | 1973 |
| A1 | 05ebcb2, harness 1b9e6af* | sir+mem | 1 | 0/28 = 0.0% [0.0, 12.1] | 3 | 1967.5 |
| A2 | 179a8fe | sir | 3 | 0/84 = 0.0% [0.0, 4.4] | 3 | 1976.5 |
| A2 | 179a8fe | sir+mem | 3 | 0/84 = 0.0% [0.0, 4.4] | 3 | 1975.5 |
| A3 | 201e8b5 | sir | 3 | 11/84 = 13.1% [7.5, 21.9] | 2 | 1340 |

\* uncommitted local changes. A1 SIR numbers are affected by defect 4 (section 3.6) and are valid for planning success, calls and tokens only.

SIR's figures in A1 and A2 are the behaviour of the code as it is, and are reported as such. In A2, with the parser fix of #15, most planning outputs are a single step without the `s` list (for example `{"t": "get_weather", "a": {"city": "Lisbon"}}`), some use integers for step ids or the final step, and a few contain no JSON at all. SIR rejects all of them, retries planning, and fails. Memory (`sir+mem`) changes nothing when no plan succeeds: 0/42 on the first phrasing and 0/42 on the paraphrase in A2.

### 4.2 Phase A3: how much of SIR's failure is the shape of the plan

Registered question: how much of SIR's failure in A2 comes from the shape of the plan rather than from planning?

| Metric (A3, sir, 84 runs) | Value |
|---|---|
| Success, A3 against A2 | 11/84 = 13.1% [7.5, 21.9] against 0/84 = 0.0% [0.0, 4.4] |
| Runs with at least one repaired plan | 62/84 = 73.8% [63.5, 82.0]; single step 62, integer ids 3 |
| Success with a repair / without | 11/62 = 17.7% [10.2, 29.0] / 0/22 = 0.0% [0.0, 14.9] |
| single (one tool call) | 11/12 = 91.7% [64.6, 98.5] (A2: 0/12) |
| parallel, chain, fanout, adaptive | 0/18 each = 0.0% [0.0, 17.6] (A2: 0/18 each) |

The repair turns a bare step into a valid one-step plan. That is enough when one call is the whole task, and only then: on every multi-step task the model still writes a single step, and the run ends with an incomplete answer (54 of the 73 failures have no error, only a wrong answer). The other 19 failures are invalid graphs: 7 outputs without JSON, 12 graphs rejected by validation. A3 runs need fewer LLM calls than A2 (median 2 against 3) and fewer tokens (1340 against 1976.5), because a repaired plan no longer triggers planning retries.

The answer to the registered question: the shape of the plan explains all of SIR's failure on single-tool tasks and none of it on multi-step tasks. With qwen2.5:3b, SIR's planner almost never writes a plan of more than one step.

### 4.3 Transient tool failures

Phase A2-faults20 makes 20% of tool calls fail, decided by the seed, on the A2 code. Phase A2-baseline runs the two ReAct agents without faults on the same code, with only the row metadata added (registered in `NOTES.md` before it started). Differences of two proportions use Newcombe's hybrid score interval.

| Phase | Code | Agent | Success | LLM calls (median) | Tokens (median) |
|---|---|---|---|---|---|
| A2-baseline | 4123502 (179a8fe + row metadata) | react | 64/84 = 76.2% [66.1, 84.0] | 4 | 1997 |
| A2-baseline | 4123502 (179a8fe + row metadata) | react-par | 65/84 = 77.4% [67.4, 85.0] | 3 | 1596 |
| A2-faults20 | 179a8fe | react | 49/84 = 58.3% [47.7, 68.3] | 5 | 2481.5 |
| A2-faults20 | 179a8fe | react-par | 49/84 = 58.3% [47.7, 68.3] | 4 | 2299 |
| A2-faults20 | 179a8fe | sir | 0/84 = 0.0% [0.0, 4.4] | 3 | 1981 |

With 20% of tool calls failing, react loses 17.9 points [3.7, 31.1] and react-par 19.0 points [4.9, 32.2]; both intervals exclude 0. The faulted runs also use more LLM calls and tokens (medians in the table). The fault-free figures on the A2 commit agree with A1 (75.0% and 77.4%), which ran from a working tree whose exact state was not recorded.

SIR is not affected because no plan reaches execution. H3, about SIR's recovery from tool failures, cannot be answered with this model, since SIR does not get to execute plans.

### 4.4 Ablations

The SIR ablations (no reasoning pass, no self-healing, no optimizer, layered scheduling) were paused before they started, by decision recorded in `NOTES.md`: with SIR at 0% in A2 they measure nothing, and in A3 all successes are one-step plans, where the optimizer and the scheduler have nothing to do. They will be run only once SIR solves multi-step tasks.

## 5. Limitations

- One small model. Larger models plan better, and the gap between agents may shrink or change sign.
- A synthetic world with 14 tasks. It isolates the control loop well, but it is not a public benchmark. Public benchmarks that fit a plan-once agent (NESTful, BFCL parallel_multiple) are the next step.
- ReAct baselines use prompt-level JSON actions, not the model's native function calling.
- SIR's results here describe a 3B model that rarely writes multi-step plans. They say little about SIR's design with models that do.
- Phases ran from different commits (section 3.6); each table gives the commit. Comparisons across commits are indicative only; the effect of tool faults is measured within one commit (section 4.3).
- Wall time is not reported as a result: other projects used the same machine and Ollama server during the runs.
