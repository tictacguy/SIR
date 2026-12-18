# Phase A, night of 2026-12-17: run log

- 20:13 qwen2.5:3b download started (qwen3:4b dropped: inline reasoning of 1.3k to 5.5k tokens per call even with thinking off).
- 20:29 A1 started (run-a1.sh): agents sir, react, react-par, sir+mem; 3 seeds; SIR at 05ebcb2 (0.0.4 parser).
- 20:35 a runaway generation (over 5,400 tokens, endless repetition) blocked a call until the request timeout. Runner stopped, `num_predict = max_tokens` added to the Ollama runner (commit 6b6e35d), restarted at 20:36 from the 10 finished runs. None of them came close to the cap (at most about 90 output tokens), so they are kept.
- 20:47 change of plan, agreed with the coordinator to fit the Ollama window (until 00:29):
  - old SIR stopped at seed 0: 0/28 successes, 95% Wilson interval [0, 12.1%];
  - react and react-par run on all 3 seeds; old sir+mem on seed 0;
  - A2 starts in the same window from branch research/phase-a2 (worktree outside the repo), which adds the parser fix (#15), typed errors and argument validation (#32, #33) and dependency-driven scheduling (#36). Outputs: a2.jsonl (sir, sir+mem), a2-faults20.jsonl (sir, react, react-par at 20% injected tool faults), a2-ablations.jsonl (no reasoning, no healing, no optimizer, layered scheduling).
  - Driver: run-night.sh. All outputs pause at 00:29 through `<out>.pause`.
- 20:55 found that the optimizer dropped the planner's `nr` flag (#37, fix in PR #38): with the optimizer on, SIR's reasoning pass ran only when the keyword heuristic matched. A1 SIR runs (05ebcb2) have this bug. The fix is merged into research/phase-a2 (179a8fe) before any A2 run started, so all A2 SIR runs have it. In A2 the `sir` vs `sir-no-optimizer` ablation therefore measures the optimizer passes alone.
- about 21:00, consequence of #37 for A1, agreed with the coordinator: A1 SIR results (sir, sir+mem) are not valid for any comparison that depends on the reasoning pass, nor for an optimizer ablation (A1 has no sir-no-optimizer run). They remain usable for planning success (valid graph or not), call counts and token use. The optimizer ablation is measured in A2, with the fix.
- 21:28 A1 done, A2 started (sir, sir+mem, 3 seeds).
- 21:31 A2 interim: sir 0/28 on seed 0, with the parser fix of #15. Most planning outputs are a single step without the `s` list (`{"t": "get_weather", "a": {"city": "Lisbon"}}`); some use integers for step ids or `fs`; 7 had no JSON. A2 keeps running unchanged and is reported as it comes out: it is the behaviour of the current code.
- 21:37 the SIR ablations (a2-ablations.jsonl) are paused through their pause file and replaced in this window by phase A3, agreed with the coordinator: with SIR at 0%, ablations measure nothing. The 20% fault runs (a2-faults20.jsonl) go ahead as planned.

## Phase A3, fixed before it started (21:40)

Question: how much of SIR's failure in A2 comes from the shape of the plan rather than from planning?

Change under test, and only this: the parser repair of issue #50 / PR #51. A plan written as a single step without the `s` list becomes a plan of one step (only when it is the one JSON object in the output); integer step ids, dependencies and `fs` become `"sN"`. Nothing is evaluated and nothing else is repaired.

Code: branch research/phase-a3, commit 201e8b5 (worktree outside the repo) = research/phase-a2 179a8fe (the A2 code) + the repair in sir/graph.py from 5661dfe + sir/log.py from #44 (logging only, needed for the `plan.repaired` event) + the harness field `plan_repairs`. 82 tests pass on it.

Run: agent `sir`, seeds 0-2, all 28 tasks (84 runs), same model, options and command line as A2 (`--provider ollama --model qwen2.5:3b --timeout 900 --require-ac`), output a3.jsonl. It starts after the a2-faults20 runs, never at the same time as another run. If time is left before 00:15, `sir+mem` on the same seeds, as an exploratory addition. Pauses as for the other phases: pause file at 00:26, model unloaded at 00:29, and a pause if free disk drops below 3 GB.

Hypothesis: a large part of A2's SIR failures are format failures, so the repair alone raises SIR's success on the same tasks and seeds. No threshold was set in advance; the difference is reported with 95% Wilson intervals.

Metrics:
1. Primary: share of tasks solved by `sir` in A3, against `sir` in A2 (same tasks, seeds and model).
2. Share of runs in which the parser repaired at least one plan, by kind of repair (`plan_repairs` in each row; a run counts once even if several attempts were repaired).
3. Success reported separately for runs with and without a repair, and by task category. A repaired bare step is a one-step plan, so multi-step tasks are expected to gain less.
4. LLM calls, tokens and wall time per run, as in the other phases.

Reporting: A2 (current behaviour, 0% so far) and A3 (with the repair) both appear in the paper, labelled as such. A3 does not replace A2.

## Log after the A3 pre-registration

- 22:19 free disk dropped below 3 GB (2.5 GiB), because swap was growing on the same volume, not because of the runs (results folder: 504 KB). The guards paused every run through its pause file: a2-faults20 stopped at 159 rows, and one task already in flight finished after the pause (row 160, written by about 22:20). A3 had not started. qwen2.5:3b was unloaded at 22:20.
- 22:21-22:22 another project ran 16 jobs on the shared Ollama server with llama3.2:1b by mistake. No row of any phase was produced in that window: a2-faults20 was paused, and A3 had not started yet.
- 22:22 with free disk back at 11 GiB, the coordinator allowed A3 alone, with the disk guard raised from 3 to 5 GiB; a2-faults20 and the ablations stay paused. run-a3.sh waited for the driver to reach the ablations, which could not happen while the driver was paused in a2-faults20, so it was stopped before it ran anything. A3 was started by hand at 22:22:26 with the run-a3.sh command line, unchanged, from the same worktree at 201e8b5 (header line in a3.log). Only `sir` on seeds 0-2; the exploratory `sir+mem` is not run. First A3 task at about 22:23:30, after the pause file was removed at 22:22:34.
- From the start of A3 until it expired, llama3.2:1b stayed resident in Ollama next to qwen2.5:3b, idle (no process was using it, checked by the coordinator). It used memory but no compute. Success rates are not affected. For time metrics, rows written while it was resident are compared with the rows after it was unloaded, and left out if they differ.
- 22:28:55 llama3.2:1b expired and was unloaded. a3.jsonl had 50 rows at that moment: rows 1-50 ran while the 1b model was resident and idle, rows from 51 on ran with qwen2.5:3b alone. Both groups are compared for time metrics as described above.
- 22:33:44 A3 finished: 84 rows (sir, seeds 0-2, 28 tasks each). qwen2.5:3b unloaded at 22:34. a2-faults20 (160 of its rows) and the ablations stay paused.

## Phase A3 results (22:40)

Same tasks, seeds and model as A2; 95% Wilson intervals.

1. Primary metric. A2 `sir`: 0/84 = 0.0% [0.0, 4.4] (0/28 on each seed). A3 `sir`: 11/84 = 13.1% [7.5, 21.9] (seed 0 4/28, seed 1 4/28, seed 2 3/28). The interval excludes 0.
2. Repairs. At least one plan was repaired in 62/84 runs = 73.8% [63.5, 82.0]: `bare_step` in 62 runs, `numeric_ids` in 3.
3. Success with a repair: 11/62 = 17.7% [10.2, 29.0]. Without a repair: 0/22 = 0.0% [0.0, 14.9]. By category: single 11/12 = 91.7% [64.6, 98.5] (A2: 0/12); parallel, chain, fanout and adaptive 0/18 each = 0.0% [0.0, 17.6] (A2: 0/18 each). Every success is a single-tool task: the repair turns a bare step into a valid one-step plan, which is enough only when one step is the whole task. On multi-step tasks the model still writes one step, so the run ends with an incomplete answer (54 of the 73 failures have no error, only a wrong answer). The other 19 failures are invalid graphs: 7 outputs without JSON, 12 graphs rejected by validation.
4. Cost, medians per run, A2 vs A3: LLM calls 3 vs 2, tokens 1976.5 vs 1340, wall time 5.36 s vs 4.0 s. A3 spends fewer calls because a repaired plan no longer triggers planning retries.

Time metrics and the resident 1b model: rows 1-50 (1b resident) vs rows 51-84 (alone): median wall time 3.91 s vs 4.32 s, median LLM time per call 1.053 s vs 1.13 s; paired by task, the median ratio alone/with-1b of LLM time per call is 0.91, with a range of 0.13 to 8.97 (14 tasks). The two groups do not differ in a consistent direction: the variation follows output length, not the resident model. Time figures are given on all 84 rows, with the rows 51-84 figures as a check.

Reading: the shape of the plan explains part of A2's failure, all of it on single-tool tasks. It does not explain the failure on multi-step tasks: with qwen2.5:3b, SIR's planner almost never produces a multi-step plan. A2 and A3 are both reported, labelled.
- 22:45 harness change for later phases, at the coordinator's request: each row now carries `started_at` and `finished_at` (UTC, ISO 8601) and `ollama_loaded`, the models resident in Ollama when the run started (None if the server cannot be asked). Runs that share the server with another model then show up in the data. A1, A2, A3 and the rest of a2-faults20 run from their own commits and do not have these fields.
- 23:53 a2-faults20 resumed, with the maintainer's approval, from row 160. Guard at 5 GiB, pause at 00:26, nothing else running.
- 00:10 a2-faults20 complete: 252 rows (sir, react, react-par; seeds 0-2; both phrasings). The driver reached the ablations, which stay paused (a2-ablations.jsonl is empty). qwen2.5:3b unloaded at 00:11.

## a2-faults20 results (00:15, 2026-12-18)

20% of tool calls fail, injected by the harness. 95% Wilson intervals, all 84 rows per agent.

- sir: 0/84 = 0.0% [0.0, 4.4], as without faults in A2 (0/84). With no plan getting through, the faults have nothing to act on.
- react: 49/84 = 58.3% [47.7, 68.3]; without faults (A1) 63/84 = 75.0% [64.8, 83.0].
- react-par: 49/84 = 58.3% [47.7, 68.3]; without faults (A1) 65/84 = 77.4% [67.4, 85.0].
- Injected faults per run, mean over the first phrasing: react 1.05, react-par 1.29. Single-tool tasks drop from 12/12 to 8/12 for both ReAct agents (cause not yet analysed).
- Caveat on the react comparison: the fault-free figures come from A1 (harness at 1b9e6af with local changes), the faulted ones from A2 (179a8fe). The harness differs in the ablation table and in an output cap of 4096 tokens per LLM call added in A2; the ReAct agent code is the same. A2 ran no fault-free ReAct runs. The intervals overlap, so the drop is a direction, not a measured size.

## Phase A2-baseline, fixed before it started (2026-12-18 10:30)

Question: how much do the ReAct agents lose under 20% injected tool faults, measured on one harness commit?

Why: the fault-free ReAct figures come from A1 (harness 1b9e6af with local changes) and the faulted ones from A2 (179a8fe, with an output cap of 4096 tokens per call). Until this run, the A1/A2 difference is reported as indicative only.

Code: branch research/phase-a2-baseline, commit 4123502 = research/phase-a2 179a8fe + the row metadata of 18d558d (`started_at`, `finished_at`, `ollama_loaded`). Agents, prompts, SIR and the output cap are those of A2.

Run: agents `react` and `react-par`, seeds 0-2, all 28 tasks, both phrasings (84 rows per agent), fault rate 0, same command line as A2 (`--provider ollama --model qwen2.5:3b --timeout 900 --require-ac`), output a2-baseline.jsonl. Pause through a2-baseline.jsonl.pause, set by a guard when free disk drops below 5 GB. Nothing else uses Ollama during the run; every row records the models resident in Ollama. Builds of another project may run on the machine at the same time: time figures are indicative only.

Metric: success of each agent without faults (this run) against a2-faults20 (same commit apart from row metadata, same tasks and seeds), with 95% Wilson intervals and the difference per category. Secondary: LLM calls and tokens per run. No threshold set in advance.
- Correction (2026-12-18 10:35): two earlier entries say that the output cap of 4096 tokens was added in A2 (the a2-faults20 caveat, and the "Why" of the A2-baseline pre-registration). That is wrong: the cap was committed during A1 (6b6e35d, entry at 20:35) and A1 ran with it from the restart at 20:36; the 10 runs before stayed far below it. The difference between A1 and A2 for ReAct is that A1 ran from a working tree whose exact state was not recorded (start commit 1b9e6af with local changes), while A2 ran from 179a8fe. The ReAct agent code is the same. The A2-baseline design is unchanged: it removes that uncertainty. Also, the A2-baseline heading says 10:30; the pre-registration was committed at 10:20:36 (1d5fd6e), and the run started at 10:20:45.
- 11:02:42 A2-baseline finished: 168 rows (react and react-par, 84 each). One server error ("token repeat limit") on the first pass, repeated on the second pass as the protocol says. `ollama_loaded` is `["qwen2.5:3b"]` on 167 rows and empty on the first one (model not loaded yet): no other model was resident during the run. Builds of another project may have run on the machine; time figures are not used. qwen2.5:3b unloaded at 11:04.

## A2-baseline results (11:10, 2026-12-18)

Same commit apart from row metadata (4123502 against 179a8fe), same tasks, seeds and model as a2-faults20. 95% Wilson intervals; the interval of the difference uses Newcombe's hybrid score method.

| Agent | No faults (A2-baseline) | 20% tool faults (a2-faults20) | Difference |
|---|---|---|---|
| react | 64/84 = 76.2% [66.1, 84.0] | 49/84 = 58.3% [47.7, 68.3] | 17.9 points [3.7, 31.1] |
| react-par | 65/84 = 77.4% [67.4, 85.0] | 49/84 = 58.3% [47.7, 68.3] | 19.0 points [4.9, 32.2] |

By category, no faults against faults. react: single 12/12 vs 8/12, parallel 14/18 vs 10/18, chain 14/18 vs 14/18, fanout 11/18 vs 8/18, adaptive 13/18 vs 9/18. react-par: single 12/12 vs 8/12, parallel 14/18 vs 12/18, chain 13/18 vs 11/18, fanout 16/18 vs 9/18, adaptive 10/18 vs 9/18.

Medians per run without faults: react 4 LLM calls and 1997 tokens, react-par 3 calls and 1596 tokens.

Reading: on one commit, 20% transient tool faults cost both ReAct agents between about 4 and 32 points of success; the intervals of the difference exclude 0. The fault-free figures match A1 (react 63/84, react-par 65/84), so the A1 numbers were not distorted by the unrecorded working tree.

## Paths made relative (2026-12-18)

The `.meta.json` files recorded `out` and `pause_file` as absolute paths of the machine that ran them. They now hold the same paths relative to the repository root; no other field changed. `run-night.sh` and `run-a3.sh` now find the repository from their own location and take the phase worktree from the `A2` or `A3` environment variable, instead of fixed local paths. From now on `evals/run.py` writes repository-relative paths.
