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
