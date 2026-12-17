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
