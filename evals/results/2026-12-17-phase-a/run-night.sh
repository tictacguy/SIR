#!/bin/sh
# Night of 2026-12-17: Ollama window until 00:29, then METAREASONING.
# Change of plan from run-a1.sh (agreed with the coordinator at 20:47):
# - A1 (old SIR, 0.0.4 parser): SIR stopped at one seed. 0/28 successes,
#   95% Wilson interval [0, 12.1%], so more seeds of the same code add little.
# - A1 baselines react and react-par: all 3 seeds. Old sir+mem: one seed.
# - A2 starts in the same window, on research/phase-a2 (harness + fixes #15
#   parser, #32/#33 errors and argument validation, #36 scheduling), run from
#   its own worktree so the A1 code is not touched.
# Safe to restart: finished runs are skipped. Pauses on battery or while
# <out>.pause exists.
R=$(cd "$(dirname "$0")/../../.." && pwd)
# A2: a worktree of research/phase-a2, outside this checkout
A2=${A2:?set A2 to a worktree of research/phase-a2}
OUT=$R/evals/results/2026-12-17-phase-a
PY=$R/.venv/bin/python
COMMON="--provider ollama --model qwen2.5:3b --timeout 900 --require-ac"

run() { # dir out agents seeds [extra]
  dir=$1; out=$2; agents=$3; seeds=$4; shift 4
  for pass in 1 2; do
    (cd "$dir" && caffeinate -s $PY -m evals.run $COMMON --agents "$agents" --seeds "$seeds" --out "$out" "$@")
  done
}

echo "=== night driver start $(date '+%H:%M:%S') ==="
run "$R"  "$OUT/a1.jsonl" react,react-par 3
run "$R"  "$OUT/a1.jsonl" sir+mem 1
echo "=== A1 done $(date '+%H:%M:%S'), A2 starts ==="
run "$A2" "$OUT/a2.jsonl" sir,sir+mem 3
run "$A2" "$OUT/a2-faults20.jsonl" sir,react,react-par 3 --fault-rate 0.2
run "$A2" "$OUT/a2-ablations.jsonl" sir-no-reasoning,sir-no-healing,sir-no-optimizer,sir-layered 3
echo "=== night driver finished $(date '+%H:%M:%S') ==="
