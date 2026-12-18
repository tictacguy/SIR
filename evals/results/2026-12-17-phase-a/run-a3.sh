#!/bin/sh
# Phase A3, night of 2026-12-17 (hypothesis and metrics in NOTES.md, fixed
# at 21:40 in commit 88ae30d). Code: research/phase-a3 201e8b5, from its own
# worktree. Starts only once run-night.sh has reached the SIR ablations,
# which are paused through a2-ablations.jsonl.pause, so A3 never runs at the
# same time as another phase. Same command line as A2.
# Safe to restart: finished runs are skipped. Pauses on battery or while
# a3.jsonl.pause exists.
R=$(cd "$(dirname "$0")/../../.." && pwd)
# A3: a worktree of research/phase-a3, outside this checkout
A3=${A3:?set A3 to a worktree of research/phase-a3}
OUT=$R/evals/results/2026-12-17-phase-a
PY=$R/.venv/bin/python
COMMON="--provider ollama --model qwen2.5:3b --timeout 900 --require-ac"

run() { # agents seeds
  for pass in 1 2; do
    (cd "$A3" && caffeinate -s $PY -m evals.run $COMMON --agents "$1" --seeds "$2" --out "$OUT/a3.jsonl")
  done
}

until [ -f "$OUT/a2-ablations.jsonl.meta.json" ] && [ -f "$OUT/a2-ablations.jsonl.pause" ]; do sleep 30; done
echo "=== A3 start $(date '+%H:%M:%S'), code $(cd "$A3" && git rev-parse --short HEAD) ==="
run sir 3
if [ "$(date +%H%M)" -lt 0015 ] || [ "$(date +%H)" -ge 12 ]; then
  echo "=== A3 sir done $(date '+%H:%M:%S'), exploratory sir+mem ==="
  run sir+mem 3
fi
echo "=== A3 finished $(date '+%H:%M:%S') ==="
