#!/bin/sh
# Phase A1 baseline: qwen2.5:3b (instruct, no thinking mode), local Ollama, no fault injection.
# SIR is the 0.0.4 code (old planner parser); the ReAct baselines use the robust harness parser.
# Safe to restart: finished runs are skipped. Pauses on battery or while a1.jsonl.pause exists.
cd "$(dirname "$0")/../../.." || exit 1
for pass in 1 2 3; do
  caffeinate -s .venv/bin/python -m evals.run --provider ollama --model qwen2.5:3b \
    --agents sir,react,react-par,sir+mem --seeds 3 --timeout 900 --require-ac \
    --out evals/results/2026-12-17-phase-a/a1.jsonl
done
