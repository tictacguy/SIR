"""Aggregate a results JSONL file into per-agent tables.

Success rates come with 95% Wilson intervals. Cost metrics are reported as the
mean over runs and the standard deviation across seeds (of per-seed means), so
the spread reflects run-to-run variance rather than task mix.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _seed_sd(rows, key) -> float:
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r[key])
    means = [st.mean(v) for v in by_seed.values()]
    return st.stdev(means) if len(means) > 1 else 0.0


def table(rows: list[dict], group_keys: tuple[str, ...]) -> str:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in group_keys)].append(r)
    head = list(group_keys) + ["n", "success", "95% CI", "LLM calls", "tokens", "wall s", "errors"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key in sorted(groups):
        g = groups[key]
        n, k = len(g), sum(r["success"] for r in g)
        lo, hi = wilson(k, n)
        for r in g:
            r["tokens"] = r["input_tokens"] + r["output_tokens"]
        cells = list(key) + [
            str(n), f"{k / n:.0%}", f"{lo:.0%}-{hi:.0%}",
            f"{st.mean(r['llm_calls'] for r in g):.2f} ± {_seed_sd(g, 'llm_calls'):.2f}",
            f"{st.mean(r['tokens'] for r in g):.0f} ± {_seed_sd(g, 'tokens'):.0f}",
            f"{st.mean(r['wall_s'] for r in g):.2f} ± {_seed_sd(g, 'wall_s'):.2f}",
            str(sum(1 for r in g if r["error"])),
        ]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path, nargs="+")
    ap.add_argument("--by", default="agent", help="comma-separated grouping keys, e.g. agent,category")
    args = ap.parse_args(argv)
    rows = [json.loads(line) for p in args.results for line in p.read_text().splitlines() if line.strip()]
    print(table(rows, tuple(args.by.split(","))))


if __name__ == "__main__":
    main()
