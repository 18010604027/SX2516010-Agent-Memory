"""Aggregate a no-memory vs with-memory ablation into a compact comparison table.

Usage: python scripts/summarize_ablation.py test_nomem.jsonl test_mem.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def steps_to_first_score(result: dict) -> int | None:
    for step in result.get("steps", []):
        if int(step.get("score", 0) or 0) > 0:
            return int(step.get("step", 0))
    return None


def redundant_repeats(result: dict) -> int:
    counts = Counter(str(s.get("action", "")).strip().lower() for s in result.get("steps", []) if str(s.get("action", "")).strip())
    return sum(c - 1 for c in counts.values() if c > 1)


def summarize(results: list[dict]) -> dict:
    n = len(results)
    scores = [int(r.get("final_score", 0) or 0) for r in results]
    firsts = [s for s in (steps_to_first_score(r) for r in results) if s is not None]
    return {
        "games": n,
        "avg_score": round(sum(scores) / n, 3) if n else 0,
        "total_score": sum(scores),
        "success_rate": round(sum(1 for r in results if r.get("success")) / n, 3) if n else 0,
        "avg_invalid": round(sum(r.get("invalid_actions", 0) for r in results) / n, 3) if n else 0,
        "avg_steps": round(sum(len(r.get("steps", [])) for r in results) / n, 3) if n else 0,
        "avg_redundant_repeats": round(sum(redundant_repeats(r) for r in results) / n, 3) if n else 0,
        "avg_steps_to_first_score": round(sum(firsts) / len(firsts), 3) if firsts else None,
        "avg_memory_hits": round(sum(r.get("memory_hits", 0) for r in results) / n, 3) if n else 0,
    }


def main() -> int:
    nomem = summarize(load(sys.argv[1]))
    mem = summarize(load(sys.argv[2]))
    keys = [
        "games",
        "avg_score",
        "total_score",
        "success_rate",
        "avg_invalid",
        "avg_steps",
        "avg_redundant_repeats",
        "avg_steps_to_first_score",
        "avg_memory_hits",
    ]
    width = max(len(k) for k in keys)
    print(f"{'metric'.ljust(width)} | {'NOMEM':>12} | {'MEM':>12} | {'delta':>12}")
    print("-" * (width + 3 + 14 * 3))
    for k in keys:
        a, b = nomem[k], mem[k]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            delta = round(b - a, 3)
            ds = f"{delta:+.3f}" if isinstance(delta, float) else f"{delta:+d}"
        else:
            ds = ""
        print(f"{k.ljust(width)} | {str(a):>12} | {str(b):>12} | {ds:>12}")
    print("\nNote: higher avg_score/total_score/success_rate is better; "
          "lower avg_invalid/avg_redundant_repeats/avg_steps_to_first_score is better.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
