"""Measure encoder token lengths for gold patches, agent patches, and issue-plus-diff inputs.

Quantifies truncation rates at standard encoder context limits using revision-pinned Hub
tokenizers; model training and evaluation live in ``compare.py``.
"""

from __future__ import annotations

import json
import statistics
from typing import Any

import duckdb

from patches import DATASET, DERIVED, tracked_diff

__all__ = [
    "LIMITS",
    "TOKENIZERS",
    "main",
    "summarize",
]

TOKENIZERS = {
    "jhu-clsp/ettin-encoder-150m": "45d08642849e5c5701b162671ac811b7654bfd9f",
    "microsoft/unixcoder-base": "5604afdc964f6c53782a6813140ade5216b99006",
}
# Each threshold is a model position limit (512, 1024, 2048, 4096) minus two special tokens.
LIMITS = [510, 1022, 2046, 4094]
OUT = DERIVED / "lengths.json"


def nearest_rank(ordered: list[int], quantile: float) -> int:
    """Return the nearest-rank percentile value from an ascending sequence."""
    index = min(len(ordered) - 1, int(quantile * len(ordered)))
    return ordered[index]


def summarize(lengths: list[int]) -> dict[str, Any]:
    """Return count, median, p90, p95, and the fraction of lengths exceeding each context limit."""
    ordered = sorted(lengths)
    summary: dict[str, Any] = {
        "n": len(ordered),
        "median": statistics.median(ordered),
        "p90": nearest_rank(ordered, 0.90),
        "p95": nearest_rank(ordered, 0.95),
    }
    for limit in LIMITS:
        summary[f"over_{limit}"] = sum(1 for length in ordered if length > limit) / len(ordered)
    return summary


def main() -> None:
    patch_glob = f"{DERIVED}/patches/**/*.parquet"
    with duckdb.connect() as conn:
        gold_rows = conn.execute(f"select patch from '{DATASET}'").fetchall()
        agent_rows = conn.execute(
            f"""
            select p.patch, d.problem_statement
            from read_parquet('{patch_glob}', hive_partitioning=true) p
            join '{DATASET}' d using (instance_id)
            """
        ).fetchall()

    text_sets = {
        "verified_gold": [patch for (patch,) in gold_rows],
        "agent_patches": [patch for patch, _ in agent_rows],
        "issue_then_agent_patch": [f"{issue}\n\n{patch}" for patch, issue in agent_rows],
        "agent_tracked_diff": [tracked_diff(patch) for patch, _ in agent_rows],
        "issue_then_agent_tracked_diff": [f"{issue}\n\n{tracked_diff(patch)}" for patch, issue in agent_rows],
    }

    # Import lazily so tests and CPU-only installs without the encoder extra can import summarize.
    from transformers import AutoTokenizer

    results: dict[str, dict[str, dict[str, Any]]] = {}
    for name, revision in TOKENIZERS.items():
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        by_set: dict[str, dict[str, Any]] = {}
        for label, texts in text_sets.items():
            token_counts = [len(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts]
            by_set[label] = summarize(token_counts)
        results[name] = by_set

    OUT.write_text(json.dumps({"revisions": TOKENIZERS, "results": results}, indent=2) + "\n")
    for name, by_set in results.items():
        for label, summary in by_set.items():
            shares = " ".join(f">{limit} {summary[f'over_{limit}']:.1%}" for limit in LIMITS)
            print(f"{name:30} {label:24} n {summary['n']} median {summary['median']} p90 {summary['p90']} {shares}")


if __name__ == "__main__":
    main()
