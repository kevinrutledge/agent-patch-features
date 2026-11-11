"""Measures how many encoder tokens a patch takes, which sets the context the black-box ceiling needs.

The ceiling reads the issue text and then the diff of the files the repo tracks, without the files the patch creates.
Each tokenizer is pinned by its Hub revision, and the limits are each model's position count less the two special
tokens: 510 and 1,022 for a RoBERTa-shaped model, 2,046 and 4,094 for a long-context one.
"""

import json
import statistics

import duckdb
from transformers import AutoTokenizer

from patches import DATASET, DERIVED, tracked_diff

__all__ = ["main", "summarize"]

TOKENIZERS = {
    "jhu-clsp/ettin-encoder-150m": "45d08642849e5c5701b162671ac811b7654bfd9f",
    "microsoft/unixcoder-base": "5604afdc964f6c53782a6813140ade5216b99006",
}
LIMITS = [510, 1022, 2046, 4094]
OUT = DERIVED / "lengths.json"


def summarize(lengths: list[int]) -> dict:
    """The median, the 90th and 95th percentiles by nearest rank, and the share over each limit."""
    ordered = sorted(lengths)

    def rank(p: float) -> int:
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    summary: dict = {"n": len(ordered), "median": statistics.median(ordered), "p90": rank(0.9), "p95": rank(0.95)}
    for limit in LIMITS:
        summary[f"over_{limit}"] = sum(1 for length in ordered if length > limit) / len(ordered)
    return summary


def main() -> None:
    gold = duckdb.execute(f"select patch from '{DATASET}'").fetchall()
    glob = f"{DERIVED}/patches/**/*.parquet"
    agent = duckdb.execute(
        f"""
        select p.patch, d.problem_statement
        from read_parquet('{glob}', hive_partitioning=true) p join '{DATASET}' d using (instance_id)
        """
    ).fetchall()
    sets = {
        "verified_gold": [patch for (patch,) in gold],
        "agent_patches": [patch for patch, _ in agent],
        "issue_then_agent_patch": [f"{issue}\n\n{patch}" for patch, issue in agent],
        "agent_tracked_diff": [tracked_diff(patch) for patch, _ in agent],
        "issue_then_agent_tracked_diff": [f"{issue}\n\n{tracked_diff(patch)}" for patch, issue in agent],
    }
    results: dict = {}
    for name, revision in TOKENIZERS.items():
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        results[name] = {
            label: summarize([len(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts])
            for label, texts in sets.items()
        }
    OUT.write_text(json.dumps({"revisions": TOKENIZERS, "results": results}, indent=2) + "\n")
    for name, by_set in results.items():
        for label, summary in by_set.items():
            shares = " ".join(f">{limit} {summary[f'over_{limit}']:.1%}" for limit in LIMITS)
            print(f"{name:30} {label:24} n {summary['n']} median {summary['median']} p90 {summary['p90']} {shares}")


if __name__ == "__main__":
    main()
