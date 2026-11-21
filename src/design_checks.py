"""Measures two facts the model design leans on: how skewed the diff counts are, and how many Verified tasks postdate
the agents' training cutoff.

The logistic regression takes `log1p` of each count before it z-scores it, and the post-cutoff split needs tasks
created after every model's cutoff. The three pilot agents all run Claude 3.5 Sonnet, whose training data runs to
April 2024 by Anthropic's own list, so the first post-cutoff day is 2024-05-01.
"""

import json

import duckdb

from patches import DATASET, DERIVED

__all__ = ["main", "skewness"]

OUT = DERIVED / "design_checks.json"
CUTOFF = "2024-05-01"
COUNTS = [
    "ns",
    "nd",
    "nf",
    "la",
    "ld",
    "hunks",
    "span_max",
    "files_deleted",
    "test_files",
    "test_lines",
    "created_files",
    "created_lines",
    "created_at_root",
    "created_build_output",
    "created_reproduce",
    "created_test_files",
]


def skewness(values: list[float]) -> float:
    """The sample skewness, the third central moment over the cubed standard deviation."""
    n = len(values)
    mean = sum(values) / n
    second = sum((value - mean) ** 2 for value in values) / n
    third = sum((value - mean) ** 3 for value in values) / n
    if second == 0:
        return 0.0
    return third / second**1.5


def main() -> None:
    skew = {}
    for column in COUNTS:
        raw = [
            float(value)
            for (value,) in duckdb.execute(f"select {column} from '{DERIVED}/features_diff.parquet'").fetchall()
        ]
        logged = [
            float(value)
            for (value,) in duckdb.execute(f"select ln(1 + {column}) from '{DERIVED}/features_diff.parquet'").fetchall()
        ]
        zeros = sum(1 for value in raw if value == 0) / len(raw)
        skew[column] = {"raw": skewness(raw), "log1p": skewness(logged), "zero_share": zeros}
    tasks, after, latest = duckdb.execute(
        f"select count(*), count(*) filter (where created_at >= '{CUTOFF}'), max(created_at) from '{DATASET}'"
    ).fetchall()[0]
    result = {
        "patches": duckdb.execute(f"select count(*) from '{DERIVED}/features_diff.parquet'").fetchall()[0][0],
        "skewness": skew,
        "raw_skew_over_1": sum(1 for value in skew.values() if value["raw"] > 1),
        "log1p_skew_over_1": sum(1 for value in skew.values() if value["log1p"] > 1),
        "verified_tasks": tasks,
        "verified_after_cutoff": after,
        "verified_latest_created_at": latest,
        "cutoff": CUTOFF,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
