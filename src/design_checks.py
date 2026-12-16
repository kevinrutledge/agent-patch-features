"""Check two modeling assumptions: diff-count skewness and Verified post-cutoff task counts.

Measures raw versus ``log1p`` skewness for the diff count columns and counts Verified
tasks created on or after the pilot models' training cutoff; feature extraction and
model training live in ``features.py`` and ``compare.py``.
"""

from __future__ import annotations

import json
from typing import Any

import duckdb

from patches import DATASET, DERIVED

__all__ = [
    "COUNTS",
    "CUTOFF",
    "OUT",
    "main",
    "skewness",
]

OUT = DERIVED / "design_checks.json"

# All three pilot submissions run Claude 3.5 Sonnet, whose training cutoff is April 2024.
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
    """Return the sample skewness (third central moment divided by standard deviation cubed)."""
    count = len(values)
    mean = sum(values) / count
    second_moment = sum((value - mean) ** 2 for value in values) / count
    third_moment = sum((value - mean) ** 3 for value in values) / count
    if second_moment == 0:
        return 0.0
    return third_moment / second_moment**1.5


def main() -> None:
    diff_table = f"{DERIVED}/features_diff.parquet"
    skew_by_column: dict[str, dict[str, float]] = {}

    with duckdb.connect() as conn:
        for column in COUNTS:
            pairs = conn.execute(f"select {column}, ln(1 + {column}) from '{diff_table}'").fetchall()
            raw = [float(raw_value) for raw_value, _ in pairs]
            logged = [float(log_value) for _, log_value in pairs]
            zero_share = sum(1 for value in raw if value == 0) / len(raw)
            skew_by_column[column] = {
                "raw": skewness(raw),
                "log1p": skewness(logged),
                "zero_share": zero_share,
            }

        verified_tasks, verified_after_cutoff, verified_latest = conn.execute(
            f"select count(*), count(*) filter (where created_at >= '{CUTOFF}'), max(created_at) from '{DATASET}'"
        ).fetchall()[0]
        patch_count = conn.execute(f"select count(*) from '{diff_table}'").fetchall()[0][0]

    result: dict[str, Any] = {
        "patches": patch_count,
        "skewness": skew_by_column,
        "raw_skew_over_1": sum(1 for stats in skew_by_column.values() if stats["raw"] > 1),
        "log1p_skew_over_1": sum(1 for stats in skew_by_column.values() if stats["log1p"] > 1),
        "verified_tasks": verified_tasks,
        "verified_after_cutoff": verified_after_cutoff,
        "verified_latest_created_at": verified_latest,
        "cutoff": CUTOFF,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
