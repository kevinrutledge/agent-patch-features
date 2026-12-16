"""Compare the replication sample under raw differential, functionality-only, and thesis labels.

Separates coding-convention failures from behavioral failures, excludes stale positives that
fail regrading, checks an automated code-quality rule against PatchDiff's category tags, and
computes Wilson and Clopper-Pearson intervals plus coverage bands; running the test suites
lives in ``replicate.py``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

import duckdb

from patches import DERIVED
from replicate import OUT as REPLICATION
from replicate import score
from sample import wilson

__all__ = [
    "OUT",
    "clopper_pearson",
    "convention_only",
    "coverage",
    "main",
    "split",
]

OUT = DERIVED / "label_split.json"
CODE_QUALITY = "test_code_quality.py::test_files"

# 100 bisection steps narrow the bracket to 2^-100, well below float64 precision.
BISECTION_STEPS = 100

# Coverage sweep spans 1% to 20% in 0.1% increments alongside PatchDiff's published 68/877 rate.
COVERAGE_MIN_PERMILLE = 10
COVERAGE_MAX_PERMILLE = 200
PUBLISHED_RATE = 68 / 877
PILOT_SAMPLE_SIZE = 50

# Reference rate and sample sizes used to illustrate how Wilson interval widths shrink with n.
REFERENCE_RATE = 0.08
WILSON_SAMPLE_SIZES = (50, 100, 200, 400)

IntervalFn = Callable[[int, int], tuple[float, float]]


def convention_only(confirmed: list[str]) -> bool:
    """Return whether every confirmed failing test is SymPy's code-quality lint check."""
    return all(test.endswith(CODE_QUALITY) for test in confirmed)


def binomial_cdf(successes: int, trials: int, probability: float) -> float:
    """Return ``P(X <= successes)`` for ``X ~ Binomial(trials, probability)``."""
    return sum(
        math.comb(trials, count) * (probability**count) * ((1 - probability) ** (trials - count))
        for count in range(successes + 1)
    )


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Return the exact Clopper-Pearson confidence interval for ``k`` successes in ``n`` trials."""
    low = 0.0
    high = 1.0
    half_alpha = alpha / 2

    if k > 0:
        left, right = 0.0, k / n
        for _ in range(BISECTION_STEPS):
            midpoint = (left + right) / 2
            if 1 - binomial_cdf(k - 1, n, midpoint) < half_alpha:
                left = midpoint
            else:
                right = midpoint
        low = left

    if k < n:
        left, right = k / n, 1.0
        for _ in range(BISECTION_STEPS):
            midpoint = (left + right) / 2
            if binomial_cdf(k, n, midpoint) > half_alpha:
                left = midpoint
            else:
                right = midpoint
        high = right

    return low, high


def coverage(n: int, p: float, interval: IntervalFn) -> float:
    """Return exact coverage probability of ``interval`` for ``Binomial(n, p)``."""
    total = 0.0

    for count in range(n + 1):
        low, high = interval(count, n)
        if low <= p <= high:
            total += math.comb(n, count) * (p**count) * ((1 - p) ** (n - count))

    return total


def coverage_band(n: int, interval: IntervalFn) -> dict[str, Any]:
    """Return coverage at PatchDiff's 68/877 rate and the minimum coverage over 1% to 20%."""
    rates = [permille / 1000 for permille in range(COVERAGE_MIN_PERMILLE, COVERAGE_MAX_PERMILLE + 1)]
    values = [coverage(n, rate_value, interval) for rate_value in rates]
    lowest_index = min(range(len(rates)), key=lambda index: values[index])

    return {
        "at_7.8_percent": coverage(n, PUBLISHED_RATE, interval),
        "min_1_to_20_percent": [rates[lowest_index], values[lowest_index]],
    }


def summarize_rate(successes: int, trials: int) -> dict[str, Any]:
    """Return observed rate alongside 95% Wilson and Clopper-Pearson intervals."""
    wilson_low, wilson_high = wilson(successes, trials)
    exact_low, exact_high = clopper_pearson(successes, trials)

    return {
        "k": successes,
        "n": trials,
        "rate": successes / trials,
        "wilson_95": [wilson_low, wilson_high],
        "clopper_pearson_95": [exact_low, exact_high],
    }


def split(rows: list[dict[str, Any]], stale: set[tuple[str, str]]) -> dict[str, Any]:
    """Score the sample under raw, functionality, and thesis labels and audit the convention rule."""
    sample_rows = [row for row in rows if row["role"] == "sample"]
    kept_rows = [row for row in sample_rows if (row["submission"], row["instance_id"]) not in stale]
    differences = [row for row in rows if row["wrong"]]

    rule_agrees = {"sample": 0, "control": 0}
    rule_disagrees: list[dict[str, str]] = []
    for row in differences:
        if convention_only(row["confirmed"]):
            predicted_category = "coding_conventions"
        else:
            predicted_category = "functionality"

        if predicted_category == row["patchdiff"]:
            rule_agrees[row["role"]] += 1
        else:
            rule_disagrees.append(
                {
                    "instance_id": row["instance_id"],
                    "role": row["role"],
                    "rule": predicted_category,
                }
            )

    sample_keys = {(row["submission"], row["instance_id"]) for row in sample_rows}
    stale_in_sample = sorted(instance_id for _, instance_id in stale & sample_keys)

    any_wrong_count = sum(1 for row in sample_rows if row["wrong"])
    functional_wrong_count = sum(1 for row in sample_rows if row["wrong"] and row["patchdiff"] == "functionality")
    thesis_wrong_count = sum(1 for row in kept_rows if row["wrong"] and row["patchdiff"] == "functionality")
    differences_by_role = {role: sum(1 for row in differences if row["role"] == role) for role in ("sample", "control")}

    return {
        "any_difference": summarize_rate(any_wrong_count, len(sample_rows)),
        "functionality": summarize_rate(functional_wrong_count, len(sample_rows)),
        "thesis_label": summarize_rate(thesis_wrong_count, len(kept_rows)),
        "stale_in_sample": stale_in_sample,
        "rule_agrees": rule_agrees,
        "rule_differences": differences_by_role,
        "rule_disagrees": rule_disagrees,
    }


def main() -> None:
    columns = ["instance_id", "submission", "role", "patchdiff", "patchdiff_failing_tests", "wrong", "confirmed"]
    with duckdb.connect() as conn:
        replication_values = conn.execute(f"select {', '.join(columns)} from '{REPLICATION}'").fetchall()
        stale_rows = conn.execute(
            f"""
            select r.submission, r.instance_id
            from '{DERIVED}/regrade.parquet' r
            join '{DERIVED}/patchdiff_labels.parquet' l using (submission, instance_id)
            where l.patchdiff_wrong and not r.resolved
            """
        ).fetchall()
        corpus_total, corpus_positives = conn.execute(
            f"select count(*), sum(patchdiff_wrong::int) from '{DERIVED}/patchdiff_labels.parquet'"
        ).fetchall()[0]
        corpus_differences = conn.execute(
            f"select count(*) from '{DERIVED}/patchdiff_labels.parquet' where patchdiff_difference is not null"
        ).fetchall()[0][0]

    rows = [dict(zip(columns, values, strict=True)) for values in replication_values]
    stale = {(submission, instance_id) for submission, instance_id in stale_rows}

    wilson_widths = {
        sample_size: summarize_rate(round(REFERENCE_RATE * sample_size), sample_size)["wilson_95"]
        for sample_size in WILSON_SAMPLE_SIZES
    }
    result: dict[str, Any] = {
        "parity": score(rows),
        **split(rows, stale),
        "corpus_functionality": summarize_rate(corpus_positives, corpus_total),
        "corpus_thesis_label": summarize_rate(corpus_positives - len(stale), corpus_total - len(stale)),
        "corpus_any_difference": summarize_rate(corpus_differences, corpus_total),
        "coverage_n50": {
            "wilson": coverage_band(PILOT_SAMPLE_SIZE, wilson),
            "clopper_pearson": coverage_band(PILOT_SAMPLE_SIZE, clopper_pearson),
        },
        "wilson_at_8_percent": wilson_widths,
    }

    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
