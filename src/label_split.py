"""Counts the replication sample under the label the thesis trains on, beside the runner's raw difference.

The runner flags any developer test that passes under gold and fails under the patch, before PatchDiff's hand
exclusion of coding-convention tests, so its 6 of 50 count convention failures. `src/labels.py` and the paper count
only `functionality` as wrong, and the thesis also drops the positives whose stored patch fails its own graded tests.
This script scores the sample all three ways, and checks whether a rule, every confirmed failing test a code-quality
test, recovers PatchDiff's split without a reader. Each rate carries the Clopper-Pearson interval beside the Wilson
one, the exact interval a reviewer may ask for, and the Wilson width at the sample's rate for larger samples.
"""

import json
import math

import duckdb

from patches import DERIVED
from replicate import OUT as REPLICATION
from replicate import score
from sample import wilson

__all__ = ["main", "clopper_pearson", "convention_only", "coverage", "split"]

OUT = DERIVED / "label_split.json"
CODE_QUALITY = "test_code_quality.py::test_files"


def convention_only(confirmed: list[str]) -> bool:
    """A difference the code-quality check alone shows, the case PatchDiff files under coding conventions."""
    return all(test.endswith(CODE_QUALITY) for test in confirmed)


def binomial_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """The exact interval, each bound the p at which a binomial tail equals alpha / 2, found by bisection."""
    low = 0.0
    high = 1.0
    if k > 0:
        a, b = 0.0, k / n
        for _ in range(100):
            mid = (a + b) / 2
            if 1 - binomial_cdf(k - 1, n, mid) < alpha / 2:
                a = mid
            else:
                b = mid
        low = a
    if k < n:
        a, b = k / n, 1.0
        for _ in range(100):
            mid = (a + b) / 2
            if binomial_cdf(k, n, mid) > alpha / 2:
                a = mid
            else:
                b = mid
        high = b
    return low, high


def coverage(n: int, p: float, interval) -> float:
    """The exact probability that the interval built from a binomial(n, p) count covers p."""
    total = 0.0
    for k in range(n + 1):
        low, high = interval(k, n)
        if low <= p <= high:
            total += math.comb(n, k) * p**k * (1 - p) ** (n - k)
    return total


def coverage_band(n: int, interval) -> dict:
    """Coverage at the paper's rate, and the lowest coverage over rates from 1 to 20 percent."""
    rates = [i / 1000 for i in range(10, 201)]
    values = [coverage(n, rate, interval) for rate in rates]
    lowest = min(range(len(rates)), key=lambda i: values[i])
    return {"at_7.8_percent": coverage(n, 68 / 877, interval), "min_1_to_20_percent": [rates[lowest], values[lowest]]}


def rate(k: int, n: int) -> dict:
    low, high = wilson(k, n)
    exact_low, exact_high = clopper_pearson(k, n)
    return {"k": k, "n": n, "rate": k / n, "wilson_95": [low, high], "clopper_pearson_95": [exact_low, exact_high]}


def split(rows: list[dict], stale: set[tuple[str, str]]) -> dict:
    """The sample's wrong count three ways, and the rule's agreement with PatchDiff's category on every difference."""
    sample = [row for row in rows if row["role"] == "sample"]
    kept = [row for row in sample if (row["submission"], row["instance_id"]) not in stale]
    differences = [row for row in rows if row["wrong"]]
    agree = {"sample": 0, "control": 0}
    disagree = []
    for row in differences:
        rule = "coding_conventions" if convention_only(row["confirmed"]) else "functionality"
        if rule == row["patchdiff"]:
            agree[row["role"]] += 1
        else:
            disagree.append({"instance_id": row["instance_id"], "role": row["role"], "rule": rule})
    return {
        "any_difference": rate(sum(1 for row in sample if row["wrong"]), len(sample)),
        "functionality": rate(
            sum(1 for row in sample if row["wrong"] and row["patchdiff"] == "functionality"), len(sample)
        ),
        "thesis_label": rate(sum(1 for row in kept if row["wrong"] and row["patchdiff"] == "functionality"), len(kept)),
        "stale_in_sample": sorted(
            instance for _, instance in stale & {(r["submission"], r["instance_id"]) for r in sample}
        ),
        "rule_agrees": agree,
        "rule_differences": {
            role: sum(1 for row in differences if row["role"] == role) for role in ("sample", "control")
        },
        "rule_disagrees": disagree,
    }


def main() -> None:
    columns = ["instance_id", "submission", "role", "patchdiff", "patchdiff_failing_tests", "wrong", "confirmed"]
    rows = [
        dict(zip(columns, values, strict=True))
        for values in duckdb.execute(f"select {', '.join(columns)} from '{REPLICATION}'").fetchall()
    ]
    stale = set(
        duckdb.execute(
            f"""
            select r.submission, r.instance_id
            from '{DERIVED}/regrade.parquet' r join '{DERIVED}/patchdiff_labels.parquet' l using (submission, instance_id)
            where l.patchdiff_wrong and not r.resolved
            """
        ).fetchall()
    )
    corpus, positives = duckdb.execute(
        f"select count(*), sum(patchdiff_wrong::int) from '{DERIVED}/patchdiff_labels.parquet'"
    ).fetchall()[0]
    corpus_differences = duckdb.execute(
        f"select count(*) from '{DERIVED}/patchdiff_labels.parquet' where patchdiff_difference is not null"
    ).fetchall()[0][0]
    result = {
        "parity": score(rows),
        **split(rows, stale),
        "corpus_functionality": rate(positives, corpus),
        "corpus_thesis_label": rate(positives - len(stale), corpus - len(stale)),
        "corpus_any_difference": rate(corpus_differences, corpus),
        "coverage_n50": {"wilson": coverage_band(50, wilson), "clopper_pearson": coverage_band(50, clopper_pearson)},
        "wilson_at_8_percent": {n: rate(round(0.08 * n), n)["wilson_95"] for n in (50, 100, 200, 400)},
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
