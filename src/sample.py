"""Draw the stratified replication sample and positive controls from the 877 pilot patches.

Allocates repo quotas by largest remainder and samples without replacement from one fixed
seed; executing the developer test suites for the drawn patches lives in ``replicate.py``.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from patches import DATASET, DERIVED

__all__ = [
    "OUT",
    "allocate",
    "main",
    "stratified_sample",
    "wilson",
]

OUT = DERIVED / "sample.parquet"

# Two-sided 95% standard normal critical value for Wilson score intervals.
Z_95 = 1.959964

DEFAULT_SAMPLE_SIZE = 50
DEFAULT_CONTROLS = 5
DEFAULT_SEED = 20260

# Print 0..4 failure intervals at sampling time so expected error bands are visible immediately.
PREVIEW_FAILURE_COUNTS = 5


def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Allocate ``n`` slots across strata by largest remainder, breaking ties by stratum name."""
    total = sum(sizes.values())
    quotas = {stratum: n * size / total for stratum, size in sizes.items()}
    shares = {stratum: math.floor(quota) for stratum, quota in quotas.items()}
    remainders = sorted(sizes, key=lambda stratum: (-(quotas[stratum] - shares[stratum]), stratum))
    leftover = n - sum(shares.values())
    for stratum in remainders[:leftover]:
        shares[stratum] += 1
    return shares


def stratified_sample(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Sample ``n`` rows proportionally by ``repo`` after sorting by ``(submission, instance_id)``."""
    generator = random.Random(seed)
    strata: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(rows, key=lambda item: (item["submission"], item["instance_id"])):
        strata.setdefault(row["repo"], []).append(row)

    shares = allocate({repo: len(members) for repo, members in strata.items()}, n)
    sample: list[dict[str, Any]] = []
    for repo in sorted(strata):
        sample.extend(generator.sample(strata[repo], shares[repo]))
    return sample


def wilson(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Return the Wilson score confidence interval for ``k`` successes in ``n`` trials."""
    proportion = k / n
    z_squared = z * z
    denominator = 1 + z_squared / n
    center = (proportion + z_squared / (2 * n)) / denominator
    half_width = z * math.sqrt(proportion * (1 - proportion) / n + z_squared / (4 * n * n)) / denominator
    return center - half_width, center + half_width


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--n", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--controls", type=int, default=DEFAULT_CONTROLS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    with duckdb.connect() as conn:
        raw_rows = conn.execute(
            f"""
            select l.submission, l.instance_id, d.repo, coalesce(l.patchdiff_difference, 'none'), g.graded
            from '{DERIVED}/patchdiff_labels.parquet' l
            join '{DERIVED}/graded.parquet' g using (submission, instance_id)
            join '{DATASET}' d using (instance_id)
            """
        ).fetchall()

    rows = [
        {
            "submission": submission,
            "instance_id": instance_id,
            "repo": repo,
            "patchdiff": difference,
            "graded": graded,
        }
        for submission, instance_id, repo, difference, graded in raw_rows
    ]

    # Positive controls verify that the runner detects known failures and stay out of the replication rate.
    positives = [row for row in rows if row["patchdiff"] == "functionality" and row["graded"] == "match"]
    ordered_positives = sorted(positives, key=lambda row: (row["submission"], row["instance_id"]))
    controls = random.Random(args.seed).sample(ordered_positives, args.controls)

    control_keys = {(row["submission"], row["instance_id"]) for row in controls}
    sampling_frame = [row for row in rows if (row["submission"], row["instance_id"]) not in control_keys]
    sample = stratified_sample(sampling_frame, args.n, args.seed)

    table = [{**row, "role": "sample"} for row in sample] + [{**row, "role": "control"} for row in controls]
    pq.write_table(pa.Table.from_pylist(table), OUT)

    distinct_instances = len({row["instance_id"] for row in table})
    print(f"{len(sample)} sampled, {len(controls)} controls, {distinct_instances} instances")
    print("by repo", dict(Counter(row["repo"] for row in sample)))
    print("PatchDiff labels in the sample", dict(Counter(row["patchdiff"] for row in sample)))
    print("graded status in the sample", dict(Counter(row["graded"] for row in sample)))
    for failures in range(PREVIEW_FAILURE_COUNTS):
        low, high = wilson(failures, args.n)
        print(f"{failures} of {args.n}: {low:.1%} to {high:.1%}")


if __name__ == "__main__":
    main()
