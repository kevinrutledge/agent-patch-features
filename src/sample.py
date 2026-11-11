"""Draws the replication sample from the 877 patches PatchDiff labeled, stratified by repo in proportion.

Each repo gets its share of the sample by largest remainder, and patches are drawn without replacement inside each
repo from one seeded generator, so the draw reproduces. A positive control of PatchDiff positives is drawn apart and
kept out of the rate, since it checks that the runner finds a known failure, not how often failures happen.
"""

import argparse
import math
import random
from collections import Counter

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from patches import DATASET, DERIVED

__all__ = ["main", "allocate", "stratified_sample", "wilson"]

OUT = DERIVED / "sample.parquet"


def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Each stratum's share of n by largest remainder, ties broken by stratum name."""
    total = sum(sizes.values())
    quotas = {stratum: n * size / total for stratum, size in sizes.items()}
    shares = {stratum: math.floor(quota) for stratum, quota in quotas.items()}
    remainders = sorted(sizes, key=lambda stratum: (-(quotas[stratum] - shares[stratum]), stratum))
    for stratum in remainders[: n - sum(shares.values())]:
        shares[stratum] += 1
    return shares


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """n rows drawn by repo in proportion, rows sorted by (submission, instance_id) before the draw."""
    generator = random.Random(seed)
    strata: dict[str, list[dict]] = {}
    for row in sorted(rows, key=lambda row: (row["submission"], row["instance_id"])):
        strata.setdefault(row["repo"], []).append(row)
    shares = allocate({repo: len(members) for repo, members in strata.items()}, n)
    sample = []
    for repo in sorted(strata):
        sample += generator.sample(strata[repo], shares[repo])
    return sample


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The Wilson score interval for k successes in n trials, 95 percent by default."""
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--controls", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260)
    args = parser.parse_args()

    rows = [
        {"submission": submission, "instance_id": instance_id, "repo": repo, "patchdiff": difference, "graded": graded}
        for submission, instance_id, repo, difference, graded in duckdb.execute(
            f"""
            select l.submission, l.instance_id, d.repo, coalesce(l.patchdiff_difference, 'none'), g.graded
            from '{DERIVED}/patchdiff_labels.parquet' l
            join '{DERIVED}/graded.parquet' g using (submission, instance_id)
            join '{DATASET}' d using (instance_id)
            """
        ).fetchall()
    ]
    positives = [row for row in rows if row["patchdiff"] == "functionality" and row["graded"] == "match"]
    controls = random.Random(args.seed).sample(
        sorted(positives, key=lambda r: (r["submission"], r["instance_id"])), args.controls
    )
    chosen = {(row["submission"], row["instance_id"]) for row in controls}
    frame = [row for row in rows if (row["submission"], row["instance_id"]) not in chosen]
    sample = stratified_sample(frame, args.n, args.seed)
    table = [{**row, "role": "sample"} for row in sample] + [{**row, "role": "control"} for row in controls]
    pq.write_table(pa.Table.from_pylist(table), OUT)
    print(f"{len(sample)} sampled, {len(controls)} controls, {len({r['instance_id'] for r in table})} instances")
    print("by repo", dict(Counter(row["repo"] for row in sample)))
    print("PatchDiff labels in the sample", dict(Counter(row["patchdiff"] for row in sample)))
    print("graded status in the sample", dict(Counter(row["graded"] for row in sample)))
    for k in range(0, 5):
        low, high = wilson(k, args.n)
        print(f"{k} of {args.n}: {low:.1%} to {high:.1%}")


if __name__ == "__main__":
    main()
