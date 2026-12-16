"""Project label-farm compute in container-hours and wall days from measured pilot runs.

Prices gold execution once per issue and candidate execution per patch by repository, with
bootstrap confidence intervals across measured instances; executing containers lives in
``fullsuite.py`` and AWS smoke-test orchestration lives in ``smoke.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from patches import DATASET, DERIVED

__all__ = [
    "PARALLEL",
    "RUNS",
    "instance_costs",
    "main",
    "naive_hours",
    "project",
    "side_seconds",
]

RUNS = Path("data/runs")
OUT = DERIVED / "cost.json"
PARALLEL = [4, 32, 128]
BOOTSTRAPS = 2000

# Wall time cannot finish faster than the longest single test file, which is capped at 1 hour.
FILE_TIMEOUT_HOURS = 1.0
SECONDS_PER_HOUR = 3600
HOURS_PER_DAY = 24

# Repositories with at most two measured instances get flagged as thin estimates.
THIN_REPO_MAX_INSTANCES = 2
PERCENTILE_BOUNDS = [2.5, 97.5]

# Target corpus sizes for the Riley sample-size and 1,000-positive labeling scenarios.
RILEY_PATCHES = 8600
POSITIVES_1000_PATCHES = 12800


def side_seconds(records: list[dict[str, Any]]) -> float:
    """Sum measured test-file seconds for one side, skipping records missing an end marker."""
    return float(sum(record["seconds"] for record in records if record["seconds"] is not None))


def instance_costs(runs: Path = RUNS) -> list[dict[str, Any]]:
    """Aggregate measured gold and candidate seconds per instance, folding flaky reruns into their side."""
    costs: list[dict[str, Any]] = []
    instance_dirs = sorted(path for path in runs.iterdir() if (path / "gold" / "records.json").exists())

    for instance_dir in instance_dirs:
        sides: dict[str, float] = {}
        for records_path in instance_dir.glob("*/records.json"):
            side = records_path.parent.name.removesuffix("-reruns")
            elapsed = side_seconds(json.loads(records_path.read_text()))
            sides[side] = sides.get(side, 0.0) + elapsed

        gold_seconds = sides.pop("gold")
        costs.append(
            {
                "instance_id": instance_dir.name,
                "repo": instance_dir.name.split("__")[0],
                "gold": gold_seconds,
                "patches": sorted(sides.values()),
            }
        )

    return costs


def group_by_repo(costs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Index measured instance cost records by repository prefix."""
    by_repo: dict[str, list[dict[str, Any]]] = {}

    for cost in costs:
        by_repo.setdefault(cost["repo"], []).append(cost)

    return by_repo


def draw_totals(
    costs: list[dict[str, Any]],
    issues: dict[str, int],
    patches: dict[str, int],
    seed: int,
) -> np.ndarray:
    """Return ``BOOTSTRAPS`` resampled total container-hour draws stratified by repository."""
    by_repo = group_by_repo(costs)
    generator = np.random.default_rng(seed)
    totals = np.zeros(BOOTSTRAPS)
    all_repos = sorted(set(issues) | set(patches))

    for repo in all_repos:
        measured = by_repo.get(repo, costs)
        golds = np.array([cost["gold"] for cost in measured])
        sides = np.array([side for cost in measured for side in cost["patches"]])
        issue_count = issues.get(repo, 0)
        patch_count = patches.get(repo, 0)

        for draw in range(BOOTSTRAPS):
            gold_indices = generator.integers(0, len(golds), len(golds))
            side_indices = generator.integers(0, len(sides), len(sides))
            gold_mean = golds[gold_indices].mean()
            side_mean = sides[side_indices].mean()
            totals[draw] += issue_count * gold_mean + patch_count * side_mean

    return totals / SECONDS_PER_HOUR


def project(
    costs: list[dict[str, Any]],
    issues: dict[str, int],
    patches: dict[str, int],
    seed: int = 0,
) -> dict[str, Any]:
    """Project container-hours, 95% bootstrap interval, wall days, and thin repos for a workload.

    Repositories absent from ``costs`` fall back to the pooled measured instances, and any
    repository with at most ``THIN_REPO_MAX_INSTANCES`` measured instances is listed in ``thin_repos``.
    """
    by_repo = group_by_repo(costs)
    all_repos = sorted(set(issues) | set(patches))
    hours = 0.0

    for repo in all_repos:
        measured = by_repo.get(repo, costs)
        gold_mean = float(np.mean([cost["gold"] for cost in measured]))
        side_mean = float(np.mean([side for cost in measured for side in cost["patches"]]))
        repo_seconds = issues.get(repo, 0) * gold_mean + patches.get(repo, 0) * side_mean
        hours += repo_seconds / SECONDS_PER_HOUR

    low, high = np.percentile(draw_totals(costs, issues, patches, seed), PERCENTILE_BOUNDS)
    wall_days = {str(workers): max(hours / workers, FILE_TIMEOUT_HOURS) / HOURS_PER_DAY for workers in PARALLEL}
    thin_repos = [repo for repo in all_repos if len(by_repo.get(repo, [])) <= THIN_REPO_MAX_INSTANCES]

    return {
        "container_hours": hours,
        "container_hours_95": [float(low), float(high)],
        "wall_days": wall_days,
        "thin_repos": thin_repos,
    }


def naive_hours(costs: list[dict[str, Any]], patches: int) -> float:
    """Project container-hours by charging every patch the pooled mean of gold plus candidate time."""
    per_patch_hours = [(cost["gold"] + side) / SECONDS_PER_HOUR for cost in costs for side in cost["patches"]]
    return patches * float(np.mean(per_patch_hours))


def scale_mix(mix: dict[str, int], total: int) -> dict[str, int]:
    """Scale per-repository counts proportionally to at least ``total`` using ceiling rounding."""
    total_existing = sum(mix.values())
    return {repo: math.ceil(total * count / total_existing) for repo, count in mix.items()}


def main() -> None:
    costs = instance_costs()
    labels_table = f"'{DERIVED}/patchdiff_labels.parquet'"
    repo_expr = "split_part(instance_id, '__', 1)"

    with duckdb.connect() as conn:
        patch_mix = dict(conn.execute(f"select {repo_expr}, count(*) from {labels_table} group by 1").fetchall())
        corpus_issues = dict(
            conn.execute(f"select {repo_expr}, count(distinct instance_id) from {labels_table} group by 1").fetchall()
        )
        verified_issues = dict(conn.execute(f"select {repo_expr}, count(*) from '{DATASET}' group by 1").fetchall())

    scenarios = {
        "corpus_877": (corpus_issues, patch_mix),
        "riley_8600": (verified_issues, scale_mix(patch_mix, RILEY_PATCHES)),
        "positives_1000_12800": (verified_issues, scale_mix(patch_mix, POSITIVES_1000_PATCHES)),
    }
    result: dict[str, Any] = {
        "measured_instances": len(costs),
        "measured_patch_sides": sum(len(cost["patches"]) for cost in costs),
    }

    for name, (issues, patches) in scenarios.items():
        patch_total = sum(patches.values())
        result[name] = {
            "issues": sum(issues.values()),
            "patches": patch_total,
            **project(costs, issues, patches),
            "naive_container_hours": naive_hours(costs, patch_total),
        }

    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
