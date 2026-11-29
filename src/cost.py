"""Projects the compute a label farm needs, in container-hours and wall days, from the pilot's measured runs.

Gold runs once per issue and every patch then needs its own candidate run, so cost is charged per issue for gold and per
patch for the candidate. Cost per repository comes from the measured instances of that repository, because a Django
side runs in minutes and a SymPy side in hours, and one average for every patch would misprice any corpus whose
repository mix differs from the pilot's. The run records live under the gitignored `data/runs`, so the projection
reproduces on the machine that ran the pilot.
"""

import json
import math
from pathlib import Path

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
FILE_TIMEOUT_HOURS = 1.0


def side_seconds(records: list[dict]) -> float:
    """Test-file seconds a side spent, leaving out a file whose log has no end marker."""
    return float(sum(record["seconds"] for record in records if record["seconds"] is not None))


def instance_costs(runs: Path = RUNS) -> list[dict]:
    """Each measured instance's gold seconds and each patch's candidate seconds, with every rerun side folded into the
    side it reruns."""
    costs = []
    for instance in sorted(path for path in runs.iterdir() if (path / "gold" / "records.json").exists()):
        sides: dict[str, float] = {}
        for records in instance.glob("*/records.json"):
            side = records.parent.name.removesuffix("-reruns")
            sides[side] = sides.get(side, 0.0) + side_seconds(json.loads(records.read_text()))
        gold = sides.pop("gold")
        costs.append({"instance_id": instance.name, "repo": instance.name.split("__")[0], "gold": gold,
                      "patches": sorted(sides.values())})  # fmt: skip
    return costs


def draw_totals(costs: list[dict], issues: dict[str, int], patches: dict[str, int], seed: int) -> np.ndarray:
    by_repo: dict[str, list[dict]] = {}
    for cost in costs:
        by_repo.setdefault(cost["repo"], []).append(cost)
    generator = np.random.default_rng(seed)
    totals = np.zeros(BOOTSTRAPS)
    for repo in sorted(set(issues) | set(patches)):
        measured = by_repo.get(repo, costs)
        golds = np.array([cost["gold"] for cost in measured])
        sides = np.array([side for cost in measured for side in cost["patches"]])
        for draw in range(BOOTSTRAPS):
            gold_mean = golds[generator.integers(0, len(golds), len(golds))].mean()
            side_mean = sides[generator.integers(0, len(sides), len(sides))].mean()
            totals[draw] += issues.get(repo, 0) * gold_mean + patches.get(repo, 0) * side_mean
    return totals / 3600


def project(costs: list[dict], issues: dict[str, int], patches: dict[str, int], seed: int = 0) -> dict:
    """Container-hours for gold on `issues` and candidates on `patches`, by repository, with a 95% interval from
    resampling each repository's measured instances. A repository with no measured instance draws from all of them,
    and one with two or fewer is listed as thin. Wall days never fall below the one-hour file timeout, the longest a
    single file runs."""
    by_repo: dict[str, list[dict]] = {}
    for cost in costs:
        by_repo.setdefault(cost["repo"], []).append(cost)
    hours = 0.0
    for repo in sorted(set(issues) | set(patches)):
        measured = by_repo.get(repo, costs)
        gold_mean = float(np.mean([cost["gold"] for cost in measured]))
        side_mean = float(np.mean([side for cost in measured for side in cost["patches"]]))
        hours += (issues.get(repo, 0) * gold_mean + patches.get(repo, 0) * side_mean) / 3600
    low, high = np.percentile(draw_totals(costs, issues, patches, seed), [2.5, 97.5])
    return {
        "container_hours": hours,
        "container_hours_95": [float(low), float(high)],
        "wall_days": {str(parallel): max(hours / parallel, FILE_TIMEOUT_HOURS) / 24 for parallel in PARALLEL},
        "thin_repos": sorted(repo for repo in set(issues) | set(patches) if len(by_repo.get(repo, [])) <= 2),
    }


def naive_hours(costs: list[dict], patches: int) -> float:
    """The single-average projection the per-repository one replaces, charging every patch the mean of its own
    instance's gold plus its candidate."""
    per_patch = [(cost["gold"] + side) / 3600 for cost in costs for side in cost["patches"]]
    return patches * float(np.mean(per_patch))


def scale(mix: dict[str, int], total: int) -> dict[str, int]:
    count = sum(mix.values())
    return {repo: math.ceil(total * n / count) for repo, n in mix.items()}


def main() -> None:
    costs = instance_costs()
    labels = f"'{DERIVED}/patchdiff_labels.parquet'"
    repo = "split_part(instance_id, '__', 1)"
    patch_mix = dict(duckdb.execute(f"select {repo}, count(*) from {labels} group by 1").fetchall())
    corpus_issues = dict(
        duckdb.execute(f"select {repo}, count(distinct instance_id) from {labels} group by 1").fetchall()
    )
    verified_issues = dict(duckdb.execute(f"select {repo}, count(*) from '{DATASET}' group by 1").fetchall())
    scenarios = {
        "corpus_877": (corpus_issues, patch_mix),
        "riley_8600": (verified_issues, scale(patch_mix, 8600)),
        "positives_1000_12800": (verified_issues, scale(patch_mix, 12800)),
    }
    result: dict = {"measured_instances": len(costs), "measured_patch_sides": sum(len(c["patches"]) for c in costs)}
    for name, (issues, patches) in scenarios.items():
        result[name] = {
            "issues": sum(issues.values()),
            "patches": sum(patches.values()),
            **project(costs, issues, patches),
            "naive_container_hours": naive_hours(costs, sum(patches.values())),
        }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
