"""Count resolved ``(instance, submission)`` pairs on SWE-bench Verified.

Reads local evaluation result files to size the plausible-patch corpus; fetching
patches and validating trajectories live in ``patches.py`` and ``contract.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = [
    "OUT",
    "VERIFIED",
    "count_pairs",
    "main",
    "resolved_by_submission",
]

VERIFIED = Path("data/raw/experiments/evaluation/verified")
OUT = Path("data/derived/counts.json")


def resolved_by_submission(verified: Path) -> dict[str, list[str]]:
    """Return each submission's resolved instance IDs from its local results file.

    Entries without ``results/results.json`` or ``per_instance_details.json`` carry
    no per-instance verdict and are omitted.
    """
    resolved: dict[str, list[str]] = {}
    for entry in sorted(verified.iterdir()):
        results_path = entry / "results" / "results.json"
        details_path = entry / "per_instance_details.json"
        if results_path.exists():
            resolved[entry.name] = json.loads(results_path.read_text())["resolved"]
        elif details_path.exists():
            # Mini-SWE-agent bash-only submissions record per-instance outcomes in a flat map.
            rows = json.loads(details_path.read_text())
            resolved[entry.name] = [instance for instance, row in rows.items() if row.get("resolved")]
    return resolved


def count_pairs(resolved: dict[str, list[str]]) -> dict[str, Any]:
    """Summarize total resolved pairs, instance coverage, and per-submission counts."""
    pairs = sum(len(instance_ids) for instance_ids in resolved.values())
    per_instance: dict[str, int] = {}
    for instance_ids in resolved.values():
        for instance_id in instance_ids:
            per_instance[instance_id] = per_instance.get(instance_id, 0) + 1

    submission_sizes = sorted(len(instance_ids) for instance_ids in resolved.values())
    return {
        "pairs": pairs,
        "entries": len(resolved),
        "instances": len(per_instance),
        "instances_resolved_by_at_least_10": sum(1 for count in per_instance.values() if count >= 10),
        "instances_resolved_by_at_least_100": sum(1 for count in per_instance.values() if count >= 100),
        "median_resolved_per_entry": submission_sizes[len(submission_sizes) // 2],
        "resolved_per_submission": {name: len(instance_ids) for name, instance_ids in resolved.items()},
    }


def main() -> None:
    counts = count_pairs(resolved_by_submission(VERIFIED))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(counts, indent=2) + "\n")
    print(f"{counts['pairs']} resolved pairs, {counts['entries']} entries, {counts['instances']} distinct instances")


if __name__ == "__main__":
    main()
