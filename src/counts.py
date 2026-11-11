"""Counts the resolved (instance, submission) pairs on SWE-bench Verified, the size of the plausible-patch corpus.

An entry records what it resolved in `results/results.json`, or, for the mini-SWE-agent bash-only entries, in
`per_instance_details.json`. An entry with neither has no per-instance result and is left out of the count.
"""

import json
from pathlib import Path

__all__ = ["main", "count_pairs", "resolved_by_submission"]

VERIFIED = Path("data/raw/experiments/evaluation/verified")
OUT = Path("data/derived/counts.json")


def resolved_by_submission(verified: Path) -> dict[str, list[str]]:
    """Each submission's resolved instance ids, from whichever results file it carries."""
    resolved: dict[str, list[str]] = {}
    for entry in sorted(verified.iterdir()):
        results = entry / "results" / "results.json"
        details = entry / "per_instance_details.json"
        if results.exists():
            resolved[entry.name] = json.loads(results.read_text())["resolved"]
        elif details.exists():
            rows = json.loads(details.read_text())
            resolved[entry.name] = [instance for instance, row in rows.items() if row.get("resolved")]
    return resolved


def count_pairs(resolved: dict[str, list[str]]) -> dict[str, object]:
    pairs = sum(len(ids) for ids in resolved.values())
    instances = {instance for ids in resolved.values() for instance in ids}
    per_instance: dict[str, int] = {}
    for ids in resolved.values():
        for instance in ids:
            per_instance[instance] = per_instance.get(instance, 0) + 1
    sizes = sorted(len(ids) for ids in resolved.values())
    return {
        "pairs": pairs,
        "entries": len(resolved),
        "instances": len(instances),
        "instances_resolved_by_at_least_10": sum(1 for n in per_instance.values() if n >= 10),
        "instances_resolved_by_at_least_100": sum(1 for n in per_instance.values() if n >= 100),
        "median_resolved_per_entry": sizes[len(sizes) // 2],
        "resolved_per_submission": {name: len(ids) for name, ids in resolved.items()},
    }


def main() -> None:
    counts = count_pairs(resolved_by_submission(VERIFIED))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(counts, indent=2) + "\n")
    print(f"{counts['pairs']} resolved pairs, {counts['entries']} entries, {counts['instances']} distinct instances")


if __name__ == "__main__":
    main()
