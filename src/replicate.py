"""Label the replication sample with the full-suite runner and score agreement with PatchDiff.

Pulls each instance's Docker image once for ``linux/amd64``, runs ``fullsuite.label_instance``,
removes the image afterward so disk stays bounded, and writes ``replication.parquet``; drawing
the sample lives in ``sample.py`` and decomposing convention versus functionality labels lives
in ``label_split.py``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import traceback
from collections import Counter
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from fullsuite import RUNS, label_instance, load_row
from patches import DERIVED
from sample import OUT as SAMPLE
from sample import wilson

__all__ = [
    "OUT",
    "main",
    "score",
]

ERRORS = RUNS / "errors.json"
OUT = DERIVED / "replication.parquet"

# Default shard and worker counts balance local Docker memory against per-instance wall time.
DEFAULT_SHARDS = 8
DEFAULT_PARALLEL = 4


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute patch-level and test-level agreement with PatchDiff, sample rate, and control recall."""
    sample_rows = [row for row in rows if row["role"] == "sample"]
    agree = sum(1 for row in sample_rows if row["wrong"] == (row["patchdiff"] != "none"))
    both_wrong = [row for row in rows if row["wrong"] and row["patchdiff"] != "none"]
    same_tests = sum(1 for row in both_wrong if sorted(row["confirmed"]) == sorted(row["patchdiff_failing_tests"]))
    wrong_count = sum(1 for row in sample_rows if row["wrong"])
    low, high = wilson(wrong_count, len(sample_rows))
    controls = [row for row in rows if row["role"] == "control"]

    return {
        "sample": len(sample_rows),
        "agree": agree,
        "crosstab": dict(Counter(f"ours {row['wrong']}, patchdiff {row['patchdiff']}" for row in sample_rows)),
        "both_wrong": len(both_wrong),
        "same_failing_tests": same_tests,
        "wrong": wrong_count,
        "rate_interval": [low, high],
        "controls_found": sum(1 for row in controls if row["wrong"]),
        "controls": len(controls),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--shards", type=int, default=DEFAULT_SHARDS)
    parser.add_argument("--parallel", type=int, default=DEFAULT_PARALLEL)
    parser.add_argument("--defer", action="append", default=[], help="run these instances after the rest")
    args = parser.parse_args()

    with duckdb.connect() as conn:
        sampled = conn.execute(
            f"""
            select s.instance_id, s.submission, s.role, s.patchdiff, l.patchdiff_failing_tests
            from '{SAMPLE}' s
            join '{DERIVED}/patchdiff_labels.parquet' l using (submission, instance_id)
            order by s.instance_id, s.submission
            """
        ).fetchall()

    by_instance: dict[str, list[str]] = {}
    for instance_id, submission, *_ in sampled:
        by_instance.setdefault(instance_id, []).append(submission)

    errors: dict[str, str] = json.loads(ERRORS.read_text()) if ERRORS.exists() else {}
    # Pylint's ``tests/functional`` directory contains lint fixtures that can run to the 3,600 s timeout,
    # so ``--defer`` lets slow instances run after the rest of the sample finishes.
    ordered_instances = sorted(by_instance, key=lambda instance_id: instance_id in args.defer)

    for instance_id in ordered_instances:
        submissions = by_instance[instance_id]
        if all((RUNS / instance_id / f"label-{submission}.json").exists() for submission in submissions):
            continue

        image = load_row(instance_id)["image"]
        tag = f"sweb-eval/{instance_id}:pilot"
        try:
            subprocess.run(["docker", "pull", "--quiet", "--platform", "linux/amd64", image], check=True)
            subprocess.run(["docker", "tag", image, tag], check=True)
            label_instance(instance_id, submissions, args.shards, args.parallel, "docker")
            errors.pop(instance_id, None)
        except Exception:  # noqa: BLE001 - isolate per-instance runner failures so the rest of the sample finishes
            errors[instance_id] = traceback.format_exc()
        finally:
            subprocess.run(["docker", "rmi", tag, image], check=False, capture_output=True)

        ERRORS.parent.mkdir(parents=True, exist_ok=True)
        ERRORS.write_text(json.dumps(errors, indent=2) + "\n")
        status = "error" if instance_id in errors else "labeled"
        print(f"{instance_id}: {status}", flush=True)

    rows: list[dict[str, Any]] = []
    for instance_id, submission, role, patchdiff, failing_tests in sampled:
        label_path = RUNS / instance_id / f"label-{submission}.json"
        if not label_path.exists():
            continue
        label = json.loads(label_path.read_text())
        rows.append(
            {
                "instance_id": instance_id,
                "submission": submission,
                "role": role,
                "patchdiff": patchdiff,
                "patchdiff_failing_tests": failing_tests,
                "wrong": label["wrong"],
                "confirmed": label["confirmed"],
                "timeouts": len(label["timeouts"]),
            }
        )

    pq.write_table(pa.Table.from_pylist(rows), OUT)
    print(json.dumps(score(rows), indent=2))
    print(f"{len(errors)} instances with errors: {sorted(errors)}")


if __name__ == "__main__":
    main()
