"""Regrade stored patches whose evaluation log does not match the stored diff.

Runs ``swebench.harness.run_evaluation`` over ``FAIL_TO_PASS`` and ``PASS_TO_PASS`` tests
for every non-matching row in ``graded.parquet`` and records the verdicts in
``regrade.parquet``; full developer-suite runs live in ``fullsuite.py``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from patches import DATASET, DERIVED

__all__ = [
    "main",
    "report_row",
]

WORK = Path("data/regrade")
RUN_ID = "regrade"

# Keep default Docker worker concurrency conservative for local container execution.
DEFAULT_MAX_WORKERS = 3


def report_row(submission: str, instance_id: str, report: dict[str, Any] | None) -> dict[str, Any]:
    """Summarize harness apply status, resolution verdict, and failed graded test counts.

    When the patch fails every apply command, the harness writes no report, so ``report`` is
    ``None`` and test failure counts remain ``None``.
    """
    if report is None:
        return {
            "submission": submission,
            "instance_id": instance_id,
            "applied": False,
            "resolved": False,
            "fail_to_pass_failed": None,
            "pass_to_pass_failed": None,
        }
    status = report["tests_status"]
    return {
        "submission": submission,
        "instance_id": instance_id,
        "applied": report["patch_successfully_applied"],
        "resolved": report["resolved"],
        "fail_to_pass_failed": len(status["FAIL_TO_PASS"]["failure"]),
        "pass_to_pass_failed": len(status["PASS_TO_PASS"]["failure"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--instance", action="append", help="limit to these instances")
    args = parser.parse_args()

    patch_glob = f"{DERIVED}/patches/**/*.parquet"
    with duckdb.connect() as conn:
        pairs = conn.execute(
            f"""
            select g.submission, g.instance_id, p.patch, d.image
            from '{DERIVED}/graded.parquet' g
            join read_parquet('{patch_glob}', hive_partitioning=true) p using (submission, instance_id)
            join '{DATASET}' d using (instance_id)
            where g.graded != 'match'
            order by g.submission, g.instance_id
            """
        ).fetchall()

    if args.instance:
        pairs = [pair for pair in pairs if pair[1] in args.instance]

    WORK.mkdir(parents=True, exist_ok=True)
    # Images publish amd64-only manifests and the harness pulls without ``--platform``, so pre-pull explicitly.
    for image in sorted({pair[3] for pair in pairs}):
        subprocess.run(["docker", "pull", "--quiet", "--platform", "linux/amd64", image], check=True)

    for submission in sorted({pair[0] for pair in pairs}):
        submission_pairs = [pair for pair in pairs if pair[0] == submission]
        predictions_path = WORK / f"predictions-{submission}.jsonl"
        with predictions_path.open("w") as handle:
            for _, instance_id, patch, _ in submission_pairs:
                record = {"instance_id": instance_id, "model_name_or_path": submission, "model_patch": patch}
                handle.write(json.dumps(record) + "\n")

        command = [
            sys.executable,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            str(DATASET.resolve()),
            "--predictions_path",
            str(predictions_path.resolve()),
            "--instance_ids",
            *[pair[1] for pair in submission_pairs],
            "--max_workers",
            str(args.max_workers),
            "--run_id",
            RUN_ID,
        ]
        subprocess.run(command, cwd=WORK, check=True)

    rows: list[dict[str, Any]] = []
    for submission, instance_id, _, _ in pairs:
        report_path = WORK / "logs/run_evaluation" / RUN_ID / submission / instance_id / "report.json"
        report = json.loads(report_path.read_text())[instance_id] if report_path.exists() else None
        rows.append(report_row(submission, instance_id, report))

    pq.write_table(pa.Table.from_pylist(rows), DERIVED / "regrade.parquet")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
