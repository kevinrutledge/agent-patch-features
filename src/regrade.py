"""Regrades the stored patches whose graded log does not show the stored patch, with the SWE-bench harness itself.

`src/graded.py` finds stored patches that differ from the patch their log graded, and logs that print no diff. Each
of those stored patches runs through `swebench.harness.run_evaluation` on its FAIL_TO_PASS and PASS_TO_PASS tests, so
the table says whether the stored patch passes the tests its resolved verdict claims.

The images are manifest lists with no arm64 entry and the harness pulls with no platform, so each image is pulled for
linux/amd64 first and the harness finds it locally.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from patches import DATASET, DERIVED

__all__ = ["main", "report_row"]

WORK = Path("data/regrade")
RUN_ID = "regrade"


def report_row(submission: str, instance_id: str, report: dict | None) -> dict:
    """The harness verdict and the counts of graded tests that failed.

    The harness writes no report for a patch that fails every apply command, so `report` is None and no test ran.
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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--instance", action="append", help="limit to these instances")
    args = parser.parse_args()

    glob = f"{DERIVED}/patches/**/*.parquet"
    pairs = duckdb.execute(
        f"""
        select g.submission, g.instance_id, p.patch, d.image
        from '{DERIVED}/graded.parquet' g
        join read_parquet('{glob}', hive_partitioning=true) p using (submission, instance_id)
        join '{DATASET}' d using (instance_id)
        where g.graded != 'match'
        order by g.submission, g.instance_id
        """
    ).fetchall()
    if args.instance:
        pairs = [pair for pair in pairs if pair[1] in args.instance]
    WORK.mkdir(parents=True, exist_ok=True)
    for image in sorted({pair[3] for pair in pairs}):
        subprocess.run(["docker", "pull", "--quiet", "--platform", "linux/amd64", image], check=True)
    submissions = sorted({pair[0] for pair in pairs})
    for submission in submissions:
        mine = [pair for pair in pairs if pair[0] == submission]
        predictions = WORK / f"predictions-{submission}.jsonl"
        predictions.write_text(
            "".join(
                json.dumps({"instance_id": instance_id, "model_name_or_path": submission, "model_patch": patch}) + "\n"
                for _, instance_id, patch, _ in mine
            )
        )
        command = [
            sys.executable, "-m", "swebench.harness.run_evaluation",
            "--dataset_name", str(DATASET.resolve()),
            "--predictions_path", str(predictions.resolve()),
            "--instance_ids", *[pair[1] for pair in mine],
            "--max_workers", str(args.max_workers),
            "--run_id", RUN_ID,
        ]  # fmt: skip
        subprocess.run(command, cwd=WORK, check=True)
    rows = []
    for submission, instance_id, _, _ in pairs:
        path = WORK / "logs/run_evaluation" / RUN_ID / submission / instance_id / "report.json"
        report = json.loads(path.read_text())[instance_id] if path.exists() else None
        rows.append(report_row(submission, instance_id, report))
    pq.write_table(pa.Table.from_pylist(rows), DERIVED / "regrade.parquet")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
