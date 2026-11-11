"""Labels the replication sample with the full-suite runner and scores it against PatchDiff.

Each instance's image is pulled for linux/amd64, tagged for the runner, and removed after its patches are labeled, so
the disk carries one image at a time. An instance with a label for every sampled patch is skipped, so a stopped run
resumes. An instance that raises is recorded with its error and the run moves to the next, and the summary lists it.

A patch's label is the runner's differential label before PatchDiff's hand exclusion of coding-convention tests, so
it is compared with PatchDiff's `functionality` and `coding_conventions` labels together, and the convention cases are
counted apart.
"""

import argparse
import json
import subprocess
import traceback
from collections import Counter

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from fullsuite import RUNS, label_instance, load_row
from patches import DERIVED
from sample import OUT as SAMPLE
from sample import wilson

__all__ = ["main", "score"]

ERRORS = RUNS / "errors.json"
OUT = DERIVED / "replication.parquet"


def score(rows: list[dict]) -> dict:
    """Patch-level agreement with PatchDiff, test-level agreement on the patches both call wrong, and the rate."""
    sample = [row for row in rows if row["role"] == "sample"]
    agree = sum(1 for row in sample if row["wrong"] == (row["patchdiff"] != "none"))
    both = [row for row in rows if row["wrong"] and row["patchdiff"] != "none"]
    same_tests = sum(1 for row in both if sorted(row["confirmed"]) == sorted(row["patchdiff_failing_tests"]))
    wrong = sum(1 for row in sample if row["wrong"])
    low, high = wilson(wrong, len(sample))
    controls = [row for row in rows if row["role"] == "control"]
    return {
        "sample": len(sample),
        "agree": agree,
        "crosstab": dict(Counter(f"ours {row['wrong']}, patchdiff {row['patchdiff']}" for row in sample)),
        "both_wrong": len(both),
        "same_failing_tests": same_tests,
        "wrong": wrong,
        "rate_interval": [low, high],
        "controls_found": sum(1 for row in controls if row["wrong"]),
        "controls": len(controls),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--defer", action="append", default=[], help="run these instances after the rest")
    args = parser.parse_args()

    sampled = duckdb.execute(
        f"""
        select s.instance_id, s.submission, s.role, s.patchdiff, l.patchdiff_failing_tests
        from '{SAMPLE}' s join '{DERIVED}/patchdiff_labels.parquet' l using (submission, instance_id)
        order by s.instance_id, s.submission
        """
    ).fetchall()
    by_instance: dict[str, list[str]] = {}
    for instance_id, submission, *_ in sampled:
        by_instance.setdefault(instance_id, []).append(submission)
    errors: dict[str, str] = json.loads(ERRORS.read_text()) if ERRORS.exists() else {}
    # pylint's tests/functional holds lint inputs the test-file rule selects, some of which run to the 3,600 s timeout
    order = sorted(by_instance, key=lambda instance_id: instance_id in args.defer)
    for instance_id in order:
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
        except Exception:  # noqa: BLE001 - one instance's failure is recorded, and the rest of the sample runs
            errors[instance_id] = traceback.format_exc()
        finally:
            subprocess.run(["docker", "rmi", tag, image], check=False, capture_output=True)
        ERRORS.parent.mkdir(parents=True, exist_ok=True)
        ERRORS.write_text(json.dumps(errors, indent=2) + "\n")
        print(f"{instance_id}: {'error' if instance_id in errors else 'labeled'}", flush=True)
    rows = []
    for instance_id, submission, role, patchdiff, failing in sampled:
        path = RUNS / instance_id / f"label-{submission}.json"
        if not path.exists():
            continue
        label = json.loads(path.read_text())
        rows.append(
            {
                "instance_id": instance_id,
                "submission": submission,
                "role": role,
                "patchdiff": patchdiff,
                "patchdiff_failing_tests": failing,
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
