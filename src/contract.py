"""Checks each selected patch before it can be labeled, so a label never attaches to code the graded run did not apply.

A row passes when its `patch.diff` is a non-empty diff and the graded run's log applied the same lines, the check that
caught six stale patches in PatchDiff's corpus. A failing row is quarantined with its reason, never dropped. A row with
no trajectory still passes, since its diff and shape features need only the patch, and it carries no process features.
Raw downloads stay unchanged under `data/raw/s3`, and a rerun skips every file already there.
"""

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from counts import VERIFIED, resolved_by_submission
from graded import base_diff, compare, graded_span
from patches import DATASET, DERIVED, S3_DIR, WANG_SUBMISSIONS, download, list_keys, normalize_patch_text
from selection import BUCKET_ROOT, SELECTION

__all__ = ["OUT", "asset_prefix", "check_row", "main", "trajectory_key"]

OUT = DERIVED / "contract.parquet"
SUMMARY = DERIVED / "contract.json"
SIDE_FILES = (".config.yaml", ".debug.log", ".info.log", "README.md")


def asset_prefix(url: str) -> str:
    """The bucket key prefix of an asset path, keeping its `verified/` or `bash-only/` root."""
    return url.removeprefix(BUCKET_ROOT).rstrip("/") + "/"


def trajectory_key(instance: str, keys: list[str]) -> str | None:
    """The instance's trajectory among an entry's keys: a `.traj.json` or `.traj` file first, then a file named for the
    instance, never a config file, a debug or info log, a README, or an `_alternate` copy. None when there is none."""
    mine = [
        key
        for key in keys
        if instance in key and not key.endswith(SIDE_FILES) and "_alternate" not in PurePosixPath(key).name
    ]
    for name in (f"{instance}.traj.json", f"{instance}.traj"):
        for key in mine:
            if PurePosixPath(key).name == name:
                return key
    for key in mine:
        if PurePosixPath(key).stem == instance:
            return key
    return sorted(mine)[0] if mine else None


def check_row(patch: str | None, test_output: str | None, base_commit: str, base: str) -> tuple[str, str]:
    """Pass, or quarantine with the first reason the row fails, from a missing patch to a graded diff that differs."""
    if patch is None:
        return "quarantine", "no patch.diff"
    if not normalize_patch_text(patch).strip():
        return "quarantine", "empty patch"
    if test_output is None:
        return "quarantine", "no test_output.txt"
    graded = compare(patch, graded_span(test_output, base_commit), base)
    if graded != "match":
        return "quarantine", f"graded {graded}"
    return "pass", ""


def read(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_bytes().decode(errors="replace")


def main() -> None:
    selected = [row for row in csv.DictReader(SELECTION.open()) if row["selected"] == "1"]
    resolved = resolved_by_submission(VERIFIED)
    instances = {
        instance_id: (repo, base_commit)
        for instance_id, repo, base_commit in duckdb.execute(
            f"select instance_id, repo, base_commit from '{DATASET}'"
        ).fetchall()
    }
    plan = []
    for row in selected:
        assets = (yaml.safe_load((VERIFIED / row["entry"] / "metadata.yaml").read_text()) or {})["assets"]
        logs, trajs = asset_prefix(assets["logs"]), asset_prefix(assets["trajs"])
        keys = list_keys(trajs)
        for instance in resolved[row["entry"]]:
            plan.append((row, instance, f"{logs}{instance}", trajectory_key(instance, keys)))
    downloads = [f"{logs}/{name}" for _, _, logs, _ in plan for name in ("patch.diff", "test_output.txt")]
    downloads += [trajectory for *_, trajectory in plan if trajectory]

    def fetch(key: str) -> None:
        try:
            download(key)
        except Exception as error:  # noqa: BLE001
            print(f"missing {key}: {error}", flush=True)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(fetch, downloads))
        commits = sorted({instances[instance] for _, instance, _, _ in plan})
        bases = dict(zip(commits, pool.map(lambda commit: base_diff(*commit), commits), strict=True))
    table = []
    for row, instance, logs, trajectory in plan:
        repo, base_commit = instances[instance]
        status, reason = check_row(
            read(S3_DIR / logs / "patch.diff"),
            read(S3_DIR / logs / "test_output.txt"),
            base_commit,
            bases[(repo, base_commit)],
        )
        table.append(
            {
                "submission": row["entry"],
                "instance_id": instance,
                "family": row["family"],
                "models": row["models"],
                "status": status,
                "reason": reason,
                "trajectory_key": trajectory or "",
                "process_parsed": row["entry"] in WANG_SUBMISSIONS,
            }
        )
    pq.write_table(pa.Table.from_pylist(table), OUT)
    by_family: dict[str, Counter[str]] = {}
    for entry in table:
        by_family.setdefault(str(entry["family"]), Counter())[str(entry["status"])] += 1
    reasons = Counter(entry["reason"] for entry in table if entry["reason"])
    summary = {
        "rows": len(table),
        "pass": sum(entry["status"] == "pass" for entry in table),
        "by_family": {name: dict(counts) for name, counts in sorted(by_family.items())},
        "reasons": dict(reasons.most_common()),
        "pass_without_trajectory": sum(entry["status"] == "pass" and not entry["trajectory_key"] for entry in table),
        "pass_without_process_parser": sum(
            entry["status"] == "pass" and not entry["process_parsed"] for entry in table
        ),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
