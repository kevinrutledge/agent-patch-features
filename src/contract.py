"""Validate each selected submission patch against its graded evaluation log before labeling.

Downloads missing patches, logs, and trajectories into ``data/raw/s3`` and writes
``contract.parquet`` marking each row ``pass`` or ``quarantine`` with its first failing
reason; corpus selection lives in ``selection.py`` and patch table export lives in ``patches.py``.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import yaml

from counts import VERIFIED, resolved_by_submission
from graded import base_diff, compare, graded_span
from patches import DATASET, DERIVED, S3_DIR, WANG_SUBMISSIONS, download, list_keys, normalize_patch_text
from selection import BUCKET_ROOT, SELECTION

__all__ = [
    "OUT",
    "asset_prefix",
    "check_row",
    "main",
    "trajectory_key",
]

OUT = DERIVED / "contract.parquet"
SUMMARY = DERIVED / "contract.json"
SIDE_FILES = (".config.yaml", ".debug.log", ".info.log", "README.md")

# Cap concurrent S3 and GitHub requests to match the HTTP pool size in ``patches.py``.
FETCH_WORKERS = 16


def asset_prefix(url: str) -> str:
    """Return the bucket-relative key prefix for an asset URL, preserving its leading root."""
    return url.removeprefix(BUCKET_ROOT).rstrip("/") + "/"


def trajectory_key(instance: str, keys: list[str]) -> str | None:
    """Select the trajectory key for ``instance``, preferring ``.traj.json`` and ``.traj`` over side files.

    Skips config files, debug/info logs, READMEs, and ``_alternate`` copies; returns ``None``
    when no trajectory key matches ``instance``.
    """
    candidates: list[str] = []
    for key in keys:
        if instance not in key:
            continue
        if key.endswith(SIDE_FILES):
            continue
        if "_alternate" in PurePosixPath(key).name:
            continue
        candidates.append(key)

    if not candidates:
        return None

    for preferred_name in (f"{instance}.traj.json", f"{instance}.traj"):
        for key in candidates:
            if PurePosixPath(key).name == preferred_name:
                return key

    for key in candidates:
        if PurePosixPath(key).stem == instance:
            return key

    return sorted(candidates)[0]


def check_row(patch: str | None, test_output: str | None, base_commit: str, base: str) -> tuple[str, str]:
    """Return ``("pass", "")`` or ``("quarantine", reason)`` for the first contract violation."""
    if patch is None:
        return "quarantine", "no patch.diff"
    if not normalize_patch_text(patch).strip():
        return "quarantine", "empty patch"
    if test_output is None:
        return "quarantine", "no test_output.txt"

    graded_status = compare(patch, graded_span(test_output, base_commit), base)
    if graded_status != "match":
        return "quarantine", f"graded {graded_status}"

    return "pass", ""


def read_optional_text(path: Path) -> str | None:
    """Read ``path`` as UTF-8 text (replacing invalid bytes), or return ``None`` if absent."""
    if not path.exists():
        return None

    return path.read_bytes().decode(errors="replace")


def download_or_log(key: str) -> None:
    """Download ``key`` from S3, logging transient or missing-object failures instead of aborting the batch."""
    try:
        download(key)
    except (requests.RequestException, OSError) as error:
        print(f"missing {key}: {error}", flush=True)


def fetch_base_diff(commit: tuple[str, str]) -> str:
    """Unpack a ``(repo, sha)`` pair for parallel execution in ``ThreadPoolExecutor.map``."""
    repo, sha = commit
    return base_diff(repo, sha)


def main() -> None:
    with SELECTION.open() as handle:
        selected = [row for row in csv.DictReader(handle) if row["selected"] == "1"]

    resolved = resolved_by_submission(VERIFIED)
    with duckdb.connect() as conn:
        dataset_rows = conn.execute(f"select instance_id, repo, base_commit from '{DATASET}'").fetchall()
    instances: dict[str, tuple[str, str]] = {
        instance_id: (repo, base_commit) for instance_id, repo, base_commit in dataset_rows
    }

    plan: list[tuple[dict[str, str], str, str, str | None]] = []
    for row in selected:
        metadata = yaml.safe_load((VERIFIED / row["entry"] / "metadata.yaml").read_text()) or {}
        assets = metadata["assets"]
        logs_prefix = asset_prefix(assets["logs"])
        trajs_prefix = asset_prefix(assets["trajs"])
        traj_keys = list_keys(trajs_prefix)
        for instance in resolved[row["entry"]]:
            plan.append((row, instance, f"{logs_prefix}{instance}", trajectory_key(instance, traj_keys)))

    downloads: list[str] = []
    for _, _, log_prefix, traj_key in plan:
        downloads.append(f"{log_prefix}/patch.diff")
        downloads.append(f"{log_prefix}/test_output.txt")
        if traj_key:
            downloads.append(traj_key)

    commits = sorted({instances[instance] for _, instance, _, _ in plan})
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        list(pool.map(download_or_log, downloads))
        base_diffs = dict(zip(commits, pool.map(fetch_base_diff, commits), strict=True))

    table: list[dict[str, Any]] = []
    for row, instance, log_prefix, traj_key in plan:
        repo, base_commit = instances[instance]
        status, reason = check_row(
            read_optional_text(S3_DIR / log_prefix / "patch.diff"),
            read_optional_text(S3_DIR / log_prefix / "test_output.txt"),
            base_commit,
            base_diffs[(repo, base_commit)],
        )
        table.append(
            {
                "submission": row["entry"],
                "instance_id": instance,
                "family": row["family"],
                "models": row["models"],
                "status": status,
                "reason": reason,
                "trajectory_key": traj_key or "",
                "process_parsed": row["entry"] in WANG_SUBMISSIONS,
            }
        )

    pq.write_table(pa.Table.from_pylist(table), OUT)

    by_family: dict[str, Counter[str]] = {}
    for entry in table:
        by_family.setdefault(str(entry["family"]), Counter())[str(entry["status"])] += 1

    passing_entries = [entry for entry in table if entry["status"] == "pass"]
    reasons = Counter(entry["reason"] for entry in table if entry["reason"])
    summary = {
        "rows": len(table),
        "pass": len(passing_entries),
        "by_family": {name: dict(counts) for name, counts in sorted(by_family.items())},
        "reasons": dict(reasons.most_common()),
        "pass_without_trajectory": sum(1 for entry in passing_entries if not entry["trajectory_key"]),
        "pass_without_process_parser": sum(1 for entry in passing_entries if not entry["process_parsed"]),
    }

    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
