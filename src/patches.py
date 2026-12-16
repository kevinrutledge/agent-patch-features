"""Define the patch schema, fetch resolved patches from S3, and write normalized tables.

Handles the three PatchDiff pilot submissions plus contract-passing corpus submissions,
writing ``patches`` (one row per submission and instance) and ``distinct_patches`` (one
row per distinct patch text on an instance). Labeling and feature extraction live in
``labels.py``, ``features.py``, ``shape.py``, and ``process.py``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

__all__ = [
    "DATASET",
    "DERIVED",
    "Patch",
    "S3_DIR",
    "WANG_SUBMISSIONS",
    "build_patch",
    "dedup",
    "download",
    "list_keys",
    "load_corpus_patches",
    "main",
    "normalize_patch_text",
    "patch_sha",
    "tracked_diff",
    "write_tables",
]

WANG_SUBMISSIONS = [
    "20241221_codestory_midwit_claude-3-5-sonnet_swe-search",
    "20250110_learn_by_interact_claude3.5",
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
]
SOURCE = "swe-bench-experiments"
BUCKET = "https://swe-bench-submissions.s3.amazonaws.com"
BUCKET_ROOT = "s3://swe-bench-submissions/"
VERIFIED = Path("data/raw/experiments/evaluation/verified")
CONTRACT = Path("data/derived/contract.parquet")
SELECTION = Path("corpus/selection.csv")
DATASET = Path("data/raw/verified/test.parquet")
S3_DIR = Path("data/raw/s3")
DERIVED = Path("data/derived")

# Match ``new file mode`` in a diff section header before the first hunk header so hunk lines are ignored.
CREATES = re.compile(r"\A[^@]*^new file mode ", re.M)
S3_XML_NAMESPACE = "{http://s3.amazonaws.com/doc/2006-03-01/}"

# S3 occasionally drops connections under concurrent fetches, so pool 16 workers with retries and backoff.
DOWNLOAD_WORKERS = 16
HTTP_RETRY_TOTAL = 5
HTTP_RETRY_BACKOFF = 1
HTTP_RETRY_STATUSES = [500, 502, 503, 504]

# Listing calls return small XML pages, while individual trajectory downloads can be tens of megabytes.
LIST_TIMEOUT_SECONDS = 60
DOWNLOAD_TIMEOUT_SECONDS = 120

SESSION = requests.Session()
SESSION.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=HTTP_RETRY_TOTAL,
            backoff_factor=HTTP_RETRY_BACKOFF,
            status_forcelist=HTTP_RETRY_STATUSES,
        ),
        pool_maxsize=DOWNLOAD_WORKERS,
    ),
)


@dataclass(frozen=True)
class Patch:
    """Normalized patch record shared across pilot and full-corpus feature extractors."""

    instance_id: str
    repo: str
    model: str
    harness: str
    submission: str
    patch: str
    patch_sha: str
    trajectory: str | None
    source: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    # Corpus rows store a relative path under ``data/raw/s3`` instead of inline text because
    # keeping all ~18,000 trajectories in memory at once exceeds local RAM.
    trajectory_key: str | None = None


def normalize_patch_text(text: str) -> str:
    """Ensure exactly one trailing LF so identical diffs hash alike while preserving internal CRLFs."""
    return text.rstrip("\n") + "\n"


def tracked_diff(patch: str) -> str:
    """Return ``patch`` with newly created files removed for encoder input.

    Agents often leave scratch scripts or Sphinx build outputs in created files, whereas
    only 1 of 500 Verified gold patches creates a file, so file creation is captured as a
    separate feature rather than fed to the encoder.
    """
    sections = re.split(r"(?m)^(?=diff --git )", patch)
    kept = [section for section in sections if section.startswith("diff --git ") and not CREATES.search(section)]
    return "".join(kept)


def patch_sha(text: str) -> str:
    """Return the SHA-256 hex digest of ``text``."""
    return hashlib.sha256(text.encode()).hexdigest()


def model_of(metadata: dict[str, Any]) -> str:
    """Extract the model identifier from ``tags.model`` or the parenthesized suffix of ``info.name``."""
    models = metadata.get("tags", {}).get("model")
    if models:
        return str(models[0])

    match = re.search(r"\(([^)]+)\)", metadata["info"]["name"])
    if match is None:
        raise ValueError(f"no model in {metadata['info']['name']}")

    return match.group(1)


def harness_of(metadata: dict[str, Any], submission: str) -> str:
    """Return the agent harness name from submission metadata, falling back to ``submission``."""
    tags = metadata.get("tags") or {}
    if tags.get("agent"):
        return str(tags["agent"])

    info = metadata.get("info") or {}
    if info.get("name"):
        return str(info["name"])

    return submission


def build_patch(
    submission: str,
    metadata: dict[str, Any],
    row: dict[str, Any],
    patch_text: str,
    trajectory: str | None,
    trajectory_key: str | None = None,
) -> Patch:
    """Assemble a normalized :class:`Patch` from submission metadata, dataset row, and diff text."""
    normalized_text = normalize_patch_text(patch_text)
    return Patch(
        instance_id=row["instance_id"],
        repo=row["repo"],
        model=model_of(metadata),
        harness=metadata["tags"]["agent"],
        submission=submission,
        patch=normalized_text,
        patch_sha=patch_sha(normalized_text),
        trajectory=trajectory,
        source=SOURCE,
        fail_to_pass=tuple(row["FAIL_TO_PASS"]),
        pass_to_pass=tuple(row["PASS_TO_PASS"]),
        trajectory_key=trajectory_key,
    )


def dedup(patches: list[Patch]) -> list[dict[str, Any]]:
    """Collapse ``patches`` to one row per ``(instance_id, patch_sha)`` while retaining all provenance."""
    groups: dict[tuple[str, str], list[Patch]] = {}
    for patch in patches:
        groups.setdefault((patch.instance_id, patch.patch_sha), []).append(patch)

    rows: list[dict[str, Any]] = []
    for (instance_id, sha), group in groups.items():
        first = group[0]
        provenance = [
            {
                "source": item.source,
                "submission": item.submission,
                "model": item.model,
                "harness": item.harness,
            }
            for item in group
        ]
        rows.append(
            {
                "instance_id": instance_id,
                "repo": first.repo,
                "patch_sha": sha,
                "patch": first.patch,
                "provenance": provenance,
            }
        )

    return rows


def list_keys(prefix: str) -> list[str]:
    """List every object key under ``prefix`` in the public SWE-bench submissions bucket."""
    keys: list[str] = []
    continuation_token: str | None = None

    # S3 ListObjectsV2 returns at most 1,000 keys per page, so keep paging until no token is returned.
    while True:
        params: dict[str, str] = {"list-type": "2", "prefix": prefix}
        if continuation_token is not None:
            params["continuation-token"] = continuation_token

        response = SESSION.get(BUCKET, params=params, timeout=LIST_TIMEOUT_SECONDS)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        for element in root.iter(f"{S3_XML_NAMESPACE}Key"):
            keys.append(element.text or "")

        token_element = root.find(f"{S3_XML_NAMESPACE}NextContinuationToken")
        if token_element is None:
            return keys
        continuation_token = token_element.text


def download(key: str) -> None:
    """Download ``key`` into ``S3_DIR`` if it is not already cached locally."""
    destination = S3_DIR / key
    if destination.exists():
        return

    response = SESSION.get(f"{BUCKET}/{key}", timeout=DOWNLOAD_TIMEOUT_SECONDS)
    response.raise_for_status()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(response.content)


def fetch(submission: str, instances: list[str]) -> dict[str, str]:
    """Download patches and trajectories for ``instances`` and return ``{instance_id: trajectory_key}``."""
    trajectories: dict[str, str] = {}
    for key in list_keys(f"verified/{submission}/trajs/"):
        trajectories[Path(key).stem] = key

    keys = [f"verified/{submission}/logs/{instance}/patch.diff" for instance in instances]
    for instance in instances:
        if instance in trajectories:
            keys.append(trajectories[instance])

    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        list(pool.map(download, keys))

    return trajectories


def load_dataset_rows() -> dict[str, dict[str, Any]]:
    """Load the SWE-bench Verified dataset indexed by ``instance_id``."""
    with duckdb.connect() as conn:
        cursor = conn.execute(f"select * from '{DATASET}'")
        column_names = [column[0] for column in cursor.description]
        instance_index = column_names.index("instance_id")
        rows: dict[str, dict[str, Any]] = {}
        for values in cursor.fetchall():
            rows[values[instance_index]] = dict(zip(column_names, values, strict=True))

    return rows


def load_patches() -> list[Patch]:
    """Fetch and normalize all resolved patches for the three PatchDiff pilot submissions."""
    dataset_rows = load_dataset_rows()
    patches: list[Patch] = []

    for submission in WANG_SUBMISSIONS:
        entry_dir = VERIFIED / submission
        metadata = yaml.safe_load((entry_dir / "metadata.yaml").read_text())
        instances = json.loads((entry_dir / "results" / "results.json").read_text())["resolved"]
        trajectories = fetch(submission, instances)

        for instance in instances:
            patch_path = S3_DIR / f"verified/{submission}/logs/{instance}/patch.diff"
            patch_text = patch_path.read_bytes().decode()
            trajectory: str | None = None
            if instance in trajectories:
                trajectory = (S3_DIR / trajectories[instance]).read_bytes().decode(errors="replace")
            patches.append(build_patch(submission, metadata, dataset_rows[instance], patch_text, trajectory))

    return patches


def corpus_model(selection_row: dict[str, str], metadata: dict[str, Any]) -> str:
    """Return the primary model from ``corpus/selection.csv``, falling back to submission metadata."""
    if selection_row["models"]:
        return selection_row["models"].split(";")[0]

    return model_of(metadata)


def load_corpus_patches() -> list[Patch]:
    """Load contract-passing patches outside the three pilot submissions using the shared :class:`Patch` schema."""
    dataset_rows = load_dataset_rows()
    with SELECTION.open() as handle:
        selected = {row["entry"]: row for row in csv.DictReader(handle)}
    with duckdb.connect() as conn:
        passing = conn.execute(
            f"select submission, instance_id, trajectory_key from '{CONTRACT}' where status = 'pass' order by 1, 2"
        ).fetchall()

    patches: list[Patch] = []
    metadata_by_submission: dict[str, dict[str, Any]] = {}

    for submission, instance, trajectory_key in passing:
        if submission in WANG_SUBMISSIONS:
            continue
        if submission not in metadata_by_submission:
            metadata_by_submission[submission] = yaml.safe_load((VERIFIED / submission / "metadata.yaml").read_text())

        metadata = metadata_by_submission[submission]
        logs_prefix = metadata["assets"]["logs"].removeprefix(BUCKET_ROOT).rstrip("/")
        patch_text = (S3_DIR / logs_prefix / instance / "patch.diff").read_bytes().decode()
        tags = metadata.get("tags") or {}
        model = corpus_model(selected[submission], metadata)
        harness = harness_of(metadata, submission)
        enriched_metadata = {**metadata, "tags": {**tags, "model": [model], "agent": harness}}

        patches.append(
            build_patch(
                submission,
                enriched_metadata,
                dataset_rows[instance],
                patch_text,
                None,
                trajectory_key or None,
            )
        )

    return patches


def write_tables(patches: list[Patch], derived: Path) -> None:
    """Write partitioned ``patches`` and ``distinct_patches`` Parquet datasets under ``derived``."""
    rows: list[dict[str, Any]] = []
    for patch in patches:
        row = asdict(patch)
        row["fail_to_pass"] = list(patch.fail_to_pass)
        row["pass_to_pass"] = list(patch.pass_to_pass)
        rows.append(row)

    pq.write_to_dataset(
        pa.Table.from_pylist(rows),
        derived / "patches",
        partition_cols=["source", "repo"],
        existing_data_behavior="delete_matching",
    )
    pq.write_to_dataset(
        pa.Table.from_pylist(dedup(patches)),
        derived / "distinct_patches",
        partition_cols=["repo"],
        existing_data_behavior="delete_matching",
    )


def main() -> None:
    patches = load_patches()
    if CONTRACT.exists():
        patches.extend(load_corpus_patches())
    write_tables(patches, DERIVED)

    distinct_glob = f"{DERIVED}/distinct_patches/**/*.parquet"
    with duckdb.connect() as conn:
        distinct_count, instance_count = conn.execute(
            f"select count(*), count(distinct instance_id) from read_parquet('{distinct_glob}', hive_partitioning=true)"
        ).fetchall()[0]

    with_trajectory = sum(1 for patch in patches if patch.trajectory is not None)
    print(f"{len(patches)} patches, {with_trajectory} with a trajectory")
    print(f"{distinct_count} distinct patches over {instance_count} instances")


if __name__ == "__main__":
    main()
