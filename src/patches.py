"""The patch schema, and the fetch and normalization of the 877 resolved patches Wang, Pradel, and Liu labeled.

The three submissions are the SWE-bench Verified entries PatchDiff's replication package evaluates. Each resolved
instance's graded patch is `logs/<instance>/patch.diff` in the public `swe-bench-submissions` bucket, and its
trajectory is `trajs/<instance>.<ext>` beside it. The graded tests come from the Verified dataset row.

Two tables come out. `patches` has one row per (submission, instance), partitioned by source and repo.
`distinct_patches` has one row per distinct patch text on an instance, with every submission that produced it.
"""

import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

__all__ = [
    "main",
    "Patch",
    "WANG_SUBMISSIONS",
    "normalize_patch_text",
    "tracked_diff",
    "patch_sha",
    "build_patch",
    "dedup",
    "write_tables",
    "load_corpus_patches",
]

WANG_SUBMISSIONS = [
    "20241221_codestory_midwit_claude-3-5-sonnet_swe-search",
    "20250110_learn_by_interact_claude3.5",
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
]
SOURCE = "swe-bench-experiments"
BUCKET = "https://swe-bench-submissions.s3.amazonaws.com"
VERIFIED = Path("data/raw/experiments/evaluation/verified")
CONTRACT = Path("data/derived/contract.parquet")
SELECTION = Path("corpus/selection.csv")
BUCKET_ROOT = "s3://swe-bench-submissions/"
DATASET = Path("data/raw/verified/test.parquet")
S3_DIR = Path("data/raw/s3")
# a created file's header carries `new file mode` before its first hunk
CREATES = re.compile(r"\A[^@]*^new file mode ", re.M)
DERIVED = Path("data/derived")
# S3 drops an occasional connection under 16 parallel downloads, so each request retries with backoff
SESSION = requests.Session()
SESSION.mount(
    "https://",
    HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504]), pool_maxsize=16),
)


@dataclass(frozen=True)
class Patch:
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
    # a corpus row names its downloaded trajectory under data/raw/s3 instead of carrying it, since 18,000 of them in
    # memory at once exceed the machine
    trajectory_key: str | None = None


def normalize_patch_text(text: str) -> str:
    """Exactly one trailing newline, so two copies of one diff hash the same.

    Line endings inside stay as they are, since a CRLF line can be the content a patch changes.
    """
    return text.rstrip("\n") + "\n"


def tracked_diff(patch: str) -> str:
    """The patch without the files it creates, the encoder's input.

    Agents create scratch files, reproduction scripts and Sphinx build output among them, and 1 of the 500 Verified
    gold patches creates a file, so a created file is counted as a feature rather than read by the encoder.
    """
    sections = re.split(r"(?m)^(?=diff --git )", patch)
    kept = [section for section in sections if section.startswith("diff --git ") and not CREATES.search(section)]
    return "".join(kept)


def patch_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def model_of(metadata: dict) -> str:
    """The model id from `tags.model`, or the parenthesized id in the entry's name, where OpenHands puts it."""
    models = metadata.get("tags", {}).get("model")
    if models:
        return models[0]
    match = re.search(r"\(([^)]+)\)", metadata["info"]["name"])
    if match is None:
        raise ValueError(f"no model in {metadata['info']['name']}")
    return match.group(1)


def build_patch(
    submission: str,
    metadata: dict,
    row: dict,
    patch_text: str,
    trajectory: str | None,
    trajectory_key: str | None = None,
) -> Patch:
    text = normalize_patch_text(patch_text)
    return Patch(
        instance_id=row["instance_id"],
        repo=row["repo"],
        model=model_of(metadata),
        harness=metadata["tags"]["agent"],
        submission=submission,
        patch=text,
        patch_sha=patch_sha(text),
        trajectory=trajectory,
        source=SOURCE,
        fail_to_pass=tuple(row["FAIL_TO_PASS"]),
        pass_to_pass=tuple(row["PASS_TO_PASS"]),
        trajectory_key=trajectory_key,
    )


def dedup(patches: list[Patch]) -> list[dict]:
    """One row per (instance, patch text), its provenance the list of every source and submission that produced it."""
    groups: dict[tuple[str, str], list[Patch]] = {}
    for patch in patches:
        groups.setdefault((patch.instance_id, patch.patch_sha), []).append(patch)
    rows = []
    for (instance_id, sha), group in groups.items():
        first = group[0]
        rows.append(
            {
                "instance_id": instance_id,
                "repo": first.repo,
                "patch_sha": sha,
                "patch": first.patch,
                "provenance": [
                    {"source": p.source, "submission": p.submission, "model": p.model, "harness": p.harness}
                    for p in group
                ],
            }
        )
    return rows


def list_keys(prefix: str) -> list[str]:
    keys: list[str] = []
    token = None
    namespace = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token is not None:
            params["continuation-token"] = token
        response = SESSION.get(BUCKET, params=params, timeout=60)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        keys += [element.text or "" for element in root.iter(f"{namespace}Key")]
        token_element = root.find(f"{namespace}NextContinuationToken")
        if token_element is None:
            return keys
        token = token_element.text


def download(key: str) -> None:
    path = S3_DIR / key
    if path.exists():
        return
    response = SESSION.get(f"{BUCKET}/{key}", timeout=120)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)


def fetch(submission: str, instances: list[str]) -> dict[str, str]:
    """Downloads each instance's patch and trajectory, and returns the trajectory key of each instance that has one."""
    trajectories = {}
    for key in list_keys(f"verified/{submission}/trajs/"):
        trajectories[Path(key).stem] = key
    keys = [f"verified/{submission}/logs/{instance}/patch.diff" for instance in instances]
    keys += [trajectories[instance] for instance in instances if instance in trajectories]
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(download, keys))
    return trajectories


def load_patches() -> list[Patch]:
    cursor = duckdb.execute(f"select * from '{DATASET}'")
    names = [column[0] for column in cursor.description]
    rows = {values[names.index("instance_id")]: dict(zip(names, values, strict=True)) for values in cursor.fetchall()}
    patches = []
    for submission in WANG_SUBMISSIONS:
        entry = VERIFIED / submission
        metadata = yaml.safe_load((entry / "metadata.yaml").read_text())
        instances = json.loads((entry / "results" / "results.json").read_text())["resolved"]
        trajectories = fetch(submission, instances)
        for instance in instances:
            patch_text = (S3_DIR / f"verified/{submission}/logs/{instance}/patch.diff").read_bytes().decode()
            trajectory = None
            if instance in trajectories:
                trajectory = (S3_DIR / trajectories[instance]).read_bytes().decode(errors="replace")
            patches.append(build_patch(submission, metadata, rows[instance], patch_text, trajectory))
    return patches


def corpus_model(row: dict, metadata: dict) -> str:
    """The submission's model, from `corpus/selection.csv`, which also carries the models recovered for entries whose
    metadata names none."""
    if row["models"]:
        return row["models"].split(";")[0]
    return model_of(metadata)


def load_corpus_patches() -> list[Patch]:
    """Every contract-passing patch outside PatchDiff's three, read from its downloaded `patch.diff` and trajectory through
    the same schema as the pilot's, so the extractors treat both corpora alike."""
    cursor = duckdb.execute(f"select * from '{DATASET}'")
    names = [column[0] for column in cursor.description]
    rows = {values[names.index("instance_id")]: dict(zip(names, values, strict=True)) for values in cursor.fetchall()}
    with SELECTION.open() as handle:
        selected = {row["entry"]: row for row in csv.DictReader(handle)}
    passing = duckdb.execute(
        f"select submission, instance_id, trajectory_key from '{CONTRACT}' where status = 'pass' order by 1, 2"
    ).fetchall()
    patches = []
    metadata_of: dict[str, dict] = {}
    for submission, instance, trajectory_key in passing:
        if submission in WANG_SUBMISSIONS:
            continue
        if submission not in metadata_of:
            metadata_of[submission] = yaml.safe_load((VERIFIED / submission / "metadata.yaml").read_text())
        metadata = metadata_of[submission]
        logs = metadata["assets"]["logs"].removeprefix(BUCKET_ROOT).rstrip("/")
        patch_text = (S3_DIR / logs / instance / "patch.diff").read_bytes().decode()
        tags = metadata.get("tags") or {}
        model = corpus_model(selected[submission], metadata)
        harness = tags.get("agent") or (metadata.get("info") or {}).get("name") or submission
        patch = build_patch(
            submission,
            {**metadata, "tags": {**tags, "model": [model], "agent": harness}},
            rows[instance],
            patch_text,
            None,
            trajectory_key or None,
        )
        patches.append(patch)
    return patches


def write_tables(patches: list[Patch], derived: Path) -> None:
    rows = []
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
        patches += load_corpus_patches()
    write_tables(patches, DERIVED)
    glob = f"{DERIVED}/distinct_patches/**/*.parquet"
    distinct, instances = duckdb.execute(
        f"select count(*), count(distinct instance_id) from read_parquet('{glob}', hive_partitioning=true)"
    ).fetchall()[0]
    with_trajectory = sum(1 for patch in patches if patch.trajectory is not None)
    print(f"{len(patches)} patches, {with_trajectory} with a trajectory")
    print(f"{distinct} distinct patches over {instances} instances")


if __name__ == "__main__":
    main()
