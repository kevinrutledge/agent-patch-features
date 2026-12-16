"""Select which SWE-bench Verified submissions join the labeled corpus before downloading patches.

Inventories local submission metadata, records bucket object counts in ``corpus/bucket.csv``,
and writes the deterministic selection table to ``corpus/selection.csv``; downloading and
validating per-patch artifacts lives in ``contract.py``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from counts import VERIFIED
from patches import list_keys

__all__ = [
    "BUCKET",
    "BUCKET_ROOT",
    "COUNTS",
    "FAMILIES",
    "LABELED",
    "MODELS",
    "SELECTION",
    "family",
    "inventory",
    "main",
    "named_models",
    "read_bucket",
    "render",
    "select",
]

COUNTS = Path("data/derived/counts.json")
SELECTION = Path("corpus/selection.csv")
MODELS = Path("corpus/models.csv")
BUCKET = Path("corpus/bucket.csv")
BUCKET_ROOT = "s3://swe-bench-submissions/"
FAMILIES = ["anthropic", "openai", "google", "open_weight"]
OPEN_WEIGHT = (
    "qwen",
    "deepseek",
    "kimi",
    "glm",
    "minimax",
    "devstral",
    "llama",
    "deepswe",
    "frog",
    "mcts",
    "swe-rl",
)
EMBEDDINGS = ("embed",)

# PatchDiff already labeled these three submissions, so including them costs nothing and keeps the
# pilot inside the corpus. OpenHands omits its model tag, and all three ran Claude 3.5 Sonnet.
LABELED = {
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022": "anthropic",
    "20241221_codestory_midwit_claude-3-5-sonnet_swe-search": "anthropic",
    "20250110_learn_by_interact_claude3.5": "anthropic",
}

SELECTION_COLUMNS = [
    "entry",
    "family",
    "family_note",
    "models",
    "attempts",
    "resolved",
    "trajs",
    "logs",
    "process",
    "excluded",
    "selected",
]

# Keep bucket listing concurrency modest so S3 ListObjectsV2 calls across 100+ prefixes do not throttle.
BUCKET_WORKERS = 8


def family(model: str) -> str | None:
    """Map a model name to its vendor family, ``embedding`` for retrieval models, or ``None``."""
    name = model.lower()
    if any(word in name for word in EMBEDDINGS):
        return "embedding"
    if "claude" in name:
        return "anthropic"
    if "gpt" in name or name.split("/")[-1][:2] in ("o1", "o3", "o4"):
        return "openai"
    if "gemini" in name:
        return "google"
    if any(word in name for word in OPEN_WEIGHT):
        return "open_weight"

    return None


def resolve_entry_family(
    entry_name: str,
    models: list[Any],
    override: dict[str, str] | None,
) -> tuple[list[Any], str | None, str]:
    """Return resolved model list, single vendor family (or ``None``), and explanation note."""
    if not models and override:
        resolved_models: list[Any] = [override["model"]]
        if override["family"] == "mixed":
            families: set[str | None] = {"mixed", "several"}
        else:
            families = {override["family"]}
    else:
        resolved_models = models
        families = {family(str(model)) for model in resolved_models} - {"embedding"}

    if entry_name in LABELED:
        chosen_family: str | None = LABELED[entry_name]
    elif len(families) == 1:
        chosen_family = next(iter(families))
    else:
        chosen_family = None

    if not resolved_models:
        note = "no model named"
    elif chosen_family is None:
        note = "models from several families or an unlisted vendor"
    else:
        note = ""

    return resolved_models, chosen_family, note


def exclusion_reason(
    entry_name: str,
    trajs: str | None,
    resolved_count: int,
    bucket_counts: dict[str, str] | None,
) -> str:
    """Return why an entry cannot be labeled, or ``""`` when it is eligible."""
    if entry_name in LABELED:
        return ""
    if not trajs:
        return "no trajectories"
    if resolved_count == 0:
        return "no resolved instances recorded"
    if bucket_counts is not None and int(bucket_counts["logs_objects"]) == 0:
        return "no logs in the bucket"

    return ""


def inventory(
    verified: Path,
    resolved: dict[str, int],
    named: dict[str, dict[str, str]] | None = None,
    bucket: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Build one inventory row per submission with family assignment, asset paths, and exclusion reason.

    Keeps labelability (missing trajectories, zero resolved, or empty bucket logs) separate from
    whether the submission's model family is single-vendor and eligible for leave-one-model-out folds.
    """
    entry_dirs = sorted(path for path in verified.iterdir() if (path / "metadata.yaml").exists())
    named_overrides = named or {}
    bucket_map = bucket or {}
    rows: list[dict[str, Any]] = []

    for entry in entry_dirs:
        meta = yaml.safe_load((entry / "metadata.yaml").read_text()) or {}
        tags = meta.get("tags") or {}
        raw_models = tags.get("model") or []
        models = raw_models if isinstance(raw_models, list) else [raw_models]

        resolved_models, chosen_family, family_note = resolve_entry_family(
            entry.name,
            models,
            named_overrides.get(entry.name),
        )

        assets = meta.get("assets") or {}
        trajs = assets.get("trajs")
        logs = assets.get("logs")
        attempts = str((tags.get("system") or {}).get("attempts"))
        resolved_count = resolved.get(entry.name, 0)
        bucket_counts = bucket_map.get(entry.name)
        reason = exclusion_reason(entry.name, trajs, resolved_count, bucket_counts)
        has_process = bucket_counts is None or int(bucket_counts["trajs_objects"]) > 0

        rows.append(
            {
                "entry": entry.name,
                "family": chosen_family or "",
                "family_note": family_note,
                "models": ";".join(str(model) for model in resolved_models),
                "attempts": attempts,
                "resolved": resolved_count,
                "trajs": trajs or "",
                "logs": logs or "",
                "process": int(has_process),
                "excluded": reason,
            }
        )

    return rows


def named_models(path: Path = MODELS) -> dict[str, dict[str, str]]:
    """Read manual model overrides from ``corpus/models.csv`` for entries whose metadata omits them."""
    with path.open() as handle:
        return {row["entry"]: row for row in csv.DictReader(handle)}


def is_selected_row(row: dict[str, Any]) -> bool:
    """Return whether a single inventory row joins the labeling corpus."""
    if row["entry"] in LABELED:
        return True
    return row["attempts"] == "1" and not row["excluded"] and row["resolved"] > 0


def select(rows: list[dict[str, Any]]) -> list[str]:
    """Return sorted entry names for all labelable single-attempt submissions plus ``LABELED``."""
    return sorted(row["entry"] for row in rows if is_selected_row(row))


def render(rows: list[dict[str, Any]], chosen: list[str]) -> str:
    """Serialize ``rows`` with a ``selected`` flag as LF-delimited CSV."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=SELECTION_COLUMNS, lineterminator="\n")
    writer.writeheader()

    chosen_set = set(chosen)
    for row in rows:
        writer.writerow({**row, "selected": int(row["entry"] in chosen_set)})

    return buffer.getvalue()


def count_objects(url: str) -> int:
    """Return the S3 object count under ``url``, or ``0`` if ``url`` points outside ``BUCKET_ROOT``."""
    if not url.startswith(BUCKET_ROOT):
        return 0

    prefix = url.removeprefix(BUCKET_ROOT).rstrip("/") + "/"
    return len(list_keys(prefix))


def count_entry_objects(row: dict[str, Any]) -> tuple[int, int]:
    """Return ``(trajs_objects, logs_objects)`` for one submission inventory row."""
    return count_objects(row["trajs"]), count_objects(row["logs"])


def check_bucket(rows: list[dict[str, Any]]) -> str:
    """Count S3 trajectory and log objects for every candidate submission and render CSV."""
    candidates = [row for row in rows if row["trajs"] or row["logs"]]

    with ThreadPoolExecutor(max_workers=BUCKET_WORKERS) as pool:
        counted = list(pool.map(count_entry_objects, candidates))

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["entry", "trajs_objects", "logs_objects"])
    for row, (trajs_count, logs_count) in zip(candidates, counted, strict=True):
        writer.writerow([row["entry"], trajs_count, logs_count])

    return buffer.getvalue()


def read_bucket(path: Path = BUCKET) -> dict[str, dict[str, str]]:
    """Read cached S3 object counts from ``corpus/bucket.csv``."""
    with path.open() as handle:
        return {row["entry"]: row for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-bucket",
        action="store_true",
        help="list the bucket again and rewrite corpus/bucket.csv",
    )
    args = parser.parse_args()

    resolved = json.loads(COUNTS.read_text())["resolved_per_submission"]
    if args.check_bucket or not BUCKET.exists():
        BUCKET.parent.mkdir(exist_ok=True)
        BUCKET.write_text(check_bucket(inventory(VERIFIED, resolved, named_models())))

    rows = inventory(VERIFIED, resolved, named_models(), read_bucket())
    chosen = select(rows)
    SELECTION.parent.mkdir(exist_ok=True)
    SELECTION.write_text(render(rows, chosen))

    chosen_set = set(chosen)
    by_family: dict[str, int] = {}
    for row in rows:
        if row["entry"] not in chosen_set:
            continue
        family_name = row["family"] or "no model fold"
        by_family[family_name] = by_family.get(family_name, 0) + row["resolved"]

    print(f"{len(chosen)} entries, {sum(by_family.values())} patches, by family {by_family}")


if __name__ == "__main__":
    main()
