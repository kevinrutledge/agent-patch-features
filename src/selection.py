"""Fixes which SWE-bench Verified submissions join the labeled corpus, before any is downloaded or labeled.

Each model family gets an equal share of the target, so the leave-one-model-out split has more than one family to hold
out. A family with fewer patches than its share gives all it has and the rest is spread over the others. Whole
submissions are drawn so each harness stays intact, single-attempt entries before the rest, in an order fixed by the
seed. `corpus/selection.csv` is committed, so the draw exists before any label does.
"""

import argparse
import csv
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from counts import VERIFIED
from patches import list_keys

__all__ = [
    "FAMILIES",
    "MODELS",
    "SELECTION",
    "TARGET",
    "family",
    "inventory",
    "main",
    "named_models",
    "render",
    "select",
]

COUNTS = Path("data/derived/counts.json")
SELECTION = Path("corpus/selection.csv")
MODELS = Path("corpus/models.csv")
BUCKET = Path("corpus/bucket.csv")
BUCKET_ROOT = "s3://swe-bench-submissions/"
TARGET = 12800
SEED = 20261129
FAMILIES = ["anthropic", "openai", "google", "open_weight"]
OPEN_WEIGHT = ("qwen", "deepseek", "kimi", "glm", "minimax", "devstral", "llama", "deepswe", "frog", "mcts", "swe-rl")
EMBEDDINGS = ("embed",)
# PatchDiff already labeled these three, so they cost nothing and keep the pilot inside the corpus. OpenHands names no
# model in its metadata, and the record shows all three ran Claude 3.5 Sonnet.
LABELED = {
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022": "anthropic",
    "20241221_codestory_midwit_claude-3-5-sonnet_swe-search": "anthropic",
    "20250110_learn_by_interact_claude3.5": "anthropic",
}


def family(model: str) -> str | None:
    """The vendor family a model name belongs to, "embedding" for a retrieval model beside the generator, or None."""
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


def inventory(
    verified: Path,
    resolved: dict[str, int],
    named: dict[str, dict] | None = None,
    bucket: dict[str, dict] | None = None,
) -> list[dict]:
    """One row per submission with its family, models, attempts, resolved count, and trajectories, and the reason it is
    left out: no trajectories, no model named, or models from several families or an unlisted vendor."""
    rows = []
    for entry in sorted(path for path in verified.iterdir() if (path / "metadata.yaml").exists()):
        meta = yaml.safe_load((entry / "metadata.yaml").read_text()) or {}
        tags = meta.get("tags") or {}
        models = tags.get("model") or []
        if not isinstance(models, list):
            models = [models]
        override = (named or {}).get(entry.name)
        if not models and override:
            models = [override["model"]]
            families = {override["family"]} if override["family"] != "mixed" else {"mixed", "several"}
        else:
            families = {family(str(model)) for model in models} - {"embedding"}
        trajs = (meta.get("assets") or {}).get("trajs")
        logs = (meta.get("assets") or {}).get("logs")
        attempts = str((tags.get("system") or {}).get("attempts"))
        chosen_family = LABELED.get(entry.name) or (families.pop() if len(families) == 1 else None)
        reason = ""
        if entry.name in LABELED:
            reason = ""
        elif not trajs:
            reason = "no trajectories"
        elif not models:
            reason = "no model named"
        elif chosen_family is None:
            reason = "models from several families or an unlisted vendor"
        elif bucket is not None and entry.name in bucket and int(bucket[entry.name]["trajs_objects"]) == 0:
            reason = "no trajectories in the bucket"
        elif bucket is not None and entry.name in bucket and int(bucket[entry.name]["logs_objects"]) == 0:
            reason = "no logs in the bucket"
        rows.append(
            {
                "entry": entry.name,
                "family": chosen_family or "",
                "models": ";".join(str(model) for model in models),
                "attempts": attempts,
                "resolved": resolved.get(entry.name, 0),
                "trajs": trajs or "",
                "logs": logs or "",
                "excluded": reason,
            }
        )
    return rows


def named_models(path: Path = MODELS) -> dict[str, dict]:
    """The model for each entry whose metadata names none, read from its README or its own name, with the source kept
    beside it in `corpus/models.csv`."""
    with path.open() as handle:
        return {row["entry"]: row for row in csv.DictReader(handle)}


def select(rows: list[dict], target: int = TARGET, seed: int = SEED) -> list[str]:
    """The submissions drawn for the corpus, whole, by family quota, labeled entries first, then single-attempt ones."""
    generator = random.Random(seed)
    pools: dict[str, list[dict]] = {name: [] for name in FAMILIES}
    for row in rows:
        if not row["excluded"] and row["family"] in pools and row["resolved"] > 0:
            pools[row["family"]].append(row)
    for name in FAMILIES:
        shuffled = sorted(pools[name], key=lambda row: row["entry"])
        generator.shuffle(shuffled)
        pools[name] = sorted(shuffled, key=lambda row: (row["entry"] not in LABELED, row["attempts"] != "1"))
    quotas = {name: target // len(FAMILIES) for name in FAMILIES}
    available = {name: sum(row["resolved"] for row in pools[name]) for name in FAMILIES}
    short = [name for name in FAMILIES if available[name] < quotas[name]]
    spare = sum(quotas[name] - available[name] for name in short)
    full = [name for name in FAMILIES if name not in short]
    for name in short:
        quotas[name] = available[name]
    for name in full:
        quotas[name] += spare // len(full)
    chosen = []
    for name in FAMILIES:
        total = 0
        for row in pools[name]:
            if total + row["resolved"] <= quotas[name]:
                chosen.append(row["entry"])
                total += row["resolved"]
    return sorted(chosen)


def render(rows: list[dict], chosen: list[str]) -> str:
    """The inventory as CSV with a selected column, so a test can compare the committed file with a rebuild."""
    out = io.StringIO()
    columns = ["entry", "family", "models", "attempts", "resolved", "trajs", "logs", "excluded", "selected"]
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    picked = set(chosen)
    for row in rows:
        writer.writerow({**row, "selected": int(row["entry"] in picked)})
    return out.getvalue()


def count_objects(url: str) -> int:
    """The number of objects under an asset path in the public bucket, or 0 for a path outside it."""
    if not url.startswith(BUCKET_ROOT):
        return 0
    return len(list_keys(url.removeprefix(BUCKET_ROOT).rstrip("/") + "/"))


def check_bucket(rows: list[dict]) -> str:
    """Each candidate's trajectory and log object counts as CSV, since metadata can name an asset path the bucket holds
    nothing under, and a submission with no logs has no graded patch to label or check."""
    candidates = [row for row in rows if not row["excluded"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        counted = list(pool.map(lambda row: (count_objects(row["trajs"]), count_objects(row["logs"])), candidates))
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["entry", "trajs_objects", "logs_objects"])
    for row, (trajs, logs) in zip(candidates, counted, strict=True):
        writer.writerow([row["entry"], trajs, logs])
    return out.getvalue()


def read_bucket(path: Path = BUCKET) -> dict[str, dict]:
    with path.open() as handle:
        return {row["entry"]: row for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-bucket", action="store_true", help="list the bucket again and rewrite corpus/bucket.csv"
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
    by_family: dict[str, int] = {}
    for row in rows:
        if row["entry"] in chosen:
            by_family[row["family"]] = by_family.get(row["family"], 0) + row["resolved"]
    print(f"{len(chosen)} entries, {sum(by_family.values())} patches, by family {by_family}")


if __name__ == "__main__":
    main()
