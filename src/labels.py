"""Join PatchDiff's published RQ1 labels (Zenodo 10.5281/zenodo.17074796) to the 877 pilot patches.

Extracts the local 7z archive if needed and marks a patch wrong only when PatchDiff tagged
its test difference as ``functionality`` rather than ``coding_conventions``; running the
developer test suites ourselves lives in ``fullsuite.py`` and ``replicate.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import py7zr
import pyarrow as pa
import pyarrow.parquet as pq

from patches import DERIVED, normalize_patch_text

__all__ = [
    "TOOLS",
    "label_rows",
    "main",
]

ARCHIVE = Path("data/raw/zenodo/PatchDiff_0908.7z")
EXTRACTED = Path("data/raw/patchdiff")
PACKAGE = EXTRACTED / "PatchDiff"

TOOLS = {
    "CodeStory": "20241221_codestory_midwit_claude-3-5-sonnet_swe-search",
    "LearnByInteract": "20250110_learn_by_interact_claude3.5",
    "OpenHands": "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
}
# OpenHands's prediction directory inside the Zenodo package carries a ``_verified`` suffix.
PREDS = {
    "CodeStory": "20241221_codestory_midwit_claude-3-5-sonnet_swe-search",
    "LearnByInteract": "20250110_learn_by_interact_claude3.5",
    "OpenHands": "20241029_OpenHands-CodeAct-2.1-sonnet-20241022_verified",
}


def label_rows(tool: str, runall: dict[str, dict[str, Any]], resolved: list[str]) -> list[dict[str, Any]]:
    """Build one label record per resolved instance of ``tool``.

    Instances absent from ``runall`` had no failing developer test and are labeled correct;
    only ``functionality`` differences count as wrong, excluding style-only ``coding_conventions``.
    """
    rows: list[dict[str, Any]] = []

    for instance in resolved:
        result = runall.get(instance)
        difference: str | None = None
        failing_tests: list[str] = []
        if result is not None:
            difference = result["difference"]
            failing_tests = result["oracle_pass_model_fail"]

        rows.append(
            {
                "submission": TOOLS[tool],
                "instance_id": instance,
                "patchdiff_wrong": difference == "functionality",
                "patchdiff_difference": difference,
                "patchdiff_failing_tests": failing_tests,
            }
        )

    return rows


def load_tool_predictions(tool_dir: Path) -> dict[str, str]:
    """Read normalized model patches from PatchDiff's ``all_preds.jsonl`` for one tool."""
    predictions: dict[str, str] = {}
    with (tool_dir / "all_preds.jsonl").open() as handle:
        for line in handle:
            pred = json.loads(line)
            predictions[pred["instance_id"]] = normalize_patch_text(pred["model_patch"])

    return predictions


def main() -> None:
    if not PACKAGE.exists():
        with py7zr.SevenZipFile(ARCHIVE) as archive:
            archive.extractall(EXTRACTED)

    rows: list[dict[str, Any]] = []
    same_text = 0
    patch_glob = f"{DERIVED}/patches/**/*.parquet"

    with duckdb.connect() as conn:
        for tool, submission in TOOLS.items():
            runall = json.loads((PACKAGE / "results" / f"RQ1_{tool}_runall.json").read_text())
            tool_dir = PACKAGE / "data" / "tool_results" / PREDS[tool]
            resolved = json.loads((tool_dir / "results.json").read_text())["resolved"]

            unmatched = set(runall) - set(resolved)
            if unmatched:
                raise ValueError(f"{tool} labels instances it did not resolve: {sorted(unmatched)}")

            rows.extend(label_rows(tool, runall, resolved))
            predictions = load_tool_predictions(tool_dir)
            stored = conn.execute(
                f"select instance_id, patch from read_parquet('{patch_glob}', hive_partitioning=true)"
                f" where submission = '{submission}'"
            ).fetchall()
            same_text += sum(1 for instance, patch in stored if predictions.get(instance) == patch)

        labels_path = DERIVED / "patchdiff_labels.parquet"
        pq.write_table(pa.Table.from_pylist(rows), labels_path)

        summary = conn.execute(
            f"""
            select
                l.submission,
                count(p.instance_id) as joined,
                count(*) as labeled,
                sum(l.patchdiff_wrong::int) as wrong
            from '{labels_path}' l
            left join read_parquet('{patch_glob}', hive_partitioning=true) p using (submission, instance_id)
            group by l.submission
            order by l.submission
            """
        ).fetchall()

    for submission, joined, labeled, wrong in summary:
        print(f"{submission}: {wrong} wrong of {labeled} labeled, {joined} joined to the patch table")

    total_wrong = sum(row[3] for row in summary)
    total_labeled = sum(row[2] for row in summary)
    print(
        f"{total_wrong} wrong of {total_labeled}, {total_wrong / total_labeled:.2%}; "
        f"{same_text} patches byte-identical to PatchDiff's copy"
    )


if __name__ == "__main__":
    main()
