"""Joins PatchDiff's per-patch RQ1 labels to the 877 patches, from the Zenodo archive (10.5281/zenodo.17074796).

`results/RQ1_<tool>_runall.json` lists every patch with at least one developer test that passed under gold and failed
under the patch after the flaky filter, and tags each `functionality` or `coding_conventions`. The paper counts only
`functionality` as wrong, since a code-quality test that fails on trailing whitespace says nothing about behavior. A
patch absent from the file is labeled correct.
"""

import json
from pathlib import Path

import duckdb
import py7zr
import pyarrow as pa
import pyarrow.parquet as pq

from patches import DERIVED, normalize_patch_text

__all__ = ["main", "TOOLS", "label_rows"]

ARCHIVE = Path("data/raw/zenodo/PatchDiff_0908.7z")
EXTRACTED = Path("data/raw/patchdiff")
PACKAGE = EXTRACTED / "PatchDiff"
TOOLS = {
    "CodeStory": "20241221_codestory_midwit_claude-3-5-sonnet_swe-search",
    "LearnByInteract": "20250110_learn_by_interact_claude3.5",
    "OpenHands": "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
}
PREDS = {
    "CodeStory": "20241221_codestory_midwit_claude-3-5-sonnet_swe-search",
    "LearnByInteract": "20250110_learn_by_interact_claude3.5",
    "OpenHands": "20241029_OpenHands-CodeAct-2.1-sonnet-20241022_verified",
}


def label_rows(tool: str, runall: dict[str, dict], resolved: list[str]) -> list[dict]:
    """One row per resolved instance of the tool, wrong when PatchDiff found a functionality difference."""
    rows = []
    for instance in resolved:
        result = runall.get(instance)
        difference = None
        failing: list[str] = []
        if result is not None:
            difference = result["difference"]
            failing = result["oracle_pass_model_fail"]
        rows.append(
            {
                "submission": TOOLS[tool],
                "instance_id": instance,
                "patchdiff_wrong": difference == "functionality",
                "patchdiff_difference": difference,
                "patchdiff_failing_tests": failing,
            }
        )
    return rows


def main() -> None:
    if not PACKAGE.exists():
        with py7zr.SevenZipFile(ARCHIVE) as archive:
            archive.extractall(EXTRACTED)
    rows = []
    same_text = 0
    for tool, submission in TOOLS.items():
        runall = json.loads((PACKAGE / "results" / f"RQ1_{tool}_runall.json").read_text())
        resolved = json.loads((PACKAGE / "data" / "tool_results" / PREDS[tool] / "results.json").read_text())[
            "resolved"
        ]
        missing = set(runall) - set(resolved)
        if missing:
            raise ValueError(f"{tool} labels instances it did not resolve: {sorted(missing)}")
        rows += label_rows(tool, runall, resolved)
        preds = {}
        for line in (PACKAGE / "data" / "tool_results" / PREDS[tool] / "all_preds.jsonl").read_text().splitlines():
            pred = json.loads(line)
            preds[pred["instance_id"]] = normalize_patch_text(pred["model_patch"])
        ours = duckdb.execute(
            f"select instance_id, patch from read_parquet('{DERIVED}/patches/**/*.parquet', hive_partitioning=true) where submission = '{submission}'"
        ).fetchall()
        same_text += sum(1 for instance, patch in ours if preds.get(instance) == patch)
    pq.write_table(pa.Table.from_pylist(rows), DERIVED / "patchdiff_labels.parquet")
    summary = duckdb.execute(
        f"""
        select l.submission, count(p.instance_id) as joined, count(*) as labeled, sum(l.patchdiff_wrong::int) as wrong
        from '{DERIVED}/patchdiff_labels.parquet' l
        left join read_parquet('{DERIVED}/patches/**/*.parquet', hive_partitioning=true) p using (submission, instance_id)
        group by l.submission order by l.submission
        """
    ).fetchall()
    for submission, joined, labeled, wrong in summary:
        print(f"{submission}: {wrong} wrong of {labeled} labeled, {joined} joined to the patch table")
    total_wrong = sum(row[3] for row in summary)
    total = sum(row[2] for row in summary)
    print(
        f"{total_wrong} wrong of {total}, {total_wrong / total:.2%}; {same_text} patches byte-identical to PatchDiff's copy"
    )


if __name__ == "__main__":
    main()
