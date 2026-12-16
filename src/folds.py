"""Build committed cross-validation fold tables for the 877 pilot patches.

Writes deterministic ``folds/grouped.csv`` (issue-grouped 5-fold CV across 5 seeds),
``folds/repo.csv`` (leave-one-repository-out), and ``folds/agent.csv`` (leave-one-agent-out)
before any model runs; training and scoring models live in ``compare.py``.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from patches import DERIVED

__all__ = [
    "FOLDS",
    "N_SPLITS",
    "SEEDS",
    "corpus",
    "grouped_folds",
    "leave_one_out",
    "main",
    "render",
]

FOLDS = Path("folds")
N_SPLITS = 5
SEEDS = range(5)


def corpus() -> list[dict[str, Any]]:
    """Return every labeled pilot patch with repository, wrong label, and stale-regrade flag.

    Six PatchDiff positives fail their own graded tests on regrading and are flagged ``stale``
    so the primary model comparison excludes them.
    """
    query = f"""
        select
            l.submission,
            l.instance_id,
            split_part(l.instance_id, '__', 1) as repo,
            l.patchdiff_wrong as wrong,
            coalesce(l.patchdiff_wrong and not r.resolved, false) as stale
        from '{DERIVED}/patchdiff_labels.parquet' l
        left join '{DERIVED}/regrade.parquet' r using (submission, instance_id)
        order by l.submission, l.instance_id
    """
    columns = ["submission", "instance_id", "repo", "wrong", "stale"]
    with duckdb.connect() as conn:
        raw_rows = conn.execute(query).fetchall()
    return [dict(zip(columns, values, strict=True)) for values in raw_rows]


def grouped_folds(rows: list[dict[str, Any]], seed: int) -> list[int]:
    """Assign each row to one of ``N_SPLITS`` stratified folds keeping each ``instance_id`` together."""
    labels = np.array([row["wrong"] for row in rows])
    groups = np.array([row["instance_id"] for row in rows])
    assignments = [0] * len(rows)
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold_index, (_, test_indices) in enumerate(splitter.split(np.zeros(len(rows)), labels, groups)):
        for row_index in test_indices:
            assignments[row_index] = fold_index
    return assignments


def leave_one_out(rows: list[dict[str, Any]], key: str) -> list[int]:
    """Assign each row the sorted index of its ``key`` value so each group forms one held-out fold."""
    unique_values = sorted({row[key] for row in rows})
    return [unique_values.index(row[key]) for row in rows]


def render(rows: list[dict[str, Any]], columns: dict[str, list[int]]) -> str:
    """Serialize ``rows`` and fold assignment ``columns`` as LF-delimited CSV."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["submission", "instance_id", *columns])
    for index, row in enumerate(rows):
        fold_values = [assignments[index] for assignments in columns.values()]
        writer.writerow([row["submission"], row["instance_id"], *fold_values])
    return buffer.getvalue()


def main() -> None:
    rows = corpus()
    FOLDS.mkdir(exist_ok=True)
    grouped = {f"repeat_{seed}": grouped_folds(rows, seed) for seed in SEEDS}
    (FOLDS / "grouped.csv").write_text(render(rows, grouped))
    (FOLDS / "repo.csv").write_text(render(rows, {"fold": leave_one_out(rows, "repo")}))
    (FOLDS / "agent.csv").write_text(render(rows, {"fold": leave_one_out(rows, "submission")}))
    positives = sum(row["wrong"] for row in rows)
    stale = sum(row["stale"] for row in rows)
    print(f"{len(rows)} patches, {positives} positives, {stale} stale")


if __name__ == "__main__":
    main()
