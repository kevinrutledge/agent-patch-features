"""Build cross-validation folds for all thesis models from PatchDiff labels on the 877 resolved patches.

Splits are written to the committed files ``folds/grouped.csv``, ``folds/repo.csv``, and ``folds/agent.csv`` before
any model is scored so folds cannot be chosen after a result. The main split keeps every patch for a SWE-bench issue
in one fold because each issue appears up to three times, once per agent, and splitting it would leak the issue, while
the other two splits leave one repository or one agent out.
"""

import csv
import io
from pathlib import Path

import duckdb
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from patches import DERIVED

__all__ = ["FOLDS", "N_SPLITS", "SEEDS", "corpus", "grouped_folds", "leave_one_out", "main", "render"]

FOLDS = Path("folds")
N_SPLITS = 5
SEEDS = range(5)


def corpus() -> list[dict]:
    """Return every labeled patch with its repository, PatchDiff wrong label, and stale flag. Six rows are stale positives
    labeled wrong by PatchDiff whose stored patch fails its own graded tests on regrading, so they were never plausible
    and the main comparison excludes them.
    """
    query = f"""
        select l.submission, l.instance_id, split_part(l.instance_id, '__', 1) as repo, l.patchdiff_wrong as wrong,
               coalesce(l.patchdiff_wrong and not r.resolved, false) as stale
        from '{DERIVED}/patchdiff_labels.parquet' l
        left join '{DERIVED}/regrade.parquet' r using (submission, instance_id)
        order by l.submission, l.instance_id
    """
    columns = ["submission", "instance_id", "repo", "wrong", "stale"]
    return [dict(zip(columns, values, strict=True)) for values in duckdb.execute(query).fetchall()]


def grouped_folds(rows: list[dict], seed: int) -> list[int]:
    """Assign each row to one of five folds, stratified on the wrong label so each fold gets a similar share of positives,
    with every patch for an issue in the same fold and the split reproduced by the seed.
    """
    labels = np.array([row["wrong"] for row in rows])
    groups = np.array([row["instance_id"] for row in rows])
    folds = [0] * len(rows)
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold, (_, test) in enumerate(splitter.split(np.zeros(len(rows)), labels, groups)):
        for index in test:
            folds[index] = fold
    return folds


def leave_one_out(rows: list[dict], key: str) -> list[int]:
    """Assign each row's fold to the index of its ``key`` value (a repository or an agent) in sorted order, one fold per value."""
    values = sorted({row[key] for row in rows})
    return [values.index(row[key]) for row in rows]


def render(rows: list[dict], columns: dict[str, list[int]]) -> str:
    """Format the fold table as CSV text, one row per patch and one column per fold assignment, so tests can compare the
    committed file against a rebuild.
    """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["submission", "instance_id", *columns])
    for index, row in enumerate(rows):
        writer.writerow([row["submission"], row["instance_id"], *(folds[index] for folds in columns.values())])
    return out.getvalue()


def main() -> None:
    rows = corpus()
    FOLDS.mkdir(exist_ok=True)
    grouped = {f"repeat_{seed}": grouped_folds(rows, seed) for seed in SEEDS}
    (FOLDS / "grouped.csv").write_text(render(rows, grouped))
    (FOLDS / "repo.csv").write_text(render(rows, {"fold": leave_one_out(rows, "repo")}))
    (FOLDS / "agent.csv").write_text(render(rows, {"fold": leave_one_out(rows, "submission")}))
    print(
        f"{len(rows)} patches, {sum(row['wrong'] for row in rows)} positives, {sum(row['stale'] for row in rows)} stale"
    )


if __name__ == "__main__":
    main()
