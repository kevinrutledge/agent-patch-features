"""Score interpretable feature tables against a churn-only baseline on the committed folds.

Fits L2 logistic regression with nested issue-grouped CV for ``C`` selection, computes
out-of-fold average precision, top-10% recall, and ROC-AUC with issue-clustered bootstrap
intervals, and tests paired gains over churn; fold generation lives in ``folds.py`` and
feature extraction lives in ``features.py``, ``shape.py``, and ``process.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from typing import Any

import duckdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from folds import FOLDS, corpus
from patches import DERIVED

__all__ = [
    "BOOTSTRAPS",
    "C_GRID",
    "REVIEW_SHARE",
    "fit_predict",
    "load_features",
    "main",
    "out_of_fold",
    "paired_difference",
    "recall_at",
    "resamples",
    "score",
    "transform",
]

# Regularization grid (10^-3 to 10^3 in half-decade steps) tuned inside each training fold.
C_GRID = np.logspace(-3, 3, 13)
INNER_SPLITS = 5
MAX_ITER = 1000

REVIEW_SHARE = 0.10
BOOTSTRAPS = 2000
PERCENTILE_BOUNDS = [2.5, 97.5]

KEYS = {"submission", "instance_id", "patch_sha"}
TABLES = {"diff": "features_diff", "shape": "features_shape", "process": "features_process"}
COMBINED = {
    "churn+shape": ["churn", "shape"],
    "churn+process": ["churn", "process"],
    "churn+all": ["churn", "diff", "shape", "process"],
}


def transform(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply ``log1p`` and training-fold z-scoring to non-negative feature matrices.

    Raises ``ValueError`` when any entry in ``train`` or ``test`` is negative.
    """
    if (train < 0).any() or (test < 0).any():
        raise ValueError("log1p needs non-negative features")

    train_log = np.log1p(train)
    test_log = np.log1p(test)
    mean = train_log.mean(axis=0)
    spread = train_log.std(axis=0)
    # Guard constant columns against division by zero so they map cleanly to 0.
    spread[spread == 0] = 1.0

    return (train_log - mean) / spread, (test_log - mean) / spread


def inner_cv_log_loss(
    features_train: np.ndarray,
    labels_train: np.ndarray,
    groups_train: np.ndarray,
    inverse_reg: float,
    inner_cv: StratifiedGroupKFold,
) -> float:
    """Evaluate one regularization strength ``C`` by issue-grouped inner CV log loss."""
    inner_predictions = np.zeros(len(labels_train))

    for inner_train, inner_test in inner_cv.split(features_train, labels_train, groups_train):
        train_scaled, test_scaled = transform(features_train[inner_train], features_train[inner_test])
        model = LogisticRegression(C=inverse_reg, max_iter=MAX_ITER).fit(train_scaled, labels_train[inner_train])
        inner_predictions[inner_test] = model.predict_proba(test_scaled)[:, 1]

    return float(log_loss(labels_train, inner_predictions, labels=[0, 1]))


def fit_predict(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    train_mask: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Tune ``C`` via issue-grouped inner CV on ``train_mask`` and predict probabilities on held-out rows."""
    test_mask = ~train_mask
    inner_cv = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)
    features_train = features[train_mask]
    labels_train = labels[train_mask]
    groups_train = groups[train_mask]

    losses = [
        inner_cv_log_loss(features_train, labels_train, groups_train, float(inverse_reg), inner_cv)
        for inverse_reg in C_GRID
    ]
    best_c = float(C_GRID[int(np.argmin(losses))])

    train_scaled, test_scaled = transform(features_train, features[test_mask])
    model = LogisticRegression(C=best_c, max_iter=MAX_ITER).fit(train_scaled, labels_train)
    return np.asarray(model.predict_proba(test_scaled)[:, 1], dtype=float)


def out_of_fold(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Return pooled held-out probabilities across every fold in ``folds``.

    Predictions are pooled before scoring because four repositories have zero wrong patches,
    leaving per-fold average precision undefined on those folds.
    """
    predicted = np.zeros(len(labels))

    for fold in np.unique(folds):
        train_mask = folds != fold
        predicted[~train_mask] = fit_predict(features, labels, groups, train_mask, seed)

    return predicted


def recall_at(scores: np.ndarray, labels: np.ndarray, share: float = REVIEW_SHARE) -> float:
    """Return positive recall inside the top ``share`` fraction of ``scores``, breaking ties by row order."""
    order = np.lexsort((np.arange(len(scores)), -scores))
    cutoff = math.ceil(share * len(scores))
    reviewed = order[:cutoff]

    return float(labels[reviewed].sum() / labels.sum())


def resamples(labels: np.ndarray, groups: np.ndarray, seed: int) -> list[np.ndarray]:
    """Draw ``BOOTSTRAPS`` issue-clustered index arrays, dropping resamples with zero positives."""
    generator = np.random.default_rng(seed)
    group_names, inverse_indices = np.unique(groups, return_inverse=True)
    rows_by_group = [np.flatnonzero(inverse_indices == group_index) for group_index in range(len(group_names))]

    drawn_sets: list[np.ndarray] = []
    for _ in range(BOOTSTRAPS):
        drawn_groups = generator.integers(0, len(group_names), len(group_names))
        sample_indices = np.concatenate([rows_by_group[group_index] for group_index in drawn_groups])
        # Average precision is undefined when a resample draws no positive rows.
        if labels[sample_indices].sum() == 0:
            continue
        drawn_sets.append(sample_indices)

    return drawn_sets


def score(scores: np.ndarray, labels: np.ndarray, groups: np.ndarray, seed: int = 0) -> dict[str, Any]:
    """Compute average precision and top-10% recall with 95% issue-bootstrap intervals, plus ROC-AUC."""
    drawn_sets = resamples(labels, groups, seed)
    precision_draws = [average_precision_score(labels[indices], scores[indices]) for indices in drawn_sets]
    recall_draws = [recall_at(scores[indices], labels[indices]) for indices in drawn_sets]
    precision_interval = [float(value) for value in np.percentile(precision_draws, PERCENTILE_BOUNDS)]
    recall_interval = [float(value) for value in np.percentile(recall_draws, PERCENTILE_BOUNDS)]

    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "average_precision_95": precision_interval,
        "recall_top_10": recall_at(scores, labels),
        "recall_top_10_95": recall_interval,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "base_rate": float(labels.mean()),
    }


def paired_difference(
    baseline: np.ndarray,
    candidate: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int = 0,
) -> dict[str, float | bool]:
    """Test whether ``candidate`` beats ``baseline`` in average precision via issue-clustered bootstrap."""
    differences = [
        average_precision_score(labels[indices], candidate[indices])
        - average_precision_score(labels[indices], baseline[indices])
        for indices in resamples(labels, groups, seed)
    ]
    low, high = np.percentile(differences, PERCENTILE_BOUNDS)
    observed = average_precision_score(labels, candidate) - average_precision_score(labels, baseline)

    return {
        "difference": float(observed),
        "low": float(low),
        "high": float(high),
        "adds": bool(low > 0),
    }


def load_folds(split: str) -> dict[tuple[str, str], list[int]]:
    """Read committed fold indices for ``split`` keyed by ``(submission, instance_id)``."""
    with (FOLDS / f"{split}.csv").open() as handle:
        reader = csv.reader(handle)
        next(reader)
        return {(row[0], row[1]): [int(value) for value in row[2:]] for row in reader}


def load_features(model: str, rows: list[dict[str, Any]]) -> np.ndarray:
    """Load the numeric feature matrix for ``model`` aligned to ``rows``."""
    if model in COMBINED:
        parts = [load_features(part, rows) for part in COMBINED[model]]
        return np.hstack(parts)

    with duckdb.connect() as conn:
        if model == "churn":
            query = f"select submission, instance_id, la + ld from '{DERIVED}/features_diff.parquet'"
        else:
            table_path = DERIVED / f"{TABLES[model]}.parquet"
            schema_rows = conn.execute(f"describe select * from '{table_path}'").fetchall()
            feature_columns = [name for name, *_ in schema_rows if name not in KEYS]
            query = f"select submission, instance_id, {', '.join(feature_columns)} from '{table_path}'"
        raw_values = conn.execute(query).fetchall()

    values_by_key = {(row[0], row[1]): [float(value) for value in row[2:]] for row in raw_values}
    return np.array([values_by_key[(row["submission"], row["instance_id"])] for row in rows])


def predictions(model: str, split: str, rows: list[dict[str, Any]]) -> np.ndarray:
    """Average out-of-fold predicted probabilities for ``model`` across all repeats of ``split``."""
    features = load_features(model, rows)
    labels = np.array([row["wrong"] for row in rows], dtype=int)
    groups = np.array([row["instance_id"] for row in rows])
    assigned = load_folds(split)
    fold_matrix = np.array([assigned[(row["submission"], row["instance_id"])] for row in rows])

    repeats = [
        out_of_fold(features, labels, groups, fold_matrix[:, repeat], seed=repeat)
        for repeat in range(fold_matrix.shape[1])
    ]
    return np.asarray(np.mean(repeats, axis=0), dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["grouped", "repo", "agent"], required=True)
    parser.add_argument("--model", choices=["churn", *TABLES, *COMBINED], required=True)
    parser.add_argument("--positives", type=int, choices=[62, 68], default=62)
    args = parser.parse_args()

    rows = [row for row in corpus() if args.positives == 68 or not row["stale"]]
    labels = np.array([row["wrong"] for row in rows], dtype=int)
    groups = np.array([row["instance_id"] for row in rows])

    churn_scores = predictions("churn", args.split, rows)
    result: dict[str, Any] = {
        "split": args.split,
        "positives": int(labels.sum()),
        "patches": len(rows),
        "churn": score(churn_scores, labels, groups),
    }

    if args.model != "churn":
        candidate_scores = predictions(args.model, args.split, rows)
        result[args.model] = score(candidate_scores, labels, groups)
        result["paired"] = paired_difference(churn_scores, candidate_scores, labels, groups)

    out_path = DERIVED / f"compare_{args.model}_{args.split}_{args.positives}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
