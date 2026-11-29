"""Score a feature table against churn alone (lines added plus lines deleted) on the committed folds.

Models use logistic regression configured as in ``docs/model-choice.md``, evaluated primarily by average precision
because about 7% of patches are wrong, alongside recall when a reviewer checks the top 10% and ROC-AUC.
A table adds over churn only if the 95% bootstrap interval of the paired difference in average precision, resampled by
issue, excludes zero, a rule committed before the churn baseline was scored.
"""

import argparse
import csv
import json
import math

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
    "main",
    "out_of_fold",
    "paired_difference",
    "resamples",
    "recall_at",
    "score",
]

C_GRID = np.logspace(-3, 3, 13)
REVIEW_SHARE = 0.10
BOOTSTRAPS = 2000
KEYS = ["submission", "instance_id", "patch_sha"]
TABLES = {"diff": "features_diff", "shape": "features_shape", "process": "features_process"}
COMBINED = {
    "churn+shape": ["churn", "shape"],
    "churn+process": ["churn", "process"],
    "churn+all": ["churn", "diff", "shape", "process"],
}


def transform(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if (train < 0).any() or (test < 0).any():
        raise ValueError("log1p needs non-negative features")
    train, test = np.log1p(train), np.log1p(test)
    mean, spread = train.mean(axis=0), train.std(axis=0)
    spread[spread == 0] = 1.0
    return (train - mean) / spread, (test - mean) / spread


def fit_predict(x: np.ndarray, y: np.ndarray, groups: np.ndarray, train: np.ndarray, seed: int) -> np.ndarray:
    """Fit logistic regression on the training rows and return the probability that each held-out row is wrong. ``C`` is
    chosen from the grid by lowest log loss in issue-grouped inner cross-validation on the training rows only, so the
    held-out fold never informs the choice.
    """
    test = ~train
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    x_train, y_train, g_train = x[train], y[train], groups[train]
    losses = []
    for c in C_GRID:
        predicted = np.zeros(len(y_train))
        for inner_train, inner_test in inner.split(x_train, y_train, g_train):
            a, b = transform(x_train[inner_train], x_train[inner_test])
            model = LogisticRegression(C=c, max_iter=1000).fit(a, y_train[inner_train])
            predicted[inner_test] = model.predict_proba(b)[:, 1]
        losses.append(log_loss(y_train, predicted, labels=[0, 1]))
    best = C_GRID[int(np.argmin(losses))]
    a, b = transform(x_train, x[test])
    model = LogisticRegression(C=best, max_iter=1000).fit(a, y_train)
    return model.predict_proba(b)[:, 1]


def out_of_fold(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: np.ndarray, seed: int) -> np.ndarray:
    """Return one held-out prediction per row from the model fit on the other folds, pooling predictions across folds before
    scoring because four repositories have no wrong patch and per-fold average precision would be undefined there.
    """
    predicted = np.zeros(len(y))
    for fold in np.unique(folds):
        train = folds != fold
        predicted[~train] = fit_predict(x, y, groups, train, seed)
    return predicted


def recall_at(scores: np.ndarray, y: np.ndarray, share: float = REVIEW_SHARE) -> float:
    """Return the share of wrong patches captured in the top-scoring fraction a reviewer would check, breaking ties in row
    order so the result reproduces.
    """
    order = np.lexsort((np.arange(len(scores)), -scores))
    reviewed = order[: math.ceil(share * len(scores))]
    return float(y[reviewed].sum() / y.sum())


def resamples(y: np.ndarray, groups: np.ndarray, seed: int) -> list[np.ndarray]:
    """Return row indices for each bootstrap resample by drawing issues with replacement from one seeded generator so an
    issue's patches move together, and drop any resample with no wrong patch because average precision is undefined on it.
    The scores and the paired rule draw the same resamples from the same seed.
    """
    generator = np.random.default_rng(seed)
    names, members = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(members == group) for group in range(len(names))]
    drawn_sets = []
    for _ in range(BOOTSTRAPS):
        drawn = generator.integers(0, len(names), len(names))
        index = np.concatenate([rows_of[group] for group in drawn])
        if y[index].sum() == 0:
            continue
        drawn_sets.append(index)
    return drawn_sets


def score(scores: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> dict[str, float | list[float]]:
    """Compute average precision and recall in the top 10 percent, each with a 95 percent percentile interval over the issue
    resamples, plus ROC-AUC and the base rate.
    """
    drawn_sets = resamples(y, groups, seed)
    precision = [average_precision_score(y[index], scores[index]) for index in drawn_sets]
    recall = [recall_at(scores[index], y[index]) for index in drawn_sets]
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "average_precision_95": [float(value) for value in np.percentile(precision, [2.5, 97.5])],
        "recall_top_10": recall_at(scores, y),
        "recall_top_10_95": [float(value) for value in np.percentile(recall, [2.5, 97.5])],
        "roc_auc": float(roc_auc_score(y, scores)),
        "base_rate": float(y.mean()),
    }


def paired_difference(
    baseline: np.ndarray, candidate: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0
) -> dict[str, float | bool]:
    """Compute candidate minus baseline average precision with a 95% percentile interval from resampling issues with
    replacement so the three patches of an issue move together. Resamples with no wrong patch are skipped, and ``adds`` is
    true only when the interval's lower bound is above zero.
    """
    differences = [
        average_precision_score(y[index], candidate[index]) - average_precision_score(y[index], baseline[index])
        for index in resamples(y, groups, seed)
    ]
    low, high = np.percentile(differences, [2.5, 97.5])
    observed = average_precision_score(y, candidate) - average_precision_score(y, baseline)
    return {"difference": float(observed), "low": float(low), "high": float(high), "adds": bool(low > 0)}


def load_folds(split: str) -> dict[tuple[str, str], list[int]]:
    with (FOLDS / f"{split}.csv").open() as handle:
        reader = csv.reader(handle)
        next(reader)
        return {(row[0], row[1]): [int(value) for value in row[2:]] for row in reader}


def load_features(model: str, rows: list[dict]) -> np.ndarray:
    if model in COMBINED:
        return np.hstack([load_features(part, rows) for part in COMBINED[model]])
    if model == "churn":
        query = f"select submission, instance_id, la + ld from '{DERIVED}/features_diff.parquet'"
    else:
        table = DERIVED / f"{TABLES[model]}.parquet"
        columns = [
            name for name, *_ in duckdb.execute(f"describe select * from '{table}'").fetchall() if name not in KEYS
        ]
        query = f"select submission, instance_id, {', '.join(columns)} from '{table}'"
    values = {(row[0], row[1]): [float(value) for value in row[2:]] for row in duckdb.execute(query).fetchall()}
    return np.array([values[(row["submission"], row["instance_id"])] for row in rows])


def predictions(model: str, split: str, rows: list[dict]) -> np.ndarray:
    x = load_features(model, rows)
    y = np.array([row["wrong"] for row in rows], dtype=int)
    groups = np.array([row["instance_id"] for row in rows])
    assigned = load_folds(split)
    folds = np.array([assigned[(row["submission"], row["instance_id"])] for row in rows])
    repeats = [out_of_fold(x, y, groups, folds[:, repeat], seed=repeat) for repeat in range(folds.shape[1])]
    return np.mean(repeats, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["grouped", "repo", "agent"], required=True)
    parser.add_argument("--model", choices=["churn", *TABLES, *COMBINED], required=True)
    parser.add_argument("--positives", type=int, choices=[62, 68], default=62)
    args = parser.parse_args()
    rows = [row for row in corpus() if args.positives == 68 or not row["stale"]]
    y = np.array([row["wrong"] for row in rows], dtype=int)
    groups = np.array([row["instance_id"] for row in rows])
    churn = predictions("churn", args.split, rows)
    result: dict = {
        "split": args.split,
        "positives": int(y.sum()),
        "patches": len(rows),
        "churn": score(churn, y, groups),
    }
    if args.model != "churn":
        candidate = predictions(args.model, args.split, rows)
        result[args.model] = score(candidate, y, groups)
        result["paired"] = paired_difference(churn, candidate, y, groups)
    out = DERIVED / f"compare_{args.model}_{args.split}_{args.positives}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
