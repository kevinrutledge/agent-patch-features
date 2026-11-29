import numpy as np
import pytest

from compare import fit_predict, load_features, out_of_fold, paired_difference, recall_at, score, transform
from folds import corpus
from patches import DERIVED


def make_data(n_issues: int = 150, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    y = (generator.random(n_issues * 2) < 0.1).astype(int)
    groups = np.repeat(np.arange(n_issues), 2).astype(str)
    return y, groups


def test_recall_at_counts_positives_in_the_reviewed_top_share():
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.05])
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert recall_at(scores, y, share=0.1) == 0.5
    assert recall_at(scores, y, share=1.0) == 1.0


def test_transform_refuses_negative_features():
    with pytest.raises(ValueError):
        transform(np.array([[1.0], [-1.0]]), np.array([[1.0]]))


def test_a_feature_equal_to_the_label_ranks_every_positive_first():
    y, groups = make_data()
    x = y.reshape(-1, 1).astype(float)
    folds = np.arange(len(y)) // 2 % 5
    predicted = out_of_fold(x, y, groups, folds, seed=0)
    assert recall_at(predicted, y, share=y.mean()) == 1.0


def test_fit_predict_returns_one_probability_per_held_out_row():
    y, groups = make_data()
    x = np.random.default_rng(1).random((len(y), 2))
    train = np.arange(len(y)) < 200
    predicted = fit_predict(x, y, groups, train, seed=0)
    assert predicted.shape == (len(y) - 200,)
    assert ((predicted >= 0) & (predicted <= 1)).all()


def test_the_paired_rule_calls_a_planted_signal_an_addition_and_noise_not():
    y, groups = make_data()
    generator = np.random.default_rng(2)
    baseline = generator.random(len(y))
    planted = y + 0.5 * generator.random(len(y))
    noise = generator.random(len(y))
    assert paired_difference(baseline, planted, y, groups)["adds"] is True
    assert paired_difference(baseline, noise, y, groups)["adds"] is False


def test_score_brackets_each_metric_with_its_interval():
    y, groups = make_data()
    scores = y + 0.8 * np.random.default_rng(3).random(len(y))
    result = score(scores, y, groups)
    low, high = result["average_precision_95"]
    assert low <= result["average_precision"] <= high
    low, high = result["recall_top_10_95"]
    assert low <= result["recall_top_10"] <= high


@pytest.mark.skipif(not (DERIVED / "features_diff.parquet").exists(), reason="derived tables not built")
def test_a_combined_model_joins_churn_to_each_table_column_for_column():
    rows = [row for row in corpus() if not row["stale"]][:20]
    churn = load_features("churn", rows)
    shape = load_features("shape", rows)
    joined = load_features("churn+shape", rows)
    assert joined.shape == (20, 1 + shape.shape[1])
    assert (joined[:, :1] == churn).all() and (joined[:, 1:] == shape).all()
    assert load_features("churn+all", rows).shape[1] == 1 + 17 + 32 + 14
