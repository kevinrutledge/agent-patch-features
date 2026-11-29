import pytest

from folds import FOLDS, N_SPLITS, SEEDS, corpus, grouped_folds, leave_one_out, render
from patches import DERIVED

needs_data = pytest.mark.skipif(not (DERIVED / "patchdiff_labels.parquet").exists(), reason="derived tables not built")


def make_rows(issues: int, agents: int = 3, wrong_every: int = 7) -> list[dict]:
    return [
        {
            "submission": f"agent{agent}",
            "instance_id": f"repo{issue % 4}__repo-{issue}",
            "repo": f"repo{issue % 4}",
            "wrong": issue % wrong_every == 0,
            "stale": False,
        }
        for issue in range(issues)
        for agent in range(agents)
    ]


def test_grouped_folds_keep_every_issue_in_one_fold():
    rows = make_rows(120)
    folds = grouped_folds(rows, seed=0)
    by_issue: dict[str, set[int]] = {}
    for row, fold in zip(rows, folds, strict=True):
        by_issue.setdefault(row["instance_id"], set()).add(fold)
    assert all(len(seen) == 1 for seen in by_issue.values())
    assert set(folds) == set(range(N_SPLITS))


def test_grouped_folds_reproduce_from_the_seed():
    rows = make_rows(120)
    assert grouped_folds(rows, seed=3) == grouped_folds(rows, seed=3)
    assert grouped_folds(rows, seed=3) != grouped_folds(rows, seed=4)


def test_leave_one_out_gives_each_value_its_own_fold():
    rows = make_rows(8)
    folds = leave_one_out(rows, "repo")
    assert {row["repo"]: fold for row, fold in zip(rows, folds, strict=True)} == {
        "repo0": 0,
        "repo1": 1,
        "repo2": 2,
        "repo3": 3,
    }


@needs_data
def test_corpus_has_877_patches_68_positives_and_6_stale():
    rows = corpus()
    assert len(rows) == 877
    assert sum(row["wrong"] for row in rows) == 68
    assert sum(row["stale"] for row in rows) == 6
    assert all(row["wrong"] for row in rows if row["stale"])


@needs_data
def test_each_grouped_fold_holds_10_to_15_of_the_62_positives():
    rows = corpus()
    for seed in SEEDS:
        folds = grouped_folds(rows, seed)
        for fold in range(N_SPLITS):
            positives = sum(
                1
                for row, assigned in zip(rows, folds, strict=True)
                if assigned == fold and row["wrong"] and not row["stale"]
            )
            assert 10 <= positives <= 15


@needs_data
def test_committed_fold_files_rebuild_byte_for_byte():
    rows = corpus()
    grouped = {f"repeat_{seed}": grouped_folds(rows, seed) for seed in SEEDS}
    assert (FOLDS / "grouped.csv").read_text() == render(rows, grouped)
    assert (FOLDS / "repo.csv").read_text() == render(rows, {"fold": leave_one_out(rows, "repo")})
    assert (FOLDS / "agent.csv").read_text() == render(rows, {"fold": leave_one_out(rows, "submission")})
