from collections import Counter

import pytest

from sample import allocate, stratified_sample, wilson


def make_rows(sizes: dict[str, int]) -> list[dict]:
    return [
        {"submission": "s", "instance_id": f"{repo}-{index}", "repo": repo}
        for repo, size in sizes.items()
        for index in range(size)
    ]


def test_allocate_sums_to_n_and_gives_remainders_to_the_largest():
    assert allocate({"django": 434, "sympy": 130, "flask": 3}, 10) == {"django": 8, "sympy": 2, "flask": 0}
    assert sum(allocate({"a": 1, "b": 1, "c": 1}, 2).values()) == 2


def test_stratified_sample_takes_each_repo_share_without_repeats():
    rows = make_rows({"django": 40, "sympy": 10})
    sample = stratified_sample(rows, 10, seed=1)
    assert Counter(row["repo"] for row in sample) == {"django": 8, "sympy": 2}
    assert len({row["instance_id"] for row in sample}) == 10


def test_stratified_sample_reproduces_from_the_seed_whatever_the_row_order():
    rows = make_rows({"django": 40, "sympy": 10})
    assert stratified_sample(rows, 10, seed=1) == stratified_sample(list(reversed(rows)), 10, seed=1)


def test_wilson_matches_the_published_interval():
    low, high = wilson(4, 50)
    assert low == pytest.approx(0.0315, abs=5e-4)
    assert high == pytest.approx(0.1884, abs=5e-4)


def test_wilson_is_above_zero_at_zero_successes():
    low, high = wilson(0, 50)
    assert low == pytest.approx(0.0, abs=1e-12)
    assert high == pytest.approx(0.0713, abs=5e-4)
