from label_split import clopper_pearson, convention_only, coverage, split


def make_row(role, instance_id, wrong, patchdiff, confirmed=()):
    return {
        "role": role,
        "submission": "s",
        "instance_id": instance_id,
        "wrong": wrong,
        "patchdiff": patchdiff,
        "confirmed": list(confirmed),
    }


def test_convention_only_needs_every_failing_test_to_be_the_code_quality_check():
    assert convention_only(["sympy/utilities/tests/test_code_quality.py::test_files"])
    assert not convention_only(
        ["sympy/core/tests/test_evalf.py::test_x", "sympy/utilities/tests/test_code_quality.py::test_files"]
    )


def test_split_counts_functional_failures_and_drops_stale_patches_from_the_thesis_label():
    quality = "sympy/utilities/tests/test_code_quality.py::test_files"
    rows = [
        make_row("sample", "a", True, "functionality", ["t1"]),
        make_row("sample", "b", True, "functionality", ["t2"]),
        make_row("sample", "c", True, "coding_conventions", [quality]),
        make_row("sample", "d", False, "none"),
        make_row("control", "e", True, "functionality", [quality]),
    ]
    result = split(rows, {("s", "b")})
    assert result["any_difference"]["k"] == 3
    assert result["functionality"]["k"] == 2
    assert (result["thesis_label"]["k"], result["thesis_label"]["n"]) == (1, 3)
    assert result["stale_in_sample"] == ["b"]
    assert result["rule_agrees"] == {"sample": 3, "control": 0}
    assert result["rule_disagrees"] == [{"instance_id": "e", "role": "control", "rule": "coding_conventions"}]


def test_clopper_pearson_matches_the_closed_forms_at_the_edges():
    low, high = clopper_pearson(0, 50)
    assert low == 0.0
    assert abs(high - (1 - 0.025 ** (1 / 50))) < 1e-9
    low, high = clopper_pearson(50, 50)
    assert abs(low - 0.025 ** (1 / 50)) < 1e-9
    assert high == 1.0


def test_clopper_pearson_covers_at_least_the_nominal_level():
    for p in (0.02, 0.078, 0.15):
        assert coverage(50, p, clopper_pearson) >= 0.95
