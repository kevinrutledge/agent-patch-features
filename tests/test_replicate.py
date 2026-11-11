from replicate import score


def make_row(role: str, wrong: bool, patchdiff: str, confirmed=(), failing=()) -> dict:
    return {
        "role": role,
        "wrong": wrong,
        "patchdiff": patchdiff,
        "confirmed": list(confirmed),
        "patchdiff_failing_tests": list(failing),
    }


def test_score_counts_agreement_on_the_sample_and_keeps_controls_apart():
    rows = [
        make_row("sample", True, "functionality", ["t1"], ["t1"]),
        make_row("sample", True, "coding_conventions", ["t2"], ["t3"]),
        make_row("sample", False, "none"),
        make_row("sample", False, "functionality"),
        make_row("control", True, "functionality", ["t4"], ["t4"]),
    ]
    result = score(rows)
    assert result["sample"] == 4
    assert result["agree"] == 3
    assert result["wrong"] == 2
    assert result["both_wrong"] == 3
    assert result["same_failing_tests"] == 2
    assert (result["controls_found"], result["controls"]) == (1, 1)
