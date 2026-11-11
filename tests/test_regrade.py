from regrade import report_row

REPORT = {
    "patch_successfully_applied": True,
    "resolved": False,
    "tests_status": {
        "FAIL_TO_PASS": {"success": [], "failure": ["test_a", "test_b"]},
        "PASS_TO_PASS": {"success": ["test_c"], "failure": []},
    },
}


def test_report_row_counts_the_failed_graded_tests():
    row = report_row("codestory", "django__django-13279", REPORT)
    assert row == {
        "submission": "codestory",
        "instance_id": "django__django-13279",
        "applied": True,
        "resolved": False,
        "fail_to_pass_failed": 2,
        "pass_to_pass_failed": 0,
    }


def test_report_row_records_a_patch_the_harness_could_not_apply():
    row = report_row("codestory", "django__django-12708", None)
    assert row == {
        "submission": "codestory",
        "instance_id": "django__django-12708",
        "applied": False,
        "resolved": False,
        "fail_to_pass_failed": None,
        "pass_to_pass_failed": None,
    }
