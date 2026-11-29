import json
from pathlib import Path

import pytest

from cost import instance_costs, naive_hours, project, side_seconds


def write_side(root: Path, instance: str, side: str, seconds: list[float | None]) -> None:
    folder = root / instance / side
    folder.mkdir(parents=True)
    records = [{"file": f"f{i}", "run": 1, "exit": 0, "seconds": s, "tests": {}} for i, s in enumerate(seconds)]
    (folder / "records.json").write_text(json.dumps(records))


def test_side_seconds_skips_a_file_with_no_end_marker():
    assert side_seconds([{"seconds": 2.0}, {"seconds": None}, {"seconds": 3.0}]) == 5.0


def test_instance_costs_counts_gold_once_and_folds_reruns_into_their_side(tmp_path):
    write_side(tmp_path, "django__django-1", "gold", [10.0, 20.0])
    write_side(tmp_path, "django__django-1", "gold-reruns", [5.0])
    write_side(tmp_path, "django__django-1", "agentA", [7.0])
    write_side(tmp_path, "django__django-1", "agentA-reruns", [1.0])
    write_side(tmp_path, "django__django-1", "agentB", [9.0])
    costs = instance_costs(tmp_path)
    assert costs == [{"instance_id": "django__django-1", "repo": "django", "gold": 35.0, "patches": [8.0, 9.0]}]


def make_costs() -> list[dict]:
    return [
        {"instance_id": "django__django-1", "repo": "django", "gold": 3600.0, "patches": [1800.0, 1800.0]},
        {"instance_id": "django__django-2", "repo": "django", "gold": 3600.0, "patches": [1800.0]},
        {"instance_id": "sympy__sympy-1", "repo": "sympy", "gold": 36000.0, "patches": [18000.0]},
    ]


def test_project_charges_gold_per_issue_and_candidates_per_patch():
    result = project(make_costs(), issues={"django": 2}, patches={"django": 6})
    assert result["container_hours"] == pytest.approx(2 * 1 + 6 * 0.5)
    assert result["container_hours_95"][0] <= result["container_hours"] <= result["container_hours_95"][1]


def test_more_patches_on_the_same_issues_add_only_candidate_time():
    few = project(make_costs(), issues={"sympy": 1}, patches={"sympy": 1})["container_hours"]
    many = project(make_costs(), issues={"sympy": 1}, patches={"sympy": 3})["container_hours"]
    assert many - few == pytest.approx(2 * 5.0)


def test_an_unmeasured_repo_draws_from_every_measured_instance_and_is_flagged_thin():
    result = project(make_costs(), issues={"flask": 1}, patches={"flask": 1})
    assert result["container_hours"] > 0
    assert result["thin_repos"] == ["flask"]


def test_wall_days_never_drop_below_the_one_hour_file_timeout():
    result = project(make_costs(), issues={"django": 1}, patches={})
    assert result["wall_days"]["128"] == pytest.approx(1 / 24)


def test_naive_hours_charges_each_patch_its_own_gold():
    assert naive_hours(make_costs(), 2) == pytest.approx(2 * ((1.5 + 1.5 + 1.5 + 15.0) / 4))
