import json
import os
import re
import subprocess
from pathlib import Path

import pytest

import fullsuite
from fullsuite import (
    build_script,
    command_prefix,
    confirmed_tests,
    differing_tests,
    directive,
    gold_timeouts,
    is_test_file,
    job_manifests,
    job_name,
    job_outcome,
    parse_output,
    run_side,
    statuses,
    succeeded_pods,
)

DJANGO_SCRIPT = """#!/bin/bash
set -uxo pipefail
cd /testbed
git apply -v - <<'EOF_1'
diff --git a/tests/sessions_tests/tests.py b/tests/sessions_tests/tests.py
EOF_1
: '>>>>> Start Test Output'
./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 sessions_tests.tests
: '>>>>> End Test Output'
git checkout abc tests/sessions_tests/tests.py
"""
DJANGO_TEST_PATCH = "diff --git a/tests/sessions_tests/tests.py b/tests/sessions_tests/tests.py\n"
RENAMED_SCRIPT = """: '>>>>> Start Test Output'
pytest -rA --tb=no astropy/units/tests/test_quantity_annotations.py astropy/units/tests/test_quantity_decorator.py
: '>>>>> End Test Output'
"""
RENAMED_TEST_PATCH = (
    "diff --git a/astropy/units/tests/py3_test_quantity_annotations.py b/astropy/units/tests/test_quantity_annotations.py\n"
    "diff --git a/astropy/units/tests/test_quantity_decorator.py b/astropy/units/tests/test_quantity_decorator.py\n"
)
DJANGO_LOG = """>>>>> FILE tests/sessions_tests/tests.py RUN 1
test_decode (sessions_tests.tests.CookieSessionTests) ... ok
test_legacy (sessions_tests.tests.CookieSessionTests) ... FAIL

>>>>> END tests/sessions_tests/tests.py RUN 1 EXIT 1 SECONDS 4.5
>>>>> FILE tests/slow/tests.py RUN 1
test_slow (slow.tests.SlowTests) ... ok

>>>>> END tests/slow/tests.py RUN 1 EXIT 124 SECONDS 3600.0
"""

SYMPY_LOG = """>>>>> FILE sympy/combinatorics/tests/test_homomorphisms.py RUN 1
sympy/combinatorics/tests/test_homomorphisms.py[3]
test_homomorphism ok
test_isomorphisms ok
test_check_homomorphism E                                                 [FAIL]


________________________________________________________________________________
___ sympy/combinatorics/tests/test_homomorphisms.py:test_check_homomorphism ____
sympy.testing.pytest.Failed: DID NOT RAISE

>>>>> END sympy/combinatorics/tests/test_homomorphisms.py RUN 1 EXIT 1 SECONDS 1.3
>>>>> FILE sympy/core/tests/test_basic.py RUN 1
sympy/core/tests/test_basic.py[2]
test_subs ok
test_atoms ok                                                               [OK]

>>>>> END sympy/core/tests/test_basic.py RUN 1 EXIT 0 SECONDS 1.4
"""


def test_is_test_file_keeps_files_under_a_tests_directory():
    assert is_test_file("tests/sessions_tests/tests.py")
    assert is_test_file("sympy/core/tests/test_basic.py")
    assert is_test_file("testing/test_mark.py")
    assert is_test_file("test_requests.py")


def test_is_test_file_drops_init_and_other_files():
    assert not is_test_file("tests/__init__.py")
    assert not is_test_file("tests/validators/valid_urls.txt")
    assert not is_test_file("django/contrib/admin/tests.py")
    assert not is_test_file("reproduce_error.py")


def test_directive_makes_a_django_module_label():
    assert directive("django/django", "tests/sessions_tests/tests.py") == "sessions_tests.tests"
    assert directive("sympy/sympy", "sympy/core/tests/test_basic.py") == "sympy/core/tests/test_basic.py"


def test_command_prefix_drops_the_test_patch_directives():
    prefix = command_prefix("django/django", DJANGO_SCRIPT, DJANGO_TEST_PATCH)
    assert prefix == "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1"


def test_command_prefix_reads_the_renamed_path():
    assert command_prefix("astropy/astropy", RENAMED_SCRIPT, RENAMED_TEST_PATCH) == "pytest -rA --tb=no"


def test_command_prefix_keeps_a_line_with_no_directive():
    patch = "diff --git a/tests/validators/valid_urls.txt b/tests/validators/valid_urls.txt\n"
    prefix = command_prefix("django/django", DJANGO_SCRIPT.replace(" sessions_tests.tests", ""), patch)
    assert prefix == "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1"


def test_build_script_is_valid_bash_and_ends_before_the_tests():
    script = build_script("django/django", DJANGO_SCRIPT, DJANGO_TEST_PATCH)
    assert subprocess.run(["bash", "-n"], input=script, text=True, check=False).returncode == 0
    assert "Start Test Output" not in script
    assert "git checkout abc tests/sessions_tests/tests.py" not in script


def test_build_script_discovers_with_the_same_rule(tmp_path):
    script = build_script("django/django", DJANGO_SCRIPT, DJANGO_TEST_PATCH)
    discover = script.split("<<'EOF_DISCOVER'\n")[1].split("EOF_DISCOVER\n")[0]
    (tmp_path / "discover.py").write_text(discover)
    paths = "./tests/sessions_tests/tests.py\n./tests/__init__.py\n./django/core/signing.py\n"
    result = subprocess.run(["python3", str(tmp_path / "discover.py")], input=paths, text=True, capture_output=True)
    assert result.stdout == "tests/sessions_tests/tests.py\tsessions_tests.tests\n"


def test_parse_output_keys_tests_by_file_and_drops_a_timed_out_file():
    records = parse_output("django/django", DJANGO_LOG)
    assert records[0]["tests"] == {
        "tests/sessions_tests/tests.py::test_decode (sessions_tests.tests.CookieSessionTests)": "PASSED",
        "tests/sessions_tests/tests.py::test_legacy (sessions_tests.tests.CookieSessionTests)": "FAILED",
    }
    assert records[0]["seconds"] == 4.5
    assert records[1]["exit"] == 124
    assert records[1]["tests"] == {}


def test_parse_output_reads_the_last_sympy_test_of_a_file():
    tests = statuses(parse_output("sympy/sympy", SYMPY_LOG))
    assert tests["sympy/combinatorics/tests/test_homomorphisms.py::test_check_homomorphism"] == "ERROR"
    assert tests["sympy/core/tests/test_basic.py::test_atoms"] == "PASSED"


def test_differing_tests_needs_a_gold_pass_and_a_candidate_failure():
    gold = {"a": "PASSED", "b": "PASSED", "c": "FAILED", "d": "PASSED"}
    candidate = {"a": "FAILED", "b": "PASSED", "c": "FAILED", "d": "ERROR"}
    assert differing_tests(gold, candidate) == {"a", "d"}


def test_differing_tests_ignores_a_test_the_candidate_never_ran():
    assert differing_tests({"a": "PASSED"}, {}) == set()


def test_confirmed_tests_drops_a_test_flaky_under_gold():
    gold = [{"run": 1, "tests": {"a": "PASSED", "b": "PASSED"}}, {"run": 2, "tests": {"a": "PASSED", "b": "FAILED"}}]
    candidate = [{"run": 1, "tests": {"a": "FAILED", "b": "FAILED"}}, {"run": 2, "tests": {"a": "PASSED"}}]
    assert confirmed_tests({"a", "b"}, gold, candidate) == {"a"}


def test_confirmed_tests_drops_a_test_that_never_fails_again_under_the_candidate():
    gold = [{"run": 1, "tests": {"a": "PASSED"}}]
    candidate = [{"run": 1, "tests": {"a": "PASSED"}}, {"run": 2, "tests": {"a": "PASSED"}}]
    assert confirmed_tests({"a"}, gold, candidate) == set()


def test_confirmed_tests_drops_every_test_in_a_file_that_timed_out_in_a_gold_rerun():
    gold = [
        {"run": 1, "file": "f.py", "exit": 1, "tests": {"f.py::a": "PASSED"}},
        {"run": 2, "file": "f.py", "exit": 124, "tests": {}},
    ]
    candidate = [{"run": 1, "file": "f.py", "exit": 1, "tests": {"f.py::a": "FAILED"}}]
    assert confirmed_tests({"f.py::a"}, gold, candidate) == set()
    assert confirmed_tests({"f.py::a"}, gold, []) == set()


def test_job_manifests_run_one_shard_per_index_on_the_local_image():
    config_map, job = job_manifests("fs-x", "sweb-eval/x:pilot", {"run.sh": "echo"}, 8, 4, "1", "2Gi", 3600)
    assert config_map["data"] == {"run.sh": "echo"}
    spec = job["spec"]
    assert (spec["completionMode"], spec["completions"], spec["parallelism"]) == ("Indexed", 8, 4)
    container = spec["template"]["spec"]["containers"][0]
    assert container["imagePullPolicy"] == "IfNotPresent"
    assert {"name": "SHARD_COUNT", "value": "8"} in container["env"]
    assert spec["template"]["spec"]["volumes"][0]["configMap"]["name"] == "fs-x"


def test_job_name_is_a_dns_label():
    name = job_name(Path("data/runs/django__django-12209/20241221_codestory_midwit_claude-3-5-sonnet_swe-search"))
    assert len(name) <= 63
    assert re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", name)


def test_build_script_fails_when_discovery_finds_no_file(tmp_path):
    script = build_script("django/django", DJANGO_SCRIPT, DJANGO_TEST_PATCH)
    tail = script.split("set +x\n", 1)[1].replace("cd /testbed\n", f"cd {tmp_path}\n", 1)
    tail = tail.replace("/opt/miniconda3/bin/python", "python3")
    result = subprocess.run(["bash", "-c", tail], capture_output=True, text=True, check=False)
    assert result.returncode == 4
    assert ">>>>> DISCOVERY FAILED" in result.stdout


def test_build_script_skips_the_files_excluded_after_discovery(tmp_path):
    script = build_script("django/django", DJANGO_SCRIPT, DJANGO_TEST_PATCH)
    tail = script.split("set +x\n", 1)[1].replace("cd /testbed\n", f"cd {tmp_path}\n", 1)
    tail = tail.replace("/opt/miniconda3/bin/python", "python3").replace("/work/", f"{tmp_path}/work/")
    for name in ("fast", "slow"):
        (tmp_path / "tests" / name).mkdir(parents=True)
        (tmp_path / "tests" / name / "tests.py").write_text("")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "exclude.txt").write_text("tests/slow/tests.py\n")
    environment = {**os.environ, "SHARD_INDEX": "0", "SHARD_COUNT": "1"}
    result = subprocess.run(["bash", "-c", tail], capture_output=True, text=True, check=False, env=environment)
    assert re.findall(r"^>>>>> FILE (\S+)", result.stdout, re.M) == ["tests/fast/tests.py"]
    assert ">>>>> EXCLUDED 1" in result.stdout


def test_build_script_shards_the_reruns_of_one_file(tmp_path):
    script = build_script("django/django", DJANGO_SCRIPT, DJANGO_TEST_PATCH, repeats=3)
    tail = script.split("set +x\n", 1)[1].replace("cd /testbed\n", f"cd {tmp_path}\n", 1)
    # Replace both paths in one pass because Linux pytest tmp_path itself starts with /tmp/.
    tail = re.sub(r"/(work|tmp)/", lambda match: f"{tmp_path}/{match.group(1)}/", tail)
    (tmp_path / "work").mkdir()
    (tmp_path / "tmp").mkdir()
    (tmp_path / "work" / "files.txt").write_text("tests/a/tests.py\ta.tests\ntests/b/tests.py\tb.tests\n")
    environment = {**os.environ, "SHARD_INDEX": "0", "SHARD_COUNT": "2"}
    result = subprocess.run(["bash", "-c", tail], capture_output=True, text=True, check=False, env=environment)
    runs = re.findall(r"^>>>>> FILE (\S+) RUN (\d+)", result.stdout, re.M)
    assert runs == [("tests/a/tests.py", "1"), ("tests/a/tests.py", "3"), ("tests/b/tests.py", "2")]


def fake_shard(calls: list[int]):
    def run(image: str, work: Path, shard: int, shards: int, log: Path) -> float:
        calls.append(shard)
        log.write_text(">>>>> PATCH APPLIED\n" + DJANGO_LOG + ">>>>> SHARD DONE\n")
        return 1.0

    return run


def test_run_side_reuses_a_side_whose_work_files_are_unchanged(tmp_path, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(fullsuite, "run_shard", fake_shard(calls))
    row = {"repo": "django/django", "eval_script": DJANGO_SCRIPT, "test_patch": DJANGO_TEST_PATCH}
    first = run_side(row, "image", "gold", "patch", tmp_path, 2, 2, 1, None)
    assert run_side(row, "image", "gold", "patch", tmp_path, 2, 2, 1, None) == first
    assert calls == [0, 1]
    run_side(row, "image", "gold", "patch", tmp_path, 2, 2, 1, None, exclude=["tests/slow/tests.py"])
    assert calls == [0, 1, 0, 1]


def stopped_at(stop: int, calls: list[int]):
    """A shard runner whose shard `stop` is killed partway, as a pause leaves it."""
    finish = fake_shard(calls)

    def run(image: str, work: Path, shard: int, shards: int, log: Path) -> float:
        if shard == stop:
            log.write_text(">>>>> PATCH APPLIED\n")
            raise KeyboardInterrupt
        return finish(image, work, shard, shards, log)

    return run


def test_run_side_resumes_only_the_shards_that_did_not_finish(tmp_path, monkeypatch):
    row = {"repo": "django/django", "eval_script": DJANGO_SCRIPT, "test_patch": DJANGO_TEST_PATCH}
    monkeypatch.setattr(fullsuite, "run_shard", stopped_at(1, []))
    with pytest.raises(KeyboardInterrupt):
        run_side(row, "image", "gold", "patch", tmp_path, 2, 1, 1, None)
    assert not (tmp_path / "records.json").exists()
    calls: list[int] = []
    monkeypatch.setattr(fullsuite, "run_shard", fake_shard(calls))
    records = run_side(row, "image", "gold", "patch", tmp_path, 2, 1, 1, None)
    assert calls == [1]
    assert len(records) == 2 * len(fullsuite.parse_output("django/django", DJANGO_LOG))
    assert json.loads((tmp_path / "walls.json").read_text())["seconds"] == [None, 1.0]


def test_run_side_reruns_every_shard_when_the_shard_count_changes(tmp_path, monkeypatch):
    row = {"repo": "django/django", "eval_script": DJANGO_SCRIPT, "test_patch": DJANGO_TEST_PATCH}
    monkeypatch.setattr(fullsuite, "run_shard", stopped_at(1, []))
    with pytest.raises(KeyboardInterrupt):
        run_side(row, "image", "gold", "patch", tmp_path, 2, 1, 1, None)
    calls: list[int] = []
    monkeypatch.setattr(fullsuite, "run_shard", fake_shard(calls))
    run_side(row, "image", "gold", "patch", tmp_path, 3, 1, 1, None)
    assert calls == [0, 1, 2]


def test_run_side_reruns_every_shard_when_the_work_files_change(tmp_path, monkeypatch):
    row = {"repo": "django/django", "eval_script": DJANGO_SCRIPT, "test_patch": DJANGO_TEST_PATCH}
    monkeypatch.setattr(fullsuite, "run_shard", stopped_at(1, []))
    with pytest.raises(KeyboardInterrupt):
        run_side(row, "image", "gold", "patch", tmp_path, 2, 1, 1, None)
    calls: list[int] = []
    monkeypatch.setattr(fullsuite, "run_shard", fake_shard(calls))
    run_side(row, "image", "gold", "other patch", tmp_path, 2, 1, 1, None)
    assert calls == [0, 1]


def test_run_side_leaves_no_records_from_an_earlier_run_when_a_run_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(fullsuite, "run_shard", fake_shard([]))
    row = {"repo": "django/django", "eval_script": DJANGO_SCRIPT, "test_patch": DJANGO_TEST_PATCH}
    run_side(row, "image", "gold", "patch", tmp_path, 1, 1, 1, None)

    def interrupted(image: str, work: Path, shard: int, shards: int, log: Path) -> float:
        raise KeyboardInterrupt

    monkeypatch.setattr(fullsuite, "run_shard", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_side(row, "image", "gold", "other patch", tmp_path, 1, 1, 1, None)
    assert not (tmp_path / "records.json").exists()


def test_a_file_that_timed_out_under_gold_yields_no_differing_test():
    gold = statuses(parse_output("django/django", DJANGO_LOG))
    candidate = {"tests/slow/tests.py::test_slow (slow.tests.SlowTests)": "FAILED"}
    assert differing_tests(gold, candidate) == set()


def test_gold_timeouts_lists_the_files_the_timeout_killed():
    assert gold_timeouts(parse_output("django/django", DJANGO_LOG)) == ["tests/slow/tests.py"]


def test_job_manifests_retry_a_disrupted_pod_without_counting_it():
    _, job = job_manifests("fs-x", "sweb-eval/x:pilot", {"run.sh": "echo"}, 8, 4, "1", "2Gi", 3600)
    assert job["spec"]["backoffLimitPerIndex"] == 0
    assert job["spec"]["podFailurePolicy"]["rules"] == [
        {"action": "Ignore", "onPodConditions": [{"type": "DisruptionTarget"}]}
    ]
    assert job["spec"]["template"]["spec"]["restartPolicy"] == "Never"


def test_job_outcome_reads_complete_failed_and_running():
    assert job_outcome({"conditions": [{"type": "Complete", "status": "True"}]}) == "Complete"
    failed = {"conditions": [{"type": "Failed", "status": "True"}], "failedIndexes": "1"}
    assert job_outcome(failed) == "failed indexes 1"
    assert job_outcome({"active": 3}) is None


def pod(index: int, phase: str, name: str) -> dict:
    annotations = {"batch.kubernetes.io/job-completion-index": str(index)}
    return {"metadata": {"name": name, "annotations": annotations}, "status": {"phase": phase}}


def test_succeeded_pods_take_the_rerun_over_the_evicted_pod():
    pods = [pod(0, "Succeeded", "a"), pod(1, "Failed", "evicted"), pod(1, "Succeeded", "rerun")]
    chosen = succeeded_pods(pods)
    assert {index: p["metadata"]["name"] for index, p in chosen.items()} == {0: "a", 1: "rerun"}
