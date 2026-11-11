from pathlib import Path

import duckdb

from patches import Patch, build_patch, dedup, normalize_patch_text, tracked_diff, write_tables

ROW = {
    "instance_id": "django__django-13279",
    "repo": "django/django",
    "FAIL_TO_PASS": ["test_a (sessions_tests.tests.X)"],
    "PASS_TO_PASS": ["test_b (sessions_tests.tests.X)", "test_c (sessions_tests.tests.X)"],
}
CODESTORY = {
    "info": {"name": "CodeStory Midwit Agent + swe-search"},
    "tags": {"model": ["claude-3-5-sonnet-20241022"], "agent": "CodeStory Midwit Agent"},
}
OPENHANDS = {
    "info": {"name": "OpenHands + CodeAct v2.1 (claude-3-5-sonnet-20241022)"},
    "tags": {"agent": "OpenHands"},
}
DIFF = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"


def make_patch(submission: str, metadata: dict, text: str, row: dict = ROW) -> Patch:
    return build_patch(submission, metadata, row, text, None)


def test_normalize_drops_extra_trailing_newlines():
    assert normalize_patch_text(DIFF + "\n\n") == DIFF


def test_normalize_keeps_crlf_inside_the_patch():
    crlf = DIFF.replace("+b\n", "+b\r\n")
    assert normalize_patch_text(crlf) == crlf


def test_normalize_adds_a_missing_trailing_newline():
    assert normalize_patch_text(DIFF.rstrip("\n")) == DIFF


def test_build_patch_reads_the_model_from_tags_or_the_entry_name():
    assert make_patch("codestory", CODESTORY, DIFF).model == "claude-3-5-sonnet-20241022"
    assert make_patch("openhands", OPENHANDS, DIFF).model == "claude-3-5-sonnet-20241022"


def test_build_patch_carries_the_graded_tests():
    patch = make_patch("codestory", CODESTORY, DIFF)
    assert patch.fail_to_pass == ("test_a (sessions_tests.tests.X)",)
    assert len(patch.pass_to_pass) == 2


def test_dedup_merges_identical_text_and_keeps_every_provenance():
    rows = dedup([make_patch("codestory", CODESTORY, DIFF), make_patch("openhands", OPENHANDS, DIFF + "\n")])
    assert len(rows) == 1
    assert [p["submission"] for p in rows[0]["provenance"]] == ["codestory", "openhands"]
    assert rows[0]["provenance"][1]["harness"] == "OpenHands"


def test_dedup_keeps_different_text_apart():
    rows = dedup(
        [make_patch("codestory", CODESTORY, DIFF), make_patch("openhands", OPENHANDS, DIFF.replace("+b", "+c"))]
    )
    assert len(rows) == 2


def test_dedup_keeps_the_same_text_on_two_instances_apart():
    other = {**ROW, "instance_id": "django__django-11000"}
    rows = dedup([make_patch("codestory", CODESTORY, DIFF), make_patch("codestory", CODESTORY, DIFF, other)])
    assert len(rows) == 2


def test_write_tables_partitions_by_source_and_repo_and_reads_back_in_duckdb(tmp_path: Path):
    requests_row = {**ROW, "instance_id": "psf__requests-2317", "repo": "psf/requests"}
    patches = [
        make_patch("codestory", CODESTORY, DIFF),
        make_patch("openhands", OPENHANDS, DIFF),
        make_patch("codestory", CODESTORY, DIFF, requests_row),
    ]
    write_tables(patches, tmp_path)
    partitions = sorted(p.name for p in (tmp_path / "patches" / "source=swe-bench-experiments").iterdir())
    assert partitions == ["repo=django%2Fdjango", "repo=psf%2Frequests"]
    glob = f"{tmp_path}/patches/**/*.parquet"
    rows = duckdb.sql(
        f"select repo, count(*) from read_parquet('{glob}', hive_partitioning=true) group by repo order by repo"
    ).fetchall()
    assert rows == [("django/django", 2), ("psf/requests", 1)]
    distinct = duckdb.sql(
        f"select len(provenance) from read_parquet('{tmp_path}/distinct_patches/**/*.parquet', hive_partitioning=true) where repo = 'django/django'"
    ).fetchall()
    assert distinct == [(2,)]


CREATED = "diff --git a/reproduce.py b/reproduce.py\nnew file mode 100644\n--- /dev/null\n+++ b/reproduce.py\n@@ -0,0 +1 @@\n+x\n"


def test_tracked_diff_drops_created_files_and_keeps_the_rest_in_order():
    assert tracked_diff(CREATED + DIFF + CREATED) == DIFF


def test_tracked_diff_keeps_a_hunk_line_that_reads_new_file_mode():
    tricky = DIFF.replace("+b\n", "+b\n+new file mode 100644\n")
    assert tracked_diff(tricky) == tricky
