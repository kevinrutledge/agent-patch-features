import json

from graded import changed_lines, compare, graded_span

BASE = "6e9c5ee"
SIGNING = """diff --git a/django/core/signing.py b/django/core/signing.py
index c6713c3..a47bf58 100644
--- a/django/core/signing.py
+++ b/django/core/signing.py
@@ -118,3 +118,3 @@ def dumps(obj):
-    base64d = b64_encode(data).decode()
+    base64d = b64_encode(data).decode('ascii')
"""
NEW_FILE = """diff --git a/reproduce_error.py b/reproduce_error.py
new file mode 100644
index 0000000..09dc693
--- /dev/null
+++ b/reproduce_error.py
@@ -0,0 +1 @@
+print('x')
"""
DOCS = """diff --git a/docs/ref/models/querysets.txt b/docs/ref/models/querysets.txt
index adc070e..e5c0038 100644
--- a/docs/ref/models/querysets.txt
+++ b/docs/ref/models/querysets.txt
@@ -151,2 +151,1 @@
-        The ``query`` parameter exists.
-        It is opaque.
+        The ``query`` parameter exists and is opaque.
"""
SHIFTED = SIGNING.replace("@@ -118,3 +118,3 @@", "@@ -120,3 +120,3 @@")
STATUS = "+ git status\nChanges not staged for commit:\n\tmodified:   django/core/signing.py\n\n"
SHOW = f"commit {BASE}\nAuthor: A\n\n    Removed a sentence.\n\n"


def log(diff: str, status: str = STATUS, show_diff: str = DOCS) -> str:
    """The order most logs print: the status, the show trace and output, then the diff trace and output."""
    return f"{status}+ git show\n{SHOW}{show_diff}+ git diff {BASE}\n{diff}+ source /opt/miniconda3/bin/activate\n++ conda\n"


def interleaved(diff: str) -> str:
    """The order where the diff trace lands inside the show output, before the base commit's diff."""
    return f"{STATUS}+ git show\n{SHOW}+ git diff {BASE}\n{DOCS}{diff}+ source /opt/miniconda3/bin/activate\n++ conda\n"


def test_graded_span_drops_the_trace_lines():
    span = graded_span(log(SIGNING), BASE)
    assert span is not None
    assert "+ git show\n" not in span
    assert f"+ git diff {BASE}\n" not in span
    assert span.endswith(SIGNING)


def test_graded_span_keeps_an_added_line_that_starts_with_a_space():
    added = SIGNING + "+ indented = True\n"
    span = graded_span(log(added), BASE)
    assert span is not None
    assert span.endswith(added)


def test_graded_span_is_none_without_the_git_commands():
    assert graded_span("+ git status\n", BASE) is None


def test_compare_subtracts_the_base_commit_in_either_order():
    assert compare(SIGNING, graded_span(log(SIGNING), BASE), DOCS) == "match"
    assert compare(SIGNING, graded_span(interleaved(SIGNING), BASE), DOCS) == "match"


def test_compare_keeps_a_patch_change_to_a_file_the_base_commit_changed():
    edit = DOCS.replace("is opaque.", "is an opaque value.")
    assert compare(edit, graded_span(log(edit), BASE), DOCS) == "match"


def test_compare_matches_a_shifted_hunk_and_ignores_a_created_file():
    assert compare(SIGNING + NEW_FILE, graded_span(log(SHIFTED), BASE), DOCS) == "match"


def test_compare_flags_a_log_that_graded_another_file():
    other = SIGNING.replace("django/core/signing.py", "django/contrib/sessions/backends/base.py")
    assert compare(SIGNING, graded_span(log(other), BASE), DOCS) == "mismatch"


def test_compare_flags_different_lines_in_the_same_file():
    other = SIGNING.replace("decode('ascii')", "decode('utf-8')")
    assert compare(SIGNING, graded_span(log(other), BASE), DOCS) == "mismatch"


def test_compare_flags_a_stored_patch_that_only_creates_a_file():
    assert compare(NEW_FILE, graded_span(log(SIGNING), BASE), DOCS) == "mismatch"


def test_compare_reports_a_log_with_no_git_diff():
    assert compare(SIGNING, None, DOCS) == "no_log_diff"


def test_compare_reports_an_empty_diff_when_the_status_lists_a_modified_file():
    assert compare(SIGNING, graded_span(log(""), BASE), DOCS) == "no_log_diff"


def test_compare_matches_an_empty_diff_when_the_status_lists_only_environment_files():
    status = "+ git status\nChanges not staged for commit:\n\tmodified:   setup.py\n\n"
    assert compare(NEW_FILE, graded_span(log("", status), BASE), DOCS) == "match"


def test_compare_drops_an_environment_change_the_patch_does_not_touch():
    pin = "diff --git a/setup.py b/setup.py\n--- a/setup.py\n+++ b/setup.py\n@@ -1 +1 @@\n-'Jinja2>=2.3',\n+'Jinja2<3.0',\n"
    assert compare(SIGNING, graded_span(log(SIGNING + pin), BASE), DOCS) == "match"


def test_compare_reads_a_quoted_path_as_its_own_file():
    quoted = (
        'diff --git "a/django/core/signing.py\\"" "b/django/core/signing.py\\""\n'
        'new file mode 100644\n--- /dev/null\n+++ "b/django/core/signing.py\\""\n@@ -0,0 +1 @@\n+junk\n'
    )
    assert compare(SIGNING + quoted, graded_span(log(SIGNING), BASE), DOCS) == "match"


def test_compare_skips_a_combined_merge_diff():
    merge = "diff --cc django/core/signing.py\nindex 1,2..3\n++ merged line\n"
    assert compare(SIGNING, graded_span(log(merge + SIGNING, show_diff=""), BASE), "") == "match"


def test_graded_span_reads_the_file_mode_form_of_the_diff_command():
    newer = log(SIGNING).replace(f"+ git diff {BASE}\n", f"+ git -c core.fileMode=false diff {BASE}\n")
    assert compare(SIGNING, graded_span(newer, BASE), DOCS) == "match"


def test_graded_span_reads_a_log_stored_as_one_json_string():
    assert compare(SIGNING, graded_span(json.dumps(log(SIGNING)), BASE), DOCS) == "match"


def test_graded_span_ends_at_the_test_checkout_when_the_log_runs_no_install():
    no_install = log(SIGNING).split("+ source /opt/miniconda3/bin/activate")[0] + f"+ git checkout {BASE} tests/x.py\n"
    assert compare(SIGNING, graded_span(no_install, BASE), DOCS) == "match"


def test_a_patch_with_no_git_headers_matches_its_graded_diff():
    headerless = SIGNING.split("\n", 2)[2]
    assert headerless.startswith("--- a/django/core/signing.py")
    assert compare(headerless, graded_span(log(SIGNING), BASE), DOCS) == "match"


def test_a_merge_combined_diff_still_counts_no_lines():
    merge = "diff --cc django/core/signing.py\nindex 1,2..3\n--- a/django/core/signing.py\n+++ b/django/core/signing.py\n@@@ -1,1 -1,1 +1,1 @@@\n++x\n"
    assert changed_lines(merge) == ({}, set())
