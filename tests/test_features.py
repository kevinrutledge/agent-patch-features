import math

import pytest

from features import diff_features, sections

MODIFY = """diff --git a/pkg/core/a.py b/pkg/core/a.py
index 1111111..2222222 100644
--- a/pkg/core/a.py
+++ b/pkg/core/a.py
@@ -10,3 +10,4 @@ def f():
     x = 1
-    y = 2
+    y = 3
+    z = 4
@@ -40,2 +41,2 @@ def g():
-    return 1
+    return 2
"""

CREATE = """diff --git a/reproduce_error.py b/reproduce_error.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/reproduce_error.py
@@ -0,0 +1,2 @@
+import pkg
+print(pkg.f())
"""

BINARY = """diff --git a/doc/_build/html/_static/logo.png b/doc/_build/html/_static/logo.png
new file mode 100644
index 0000000..4444444
Binary files /dev/null and b/doc/_build/html/_static/logo.png differ
"""

SPACED = """diff --git a/xarray/core/nanops.py line=33 b/xarray/core/nanops.py line=33
new file mode 100644
index 0000000..5555555
Binary files /dev/null and b/xarray/core/nanops.py line=33 differ
"""

DELETE = """diff --git a/pkg/old.py b/pkg/old.py
deleted file mode 100644
index 6666666..0000000
--- a/pkg/old.py
+++ /dev/null
@@ -1,2 +0,0 @@
-a = 1
-b = 2
"""

TEST = """diff --git a/tests/test_a.py b/tests/test_a.py
index 7777777..8888888 100644
--- a/tests/test_a.py
+++ b/tests/test_a.py
@@ -1,1 +1,1 @@
-assert f() == 2
+assert f() == 3
"""


def test_sections_read_paths_from_the_file_lines_and_the_header():
    parsed = sections(MODIFY + CREATE + BINARY + SPACED + DELETE)
    assert [(s.path, s.created, s.deleted) for s in parsed] == [
        ("pkg/core/a.py", False, False),
        ("reproduce_error.py", True, False),
        ("doc/_build/html/_static/logo.png", True, False),
        ("xarray/core/nanops.py line=33", True, False),
        ("pkg/old.py", False, True),
    ]
    assert (parsed[0].added, parsed[0].deleted_lines, parsed[0].hunks) == (3, 2, 2)
    assert (parsed[0].first_line, parsed[0].last_line) == (10, 41)


def test_diff_features_split_tracked_and_created_files():
    features = diff_features(MODIFY + CREATE + BINARY + DELETE + TEST)
    assert features["nf"] == 3
    assert features["nd"] == 3
    assert features["ns"] == 2
    assert (features["la"], features["ld"]) == (4, 5)
    assert features["hunks"] == 4
    assert features["files_deleted"] == 1
    assert features["test_files"] == 1
    assert features["test_lines"] == 2
    assert features["span_max"] == 32
    assert features["created_files"] == 2
    assert features["created_lines"] == 2
    assert features["created_at_root"] == 1
    assert features["created_build_output"] == 1
    assert features["created_reproduce"] == 1
    assert features["created_test_files"] == 0


def test_entropy_is_kamei_example_normalized_by_the_file_count():
    def file(name: str, lines: int) -> str:
        body = "".join(f"+x{i}\n" for i in range(lines))
        return f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1,0 +1,{lines} @@\n{body}"

    features = diff_features(file("a.py", 30) + file("b.py", 20) + file("c.py", 10))
    raw = -sum(p * math.log2(p) for p in (30 / 60, 20 / 60, 10 / 60))
    assert raw == pytest.approx(1.46, abs=0.005)
    assert features["entropy"] == pytest.approx(raw / math.log2(3))


def test_one_file_has_zero_entropy_and_an_empty_patch_has_zero_features():
    assert diff_features(TEST)["entropy"] == 0.0
    assert all(value == 0 for value in diff_features("\n").values())
