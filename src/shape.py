"""Extract AST shape features for each stored patch (ODS repair patterns ported to Python).

Compares parsed Python ASTs of each tracked ``.py`` file before and after applying the patch
with ``git apply`` or ``patch --fuzz=5``, splitting every count delta into non-negative added
and removed features; diff-level churn lives in ``features.py`` and trajectory process features
live in ``process.py``.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
import subprocess
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from features import sections
from patches import DATASET, DERIVED, SESSION

__all__ = [
    "apply_patch",
    "base_file",
    "file_shape",
    "main",
    "shape_features",
]

FILES = Path("data/raw/files")
OUT = DERIVED / "features_shape.parquet"
FAILED = DERIVED / "shape_failed.json"

WRAPS: dict[type[ast.stmt], str] = {
    ast.If: "wraps_if",
    ast.Try: "wraps_try",
    ast.For: "wraps_loop",
    ast.While: "wraps_loop",
}
BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith, ast.Match)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
EQUALITY = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)
DELTAS = [
    "functions_added",
    "classes_added",
    "ifs_added",
    "returns_added",
    "calls_added",
    "excepts_added",
    "broad_excepts_added",
    "none_checks_added",
    "isinstance_added",
    "attribute_guards_added",
    "literal_branches_added",
]

# First and last commands of the SWE-bench apply chain; ``--3way`` needs a git repo and ``--reject``
# leaves partial applies.
APPLY_COMMANDS = (
    ["git", "apply", "-"],
    ["patch", "--batch", "--forward", "--fuzz=5", "-p1"],
)

GITHUB_TIMEOUT_SECONDS = 60
MAX_STDERR_CHARS = 500
MAX_ERROR_CHARS = 200


def is_none(node: ast.expr) -> bool:
    """Return whether ``node`` is a literal ``None`` constant."""
    return isinstance(node, ast.Constant) and node.value is None


def has_literal_branch(if_node: ast.If) -> bool:
    """Return whether an ``if`` condition compares against a non-``None`` literal constant."""
    clauses = if_node.test.values if isinstance(if_node.test, ast.BoolOp) else [if_node.test]

    for clause in clauses:
        if not isinstance(clause, ast.Compare):
            continue
        if not any(isinstance(op, EQUALITY) for op in clause.ops):
            continue
        operands = [clause.left, *clause.comparators]
        if any(isinstance(operand, ast.Constant) and operand.value is not None for operand in operands):
            return True

    return False


def is_broad_except(handler: ast.ExceptHandler) -> bool:
    """Return whether ``handler`` is a bare ``except:`` or catches ``Exception`` / ``BaseException``."""
    if handler.type is None:
        return True
    return isinstance(handler.type, ast.Name) and handler.type.id in {"Exception", "BaseException"}


def is_attribute_guard(call: ast.Call, func_name: str | None) -> bool:
    """Return whether ``call`` guards against a missing attribute (``hasattr`` or 3-arg ``getattr``)."""
    if func_name == "hasattr":
        return True
    # Two-argument ``getattr`` raises on missing attributes rather than returning a fallback default.
    return func_name == "getattr" and len(call.args) == 3


def docstrings(tree: ast.AST) -> set[int]:
    """Return object IDs of constant nodes serving as module, class, or function docstrings."""
    found: set[int] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, *FUNCTIONS)) or not node.body:
            continue
        first_stmt = node.body[0]
        if isinstance(first_stmt, ast.Expr) and isinstance(first_stmt.value, ast.Constant):
            found.add(id(first_stmt.value))

    return found


def counts(tree: ast.AST) -> Counter[str]:
    """Count AST construct occurrences across ``tree`` for all tracked delta features."""
    found: Counter[str] = Counter()

    for node in ast.walk(tree):
        if isinstance(node, FUNCTIONS):
            found["functions_added"] += 1
        elif isinstance(node, ast.ClassDef):
            found["classes_added"] += 1
        elif isinstance(node, ast.If):
            found["ifs_added"] += 1
            if has_literal_branch(node):
                found["literal_branches_added"] += 1
        elif isinstance(node, ast.Return):
            found["returns_added"] += 1
        elif isinstance(node, ast.ExceptHandler):
            found["excepts_added"] += 1
            if is_broad_except(node):
                found["broad_excepts_added"] += 1
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(is_none(operand) for operand in operands):
                found["none_checks_added"] += 1
        elif isinstance(node, ast.Call):
            found["calls_added"] += 1
            func_name = node.func.id if isinstance(node.func, ast.Name) else None
            if func_name in {"isinstance", "issubclass"}:
                found["isinstance_added"] += 1
            elif is_attribute_guard(node, func_name):
                found["attribute_guards_added"] += 1

    return found


def changed_lines(before: str, after: str) -> tuple[set[int], set[int]]:
    """Return 1-based line numbers removed/replaced in ``before`` and inserted/replaced in ``after``."""
    removed: set[int] = set()
    inserted: set[int] = set()
    matcher = difflib.SequenceMatcher(None, before.splitlines(), after.splitlines(), autojunk=False)

    for tag, before_start, before_end, after_start, after_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        removed.update(range(before_start + 1, before_end + 1))
        inserted.update(range(after_start + 1, after_end + 1))

    return removed, inserted


def child_bodies(statement: ast.stmt) -> list[list[ast.stmt]]:
    """Return every nested statement list owned by a compound control-flow node."""
    if isinstance(statement, ast.Match):
        return [case.body for case in statement.cases]

    bodies = [getattr(statement, attr, []) for attr in ("body", "orelse", "finalbody")]
    if isinstance(statement, ast.Try):
        bodies.extend(handler.body for handler in statement.handlers)
    return bodies


def depth(statements: list[ast.stmt]) -> int:
    """Return maximum control-flow block nesting in ``statements``, excluding nested functions/classes."""
    deepest = 0

    for statement in statements:
        if isinstance(statement, (*FUNCTIONS, ast.ClassDef)):
            continue
        if not isinstance(statement, BLOCKS):
            continue
        inner = 1 + max(depth(body) for body in child_bodies(statement))
        deepest = max(deepest, inner)

    return deepest


def touched_functions(tree: ast.AST, lines: set[int]) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return the unique innermost functions enclosing any line number in ``lines``."""
    functions = [node for node in ast.walk(tree) if isinstance(node, FUNCTIONS)]
    touched: dict[int, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    for line in lines:
        enclosing = [func for func in functions if func.lineno <= line <= (func.end_lineno or func.lineno)]
        if not enclosing:
            continue
        innermost = max(enclosing, key=lambda func: func.lineno)
        touched[id(innermost)] = innermost

    return list(touched.values())


def line_constants(tree: ast.AST, lines: set[int]) -> Counter[str]:
    """Count non-``None``, non-docstring constant literals located on ``lines``."""
    docstring_ids = docstrings(tree)
    found: Counter[str] = Counter()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or node.value is None:
            continue
        if id(node) in docstring_ids or node.lineno not in lines:
            continue
        found[repr(node.value)] += 1

    return found


def count_wraps_and_guards(
    after_tree: ast.AST,
    inserted: set[int],
    moved_statements: set[str],
) -> dict[str, int]:
    """Count new wrappers around existing statements and new single-statement guard clauses."""
    counts_found = {
        "wraps_if": 0,
        "wraps_try": 0,
        "wraps_loop": 0,
        "guard_returns_added": 0,
        "guard_raises_added": 0,
    }

    for node in ast.walk(after_tree):
        if not isinstance(node, (ast.If, ast.Try, ast.For, ast.While)) or node.lineno not in inserted:
            continue
        # A block re-indented inside a new wrapper appears on inserted lines even though it existed before.
        if ast.unparse(node) in moved_statements:
            continue

        if any(ast.unparse(statement) in moved_statements for statement in node.body):
            counts_found[WRAPS[type(node)]] += 1

        if not isinstance(node, ast.If) or len(node.body) != 1 or node.orelse:
            continue
        single_stmt = node.body[0]
        if isinstance(single_stmt, (ast.Return, ast.Continue, ast.Break)):
            counts_found["guard_returns_added"] += 1
        elif isinstance(single_stmt, ast.Raise):
            counts_found["guard_raises_added"] += 1

    return counts_found


def file_shape(before: str, after: str) -> dict[str, int]:
    """Compute per-file AST delta, wrapper, guard, constant, and nesting features."""
    # Older repositories contain escape sequences that trigger Python 3.12 SyntaxWarnings unrelated to the patch.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        before_tree = ast.parse(before)
        after_tree = ast.parse(after)

    removed, inserted = changed_lines(before, after)
    after_counts = counts(after_tree)
    before_counts = counts(before_tree)

    features: dict[str, int] = {}
    for key in DELTAS:
        change = after_counts[key] - before_counts[key]
        features[key] = max(change, 0)
        features[key.replace("_added", "_removed")] = max(-change, 0)

    moved_statements = {
        ast.unparse(node) for node in ast.walk(before_tree) if isinstance(node, ast.stmt) and node.lineno in removed
    }
    features.update(count_wraps_and_guards(after_tree, inserted, moved_statements))

    introduced_constants = line_constants(after_tree, inserted) - line_constants(before_tree, removed)
    features["constants_introduced"] = sum(introduced_constants.values())

    before_touched = touched_functions(before_tree, removed)
    after_touched = touched_functions(after_tree, inserted)
    length_before = sum((func.end_lineno or func.lineno) - func.lineno + 1 for func in before_touched)
    length_after = sum((func.end_lineno or func.lineno) - func.lineno + 1 for func in after_touched)
    features["touched_function_lines_added"] = max(length_after - length_before, 0)
    features["touched_function_lines_removed"] = max(length_before - length_after, 0)
    features["max_depth_before"] = max((depth(func.body) for func in before_touched), default=0)
    features["max_depth_after"] = max((depth(func.body) for func in after_touched), default=0)

    return features


def shape_features(before: dict[str, str], after: dict[str, str]) -> dict[str, int]:
    """Sum AST counts across files and take the maximum touched nesting depth on each side."""
    if not before:
        return file_shape("", "")

    total: dict[str, int] = {}
    for path in before:
        per_file = file_shape(before[path], after[path])
        for key, value in per_file.items():
            if key.startswith("max_depth"):
                total[key] = max(total.get(key, 0), value)
            else:
                total[key] = total.get(key, 0) + value

    return total


def base_file(repo: str, sha: str, path: str) -> str:
    """Fetch ``path`` at ``sha`` from GitHub once and cache it unchanged under ``data/raw/files``."""
    local_path = FILES / repo / sha / path
    if local_path.exists():
        return local_path.read_bytes().decode()

    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{path}"
    response = SESSION.get(url, timeout=GITHUB_TIMEOUT_SECONDS)
    response.raise_for_status()

    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(response.content)
    return local_path.read_bytes().decode()


def apply_patch(patch: str, files: dict[str, str]) -> dict[str, str]:
    """Apply ``patch`` to ``files`` in a temporary directory and return the resulting file contents."""
    last_stderr = ""

    for command in APPLY_COMMANDS:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for path, text in files.items():
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text)

            result = subprocess.run(command, input=patch.encode(), cwd=tmp_dir, capture_output=True)
            if result.returncode != 0:
                last_stderr = result.stderr.decode(errors="replace")
                continue

            after: dict[str, str] = {}
            for path in files:
                target = root / path
                after[path] = target.read_text() if target.exists() else ""
            return after

    raise RuntimeError(f"neither git apply nor patch applies: {last_stderr[:MAX_STDERR_CHARS]}")


def extract_patch_shape(repo: str, base_commit: str, patch: str) -> dict[str, int]:
    """Fetch base Python files for tracked sections in ``patch``, apply the patch, and extract shape features."""
    blocks = [text for text in re.split(r"(?m)^(?=diff --git )", patch) if text.startswith("diff --git ")]
    tracked_blocks = []

    for block in blocks:
        section = sections(block)[0]
        if section.path.endswith(".py") and not section.created:
            tracked_blocks.append((block, section))

    before = {section.path: base_file(repo, base_commit, section.path) for _, section in tracked_blocks}
    if not before:
        return shape_features({}, {})

    tracked_patch = "".join(block for block, _ in tracked_blocks)
    after = apply_patch(tracked_patch, before)
    return shape_features(before, after)


def main() -> None:
    patch_glob = f"{DERIVED}/patches/**/*.parquet"
    with duckdb.connect() as conn:
        rows = conn.execute(
            f"""
            select p.submission, p.instance_id, p.patch_sha, p.repo, d.base_commit, p.patch
            from read_parquet('{patch_glob}', hive_partitioning=true) p
            join '{DATASET}' d using (instance_id)
            order by p.submission, p.instance_id
            """
        ).fetchall()

    table: list[dict[str, object]] = []
    failed: list[dict[str, str]] = []

    for submission, instance_id, sha, repo, base_commit, patch in rows:
        try:
            features = extract_patch_shape(repo, base_commit, patch)
        except (RuntimeError, SyntaxError, ValueError, UnicodeDecodeError, requests.HTTPError) as error:
            failed.append(
                {"submission": submission, "instance_id": instance_id, "reason": str(error)[:MAX_ERROR_CHARS]}
            )
            continue
        table.append({"submission": submission, "instance_id": instance_id, "patch_sha": sha, **features})

    pq.write_table(pa.Table.from_pylist(table), OUT)
    # Record rows whose base files fail to fetch/parse or whose patch fails to apply instead of emitting zero rows.
    FAILED.write_text(json.dumps(failed, indent=1) + "\n")
    print(f"{len(table)} patches to {OUT}, {len(failed)} failed")


if __name__ == "__main__":
    main()
