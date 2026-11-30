"""Shape features of each stored patch, ODS's repair patterns ported to Python's ast.

ODS (Ye et al., TSE, arXiv 1910.12057) reads a GumTree AST diff of a Java patch. Here each tracked .py file is
parsed before and after the patch, and each count's per-file difference is split into an added count (the increase,
else zero) and a removed count (the decrease, else zero) that are summed over the patch's files, so the code the patch
leaves alone cancels with no node matching, a feature never goes negative, and a patch that adds in one file and
removes in another shows both. A wrap or a guard clause needs the lines the patch
changed, which come from a line diff of the two files rather than the hunk headers, so a hunk the apply chain placed
at an offset still lands on its lines.

The base file is read at the instance's base commit and kept under `data/raw/files` unchanged. The after-file is
the base with the patch applied by `git apply`, or by `patch --fuzz=5` on a fresh copy when that fails, the first and
last commands of the harness's chain. The middle two, `--3way` and `--reject`, need a repository or leave a partial
apply behind.
"""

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

__all__ = ["main", "file_shape", "shape_features", "base_file", "apply_patch"]

FILES = Path("data/raw/files")
OUT = DERIVED / "features_shape.parquet"
FAILED = DERIVED / "shape_failed.json"
WRAPS = {ast.If: "wraps_if", ast.Try: "wraps_try", ast.For: "wraps_loop", ast.While: "wraps_loop"}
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


def is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def docstrings(tree: ast.AST) -> set[int]:
    """The ids of the string constants that open a module, class, or function body."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, *FUNCTIONS)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def counts(tree: ast.AST) -> Counter[str]:
    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, FUNCTIONS):
            found["functions_added"] += 1
        elif isinstance(node, ast.ClassDef):
            found["classes_added"] += 1
        elif isinstance(node, ast.If):
            found["ifs_added"] += 1
            tests = node.test.values if isinstance(node.test, ast.BoolOp) else [node.test]
            for test in tests:
                if not isinstance(test, ast.Compare) or not any(isinstance(op, EQUALITY) for op in test.ops):
                    continue
                operands = [test.left, *test.comparators]
                if any(isinstance(o, ast.Constant) and o.value is not None for o in operands):
                    found["literal_branches_added"] += 1
                    break
        elif isinstance(node, ast.Return):
            found["returns_added"] += 1
        elif isinstance(node, ast.ExceptHandler):
            found["excepts_added"] += 1
            broad = node.type is None
            if isinstance(node.type, ast.Name) and node.type.id in {"Exception", "BaseException"}:
                broad = True
            if broad:
                found["broad_excepts_added"] += 1
        elif isinstance(node, ast.Compare):
            if any(is_none(operand) for operand in [node.left, *node.comparators]):
                found["none_checks_added"] += 1
        elif isinstance(node, ast.Call):
            found["calls_added"] += 1
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name in {"isinstance", "issubclass"}:
                found["isinstance_added"] += 1
            # getattr with a default and hasattr both guard against a missing attribute; a two-argument getattr raises
            elif name == "hasattr" or (name == "getattr" and len(node.args) == 3):
                found["attribute_guards_added"] += 1
    return found


def changed_lines(before: str, after: str) -> tuple[set[int], set[int]]:
    """The 1-based lines the patch removed or replaced in the before-file, and inserted or replaced in the after."""
    removed: set[int] = set()
    inserted: set[int] = set()
    matcher = difflib.SequenceMatcher(None, before.splitlines(), after.splitlines(), autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            removed.update(range(i1 + 1, i2 + 1))
            inserted.update(range(j1 + 1, j2 + 1))
    return removed, inserted


def depth(statements: list[ast.stmt]) -> int:
    """The deepest nesting of blocks, not counting a nested function, which is measured as its own function."""
    deepest = 0
    for statement in statements:
        if isinstance(statement, (*FUNCTIONS, ast.ClassDef)):
            continue
        inner = 0
        if isinstance(statement, BLOCKS):
            bodies = [getattr(statement, name, []) for name in ("body", "orelse", "finalbody")]
            if isinstance(statement, ast.Try):
                bodies += [handler.body for handler in statement.handlers]
            if isinstance(statement, ast.Match):
                bodies = [case.body for case in statement.cases]
            inner = 1 + max(depth(body) for body in bodies)
        deepest = max(deepest, inner)
    return deepest


def touched_functions(tree: ast.AST, lines: set[int]) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """The innermost function around each changed line."""
    functions = [node for node in ast.walk(tree) if isinstance(node, FUNCTIONS)]
    touched = {}
    for line in lines:
        around = [f for f in functions if f.lineno <= line <= (f.end_lineno or f.lineno)]
        if around:
            innermost = max(around, key=lambda f: f.lineno)
            touched[id(innermost)] = innermost
    return list(touched.values())


def file_shape(before: str, after: str) -> dict[str, int]:
    # older repos' source has escapes Python 3.12 warns on, which say nothing about the patch
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        before_tree = ast.parse(before)
        after_tree = ast.parse(after)
    removed, inserted = changed_lines(before, after)
    features: dict[str, int] = {}
    after_counts = counts(after_tree)
    before_counts = counts(before_tree)
    for key in DELTAS:
        change = after_counts[key] - before_counts[key]
        features[key] = max(change, 0)
        features[key.replace("_added", "_removed")] = max(-change, 0)

    moved = {
        ast.unparse(node) for node in ast.walk(before_tree) if isinstance(node, ast.stmt) and node.lineno in removed
    }
    features.update({"wraps_if": 0, "wraps_try": 0, "wraps_loop": 0, "guard_returns_added": 0, "guard_raises_added": 0})
    for node in ast.walk(after_tree):
        if not isinstance(node, (ast.If, ast.Try, ast.For, ast.While)) or node.lineno not in inserted:
            continue
        # a block re-indented under a new wrapper is on inserted lines too, and its source existed before
        if ast.unparse(node) in moved:
            continue
        if any(ast.unparse(statement) in moved for statement in node.body):
            features[WRAPS[type(node)]] += 1
        if isinstance(node, ast.If) and len(node.body) == 1 and not node.orelse:
            if isinstance(node.body[0], (ast.Return, ast.Continue, ast.Break)):
                features["guard_returns_added"] += 1
            elif isinstance(node.body[0], ast.Raise):
                features["guard_raises_added"] += 1

    def constants(tree: ast.AST, lines: set[int]) -> Counter[str]:
        skip = docstrings(tree)
        return Counter(
            repr(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and node.value is not None
            and id(node) not in skip
            and node.lineno in lines
        )

    features["constants_introduced"] = sum((constants(after_tree, inserted) - constants(before_tree, removed)).values())

    before_touched = touched_functions(before_tree, removed)
    after_touched = touched_functions(after_tree, inserted)
    length_before = sum((f.end_lineno or f.lineno) - f.lineno + 1 for f in before_touched)
    length_after = sum((f.end_lineno or f.lineno) - f.lineno + 1 for f in after_touched)
    features["touched_function_lines_added"] = max(length_after - length_before, 0)
    features["touched_function_lines_removed"] = max(length_before - length_after, 0)
    features["max_depth_before"] = max((depth(f.body) for f in before_touched), default=0)
    features["max_depth_after"] = max((depth(f.body) for f in after_touched), default=0)
    return features


def shape_features(before: dict[str, str], after: dict[str, str]) -> dict[str, int]:
    """Counts summed over the patch's files, and the deepest touched function on each side across them."""
    total: dict[str, int] = {}
    for path in before:
        for key, value in file_shape(before[path], after[path]).items():
            if key.startswith("max_depth"):
                total[key] = max(total.get(key, 0), value)
            else:
                total[key] = total.get(key, 0) + value
    if not total:
        total = file_shape("", "")
    return total


def base_file(repo: str, sha: str, path: str) -> str:
    """The file at the base commit, read once from GitHub and kept unchanged under `data/raw/files`."""
    local = FILES / repo / sha / path
    if not local.exists():
        response = SESSION.get(f"https://raw.githubusercontent.com/{repo}/{sha}/{path}", timeout=60)
        response.raise_for_status()
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(response.content)
    return local.read_bytes().decode()


def apply_patch(patch: str, files: dict[str, str]) -> dict[str, str]:
    """Each file after the patch; raises when neither command applies it."""
    for command in (["git", "apply", "-"], ["patch", "--batch", "--forward", "--fuzz=5", "-p1"]):
        with tempfile.TemporaryDirectory() as tmp:
            for path, text in files.items():
                (Path(tmp) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / path).write_text(text)
            result = subprocess.run(command, input=patch.encode(), cwd=tmp, capture_output=True)
            if result.returncode == 0:
                after = {}
                for path in files:
                    target = Path(tmp) / path
                    after[path] = target.read_text() if target.exists() else ""
                return after
    raise RuntimeError(f"neither git apply nor patch applies: {result.stderr.decode()[:500]}")


def main() -> None:
    glob = f"{DERIVED}/patches/**/*.parquet"
    rows = duckdb.execute(
        f"""
        select p.submission, p.instance_id, p.patch_sha, p.repo, d.base_commit, p.patch
        from read_parquet('{glob}', hive_partitioning=true) p join '{DATASET}' d using (instance_id)
        order by p.submission, p.instance_id
        """
    ).fetchall()
    table = []
    failed = []
    for submission, instance_id, sha, repo, base_commit, patch in rows:
        texts = [text for text in re.split(r"(?m)^(?=diff --git )", patch) if text.startswith("diff --git ")]
        try:
            tracked = [(text, sections(text)[0]) for text in texts]
            tracked = [(text, s) for text, s in tracked if s.path.endswith(".py") and not s.created]
            before = {s.path: base_file(repo, base_commit, s.path) for _, s in tracked}
            after = apply_patch("".join(text for text, _ in tracked), before) if before else {}
            features = shape_features(before, after)
        except (RuntimeError, SyntaxError, ValueError, UnicodeDecodeError, requests.HTTPError) as error:
            failed.append({"submission": submission, "instance_id": instance_id, "reason": str(error)[:200]})
            continue
        table.append({"submission": submission, "instance_id": instance_id, "patch_sha": sha, **features})
    pq.write_table(pa.Table.from_pylist(table), OUT)
    # a row whose base files will not fetch or parse, or whose patch will not apply, is left out and listed here
    FAILED.write_text(json.dumps(failed, indent=1) + "\n")
    print(f"{len(table)} patches to {OUT}, {len(failed)} failed")


if __name__ == "__main__":
    main()
