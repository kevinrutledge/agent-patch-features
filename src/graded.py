"""Verify each stored patch against the diff its graded evaluation log applied.

Extracts the ``git status`` / ``git show`` / ``git diff`` span from ``test_output.txt``,
subtracts the base commit's own diff, and compares tracked-file added/removed line
multisets; re-executing mismatched patches lives in ``regrade.py``.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from patches import DATASET, DERIVED, S3_DIR, WANG_SUBMISSIONS, download

__all__ = [
    "ENVIRONMENT_FILES",
    "base_diff",
    "changed_lines",
    "compare",
    "graded_span",
    "main",
]

COMMITS = Path("data/raw/commits")

# Git quotes paths containing special characters (for example an agent file named ``compat.py"``).
DIFF_HEADER = re.compile(r'^diff --git (?:"a/.*"|a/\S+) (?:"b/(?P<quoted>.*)"|b/(?P<plain>\S+))$')

# Docker images pin dependencies in setup.py and pyproject.toml and add -rA to tox.ini before patching;
# graded edits to these files when absent from the stored patch come from the container environment.
ENVIRONMENT_FILES = {"setup.py", "pyproject.toml", "tox.ini"}

NEXT_COMMAND = "\n+ source /opt/miniconda3/bin/activate\n"
STATUS_MODIFIED = re.compile(r"^\tmodified:   (\S+)$", re.M)

# Cap parallel log and GitHub commit fetches to match the S3 connection pool size.
FETCH_WORKERS = 16


def graded_span(test_output: str, base_commit: str) -> str | None:
    """Return the log slice from ``git status`` to environment setup with shell trace lines removed.

    Returns ``None`` when the log lacks the expected git trace markers.
    """
    if test_output.startswith('"'):
        # Bash-only submissions serialize the entire log as a single JSON string.
        test_output = json.loads(test_output)

    # Newer harnesses pass ``-c core.fileMode=false`` so permission-only changes do not show as diffs.
    diff_pattern = rf"^\+ git (?:-c core\.fileMode=false )?diff {re.escape(base_commit)}\n"
    diff_match = re.search(diff_pattern, test_output, re.M)
    if diff_match is None:
        return None

    diff_command = diff_match.group(0)
    before = test_output[: diff_match.start()]
    after = test_output[diff_match.end() :]

    status_start = before.rfind("+ git status\n")
    if status_start == -1:
        return None

    span = before[status_start:] + after
    # Harnesses that skip the install jump directly from ``git diff`` to checking out test files.
    install_pos = span.find(NEXT_COMMAND)
    checkout_pos = span.find(f"\n+ git checkout {base_commit} ")
    candidate_ends = [position for position in (install_pos, checkout_pos) if position != -1]
    if not candidate_ends:
        return None

    end = min(candidate_ends)
    trace_lines = {"+ git status", "+ git show", diff_command.rstrip("\n")}
    kept_lines = [line for line in span[: end + 1].splitlines(keepends=True) if line.rstrip("\n") not in trace_lines]
    return "".join(kept_lines)


def changed_lines(diff: str) -> tuple[dict[str, Counter[str]], set[str]]:
    """Return per-file ``+``/``-`` line multisets and the set of newly created file paths.

    Combined merge diffs (``diff --cc``) reset the active file so their lines are ignored.
    """
    files: dict[str, Counter[str]] = {}
    created: set[str] = set()
    current_file: str | None = None
    lines = diff.splitlines()
    # Some submissions store headerless unified diffs; fall back to ``+++ b/`` only when no ``diff ``
    # header appears anywhere, because merge ``diff --cc`` blocks also contain ``+++ b/`` lines.
    is_plain_unified = not any(line.startswith("diff ") for line in lines)
    old_path_line = ""

    for line in lines:
        header = DIFF_HEADER.match(line)
        if header is not None:
            current_file = header.group("quoted") or header.group("plain")
            files.setdefault(current_file, Counter())
            continue
        if line.startswith("diff "):
            current_file = None
            continue

        if is_plain_unified and line.startswith(("--- a/", "--- /dev/null")):
            old_path_line = line
            continue
        if is_plain_unified and line.startswith("+++ b/"):
            current_file = line[len("+++ b/") :].split("\t")[0]
            files.setdefault(current_file, Counter())
            if old_path_line.startswith("--- /dev/null"):
                created.add(current_file)
            continue

        if current_file is None:
            continue
        if line.startswith("new file mode"):
            created.add(current_file)
        elif line.startswith(("+++ ", "--- ")):
            continue
        elif line.startswith(("+", "-")):
            files[current_file][line] += 1

    return files, created


def compare(patch: str, span: str | None, base_commit_diff: str) -> str:
    """Compare tracked lines in ``patch`` against the graded log ``span`` minus ``base_commit_diff``.

    Returns ``match`` when every tracked file matches and no extra non-environment file changed,
    ``no_log_diff`` when the log omitted ``git diff`` or printed an empty diff despite modified
    non-environment files in ``git status``, and ``mismatch`` otherwise.
    """
    if span is None:
        return "no_log_diff"

    patch_files, created_files = changed_lines(patch)
    graded_files, _ = changed_lines(span)
    base_files, _ = changed_lines(base_commit_diff)

    for file_path, lines in base_files.items():
        if file_path in graded_files:
            graded_files[file_path] -= lines

    graded_files = {file_path: lines for file_path, lines in graded_files.items() if lines}
    for env_file in ENVIRONMENT_FILES - set(patch_files):
        graded_files.pop(env_file, None)

    modified_in_status = set(STATUS_MODIFIED.findall(span)) - ENVIRONMENT_FILES
    if not graded_files and modified_in_status:
        return "no_log_diff"

    tracked_patch = {file_path: lines for file_path, lines in patch_files.items() if file_path not in created_files}
    if tracked_patch == graded_files:
        return "match"

    return "mismatch"


def base_diff(repo: str, sha: str) -> str:
    """Return the cached GitHub diff for ``sha`` in ``repo``, or empty text for merge commits."""
    cache_path = COMMITS / f"{sha}.diff"
    if cache_path.exists():
        return cache_path.read_text()

    parent_count = subprocess.run(
        ["gh", "api", f"repos/{repo}/commits/{sha}", "--jq", ".parents | length"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    diff_text = ""
    # Merge commits have multiple parents and ``git show`` prints no plain unified diff for them.
    if parent_count == "1":
        diff_text = subprocess.run(
            ["gh", "api", "-H", "Accept: application/vnd.github.diff", f"repos/{repo}/commits/{sha}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    COMMITS.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(diff_text)
    return cache_path.read_text()


def fetch_base_diff(commit: tuple[str, str]) -> str:
    """Unpack a ``(repo, sha)`` pair for parallel execution in ``ThreadPoolExecutor.map``."""
    repo, sha = commit
    return base_diff(repo, sha)


def main() -> None:
    patch_glob = f"{DERIVED}/patches/**/*.parquet"
    with duckdb.connect() as conn:
        dataset_rows = conn.execute(f"select instance_id, repo, base_commit from '{DATASET}'").fetchall()
        pairs = conn.execute(
            f"select submission, instance_id, patch from read_parquet('{patch_glob}', hive_partitioning=true)"
        ).fetchall()

    instances: dict[str, tuple[str, str]] = {
        instance_id: (repo, base_commit) for instance_id, repo, base_commit in dataset_rows
    }

    keys: list[str] = []
    for submission, instance_id, _ in pairs:
        keys.append(f"verified/{submission}/logs/{instance_id}/test_output.txt")
        keys.append(f"verified/{submission}/logs/{instance_id}/report.json")

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        list(pool.map(download, keys))
        base_diffs = dict(zip(instances, pool.map(fetch_base_diff, instances.values()), strict=True))

    rows: list[dict[str, object]] = []
    for submission, instance_id, patch in pairs:
        logs_dir = S3_DIR / f"verified/{submission}/logs/{instance_id}"
        test_output = (logs_dir / "test_output.txt").read_text(errors="replace")
        report = json.loads((logs_dir / "report.json").read_text())[instance_id]
        span = graded_span(test_output, instances[instance_id][1])
        rows.append(
            {
                "submission": submission,
                "instance_id": instance_id,
                "graded": compare(patch, span, base_diffs[instance_id]),
                "report_resolved": report["resolved"],
            }
        )

    out_path = DERIVED / "graded.parquet"
    pq.write_table(pa.Table.from_pylist(rows), out_path)

    for submission in WANG_SUBMISSIONS:
        counts = Counter(row["graded"] for row in rows if row["submission"] == submission)
        print(submission, dict(counts))

    labels_path = f"{DERIVED}/patchdiff_labels.parquet"
    with duckdb.connect() as conn:
        crosstab = conn.execute(
            f"""
            select g.graded, coalesce(l.patchdiff_difference, 'none') as patchdiff, count(*)
            from '{out_path}' g
            join '{labels_path}' l using (submission, instance_id)
            group by all
            order by all
            """
        ).fetchall()

    for graded_status, patchdiff_status, count in crosstab:
        print(f"{graded_status:12} {patchdiff_status:20} {count}")


if __name__ == "__main__":
    main()
