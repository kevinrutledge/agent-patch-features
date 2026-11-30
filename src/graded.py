"""Checks each of the 877 resolved patches against the diff its graded run applied.

The harness log, `logs/<instance>/test_output.txt` beside `patch.diff` in the submissions bucket, runs `git status`,
`git show`, and `git diff <base_commit>` after the patch is applied and before the install. The trace lines go to
stderr and the output to stdout, so the trace line of `git diff` can land inside the output of `git show`, while the
output itself stays in order. The check takes the log from `git status` to the install, drops the three trace lines,
and subtracts the base commit's own diff, which `git show` printed. What is left is the working tree the resolved
verdict was earned on.

A file the patch creates is untracked, so it never appears in `git diff`, and only the tracked files are compared.
Lines are compared per file as multisets of added and removed lines, so a hunk the apply chain placed at another
offset still matches.
"""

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

__all__ = ["main", "graded_span", "changed_lines", "compare"]

COMMITS = Path("data/raw/commits")
# git quotes a path with a special character, a file an agent named `compat.py"` among them
DIFF_HEADER = re.compile(r'^diff --git (?:"a/.*"|a/\S+) (?:"b/(?P<quoted>.*)"|b/(?P<plain>\S+))$')
# the images pin dependencies in setup.py and pyproject.toml and add -rA to tox.ini before any patch, and an older
# image does not, so a graded change to one of these files the patch does not touch is the environment's
ENVIRONMENT_FILES = {"setup.py", "pyproject.toml", "tox.ini"}
NEXT_COMMAND = "\n+ source /opt/miniconda3/bin/activate\n"
STATUS_MODIFIED = re.compile(r"^\tmodified:   (\S+)$", re.M)


def graded_span(test_output: str, base_commit: str) -> str | None:
    """The log from `git status` to the install with the trace lines of the three git commands dropped, or None when
    the log does not run them."""
    if test_output.startswith('"'):
        # the bash-only submissions store the whole log as one JSON string
        test_output = json.loads(test_output)
    # the newer harness runs the diff with core.fileMode off, so a mode-only change does not show as a diff
    found = re.search(rf"^\+ git (?:-c core\.fileMode=false )?diff {re.escape(base_commit)}\n", test_output, re.M)
    if found is None:
        return None
    diff_command = found.group(0)
    before, after = test_output[: found.start()], test_output[found.end() :]
    status_start = before.rfind("+ git status\n")
    if status_start == -1:
        return None
    span = before[status_start:] + after
    # a harness that skips the install goes straight from the diff to checking out the test files
    ends = [found for found in (span.find(NEXT_COMMAND), span.find(f"\n+ git checkout {base_commit} ")) if found != -1]
    if not ends:
        return None
    end = min(ends)
    trace = {"+ git status", "+ git show", diff_command.rstrip("\n")}
    return "".join(line for line in span[: end + 1].splitlines(keepends=True) if line.rstrip("\n") not in trace)


def changed_lines(diff: str) -> tuple[dict[str, Counter[str]], set[str]]:
    """Each modified file's added and removed lines, keyed `+line` and `-line`, and the set of files the diff creates.

    A combined diff of a merge, `diff --cc`, starts no file, so its lines are skipped.
    """
    files: dict[str, Counter[str]] = {}
    created: set[str] = set()
    current: str | None = None
    # some submissions store a plain unified diff with no `diff --git` line, so `+++ b/` starts each file there, and
    # only in text with no `diff` line at all, since a merge's `diff --cc` also prints `+++ b/` lines to skip
    plain = not any(line.startswith("diff ") for line in diff.splitlines())
    old_path = ""
    for line in diff.splitlines():
        header = DIFF_HEADER.match(line)
        if header is not None:
            current = header.group("quoted") or header.group("plain")
            files.setdefault(current, Counter())
            continue
        if line.startswith("diff "):
            current = None
            continue
        if plain and line.startswith(("--- a/", "--- /dev/null")):
            old_path = line
            continue
        if plain and line.startswith("+++ b/"):
            current = line[len("+++ b/") :].split("\t")[0]
            files.setdefault(current, Counter())
            if old_path.startswith("--- /dev/null"):
                created.add(current)
            continue
        if current is None:
            continue
        if line.startswith("new file mode"):
            created.add(current)
        elif line.startswith("+++ ") or line.startswith("--- "):
            continue
        elif line.startswith("+") or line.startswith("-"):
            files[current][line] += 1
    return files, created


def compare(patch: str, span: str | None, base_diff: str) -> str:
    """`match` when every tracked file the patch changes was graded with the same lines, and nothing else was graded
    but the environment's files.

    `no_log_diff` when the log runs no `git diff`, or prints an empty one while its `git status` lists a modified file
    outside the environment's. `mismatch` otherwise.
    """
    if span is None:
        return "no_log_diff"
    patch_files, created = changed_lines(patch)
    graded, _ = changed_lines(span)
    base, _ = changed_lines(base_diff)
    for file, lines in base.items():
        if file in graded:
            graded[file] -= lines
    graded = {file: lines for file, lines in graded.items() if lines}
    for file in ENVIRONMENT_FILES - set(patch_files):
        graded.pop(file, None)
    if not graded and set(STATUS_MODIFIED.findall(span)) - ENVIRONMENT_FILES:
        return "no_log_diff"
    tracked = {file: lines for file, lines in patch_files.items() if file not in created}
    if tracked == graded:
        return "match"
    return "mismatch"


def base_diff(repo: str, sha: str) -> str:
    """The base commit's diff from GitHub, the text `git show` printed. Empty for a merge, whose `git show` prints no
    plain diff."""
    path = COMMITS / f"{sha}.diff"
    if not path.exists():
        parents = subprocess.run(
            ["gh", "api", f"repos/{repo}/commits/{sha}", "--jq", ".parents | length"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
        text = ""
        if parents == "1":
            text = subprocess.run(
                ["gh", "api", "-H", "Accept: application/vnd.github.diff", f"repos/{repo}/commits/{sha}"],
                capture_output=True, text=True, check=True,
            ).stdout  # fmt: skip
        COMMITS.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return path.read_text()


def main() -> None:
    instances = {
        instance_id: (repo, base_commit)
        for instance_id, repo, base_commit in duckdb.execute(
            f"select instance_id, repo, base_commit from '{DATASET}'"
        ).fetchall()
    }
    glob = f"{DERIVED}/patches/**/*.parquet"
    pairs = duckdb.execute(
        f"select submission, instance_id, patch from read_parquet('{glob}', hive_partitioning=true)"
    ).fetchall()
    keys = []
    for submission, instance_id, _ in pairs:
        keys.append(f"verified/{submission}/logs/{instance_id}/test_output.txt")
        keys.append(f"verified/{submission}/logs/{instance_id}/report.json")
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(download, keys))
        bases = dict(zip(instances, pool.map(lambda pair: base_diff(*pair), instances.values()), strict=True))
    rows = []
    for submission, instance_id, patch in pairs:
        logs = S3_DIR / f"verified/{submission}/logs/{instance_id}"
        test_output = (logs / "test_output.txt").read_text(errors="replace")
        report = json.loads((logs / "report.json").read_text())[instance_id]
        span = graded_span(test_output, instances[instance_id][1])
        rows.append(
            {
                "submission": submission,
                "instance_id": instance_id,
                "graded": compare(patch, span, bases[instance_id]),
                "report_resolved": report["resolved"],
            }
        )
    out = DERIVED / "graded.parquet"
    pq.write_table(pa.Table.from_pylist(rows), out)
    for submission in WANG_SUBMISSIONS:
        counts = Counter(row["graded"] for row in rows if row["submission"] == submission)
        print(submission, dict(counts))
    labels = f"{DERIVED}/patchdiff_labels.parquet"
    crosstab = duckdb.execute(
        f"""
        select g.graded, coalesce(l.patchdiff_difference, 'none') as patchdiff, count(*)
        from '{out}' g join '{labels}' l using (submission, instance_id)
        group by all order by all
        """
    ).fetchall()
    for graded, patchdiff, count in crosstab:
        print(f"{graded:12} {patchdiff:20} {count}")


if __name__ == "__main__":
    main()
