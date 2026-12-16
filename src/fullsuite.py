"""Run every developer test file of a SWE-bench Verified instance under one patch.

Applies the candidate or gold patch with the harness's apply sequence, executes
each discovered test file in sharded Docker containers or Kubernetes Indexed
Jobs, parses fenced per-file logs, and applies PatchDiff's flaky-test filter.
Kubernetes manifest and polling helpers live in ``fullsuite_k8s.py``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import duckdb
from swebench.harness.constants import END_TEST_OUTPUT, START_TEST_OUTPUT
from swebench.harness.log_parsers.python import MAP_REPO_TO_PARSER_PY
from swebench.harness.run_evaluation import GIT_APPLY_CMDS

from fullsuite_k8s import (
    NAMESPACE,
    job_manifests,
    job_name,
    job_outcome,
    kubectl,
    run_job,
    succeeded_pods,
)
from patches import DATASET, DERIVED

__all__ = [
    "NAMESPACE",
    "RUNS",
    "build_script",
    "command_prefix",
    "confirmed_tests",
    "differing_tests",
    "directive",
    "gold_timeouts",
    "is_test_file",
    "job_manifests",
    "job_name",
    "job_outcome",
    "kubectl",
    "label_instance",
    "load_candidate",
    "load_row",
    "main",
    "parse_output",
    "run_job",
    "run_shard",
    "run_side",
    "setup_script",
    "statuses",
    "succeeded_pods",
]

RUNS = Path("data/runs")
FILE_TIMEOUT = 3600
FLAKY_REPEATS = 20

# GNU coreutils ``timeout`` exits 124 when a test file hits the per-file wall limit.
TIMEOUT_EXIT_CODE = 124

PASSED_STATUSES = frozenset({"PASSED"})
FAILED_STATUSES = frozenset({"FAILED", "ERROR"})
FILE_MARKER = re.compile(r"^>>>>> FILE (\S+) RUN (\d+)$", re.M)
END_MARKER = re.compile(r"^>>>>> END (\S+) RUN (\d+) EXIT (\d+) SECONDS (\S+)$", re.M)
SYMPY_FILE_STATUS = re.compile(r"\s+\[(OK|FAIL)\]$", re.M)


def is_test_file(file_path: str) -> bool:
    """Return whether ``file_path`` matches PatchDiff's developer test file selection rule."""
    if not file_path.endswith(".py"):
        return False
    if os.path.basename(file_path) in ["__init__.py"]:
        return False
    if os.path.basename(file_path) in ["test_requests.py"]:
        return True
    path_parts = list(Path(file_path).parts)
    return any((s in ["tests", "testing", "pytest.py"]) for s in path_parts)


def directive(repo: str, path: str) -> str:
    """Return the test-runner target argument for ``path`` (Django uses dotted module labels)."""
    if repo != "django/django":
        return path
    if path.endswith(".py"):
        path = path[: -len(".py")]
    if path.startswith("tests/"):
        path = path[len("tests/") :]
    return path.replace("/", ".")


# Capture source once at import time so in-flight edits during a long run cannot corrupt generated scripts.
RULE_SOURCE = inspect.getsource(is_test_file)
DIRECTIVE_SOURCE = inspect.getsource(directive)


def test_command_line(eval_script: str) -> str:
    return eval_script.split(f": '{START_TEST_OUTPUT}'\n")[1].split(f"\n: '{END_TEST_OUTPUT}'")[0]


def command_prefix(repo: str, eval_script: str, test_patch: str) -> str:
    """Return the instance test command with its trailing test-patch file arguments stripped."""
    directives = {directive(repo, path) for path in re.findall(r"^diff --git a/\S+ b/(\S+)$", test_patch, re.M)}
    tokens = test_command_line(eval_script).split(" ")
    for index, token in enumerate(tokens):
        if token in directives:
            return " ".join(tokens[:index])
    return " ".join(tokens)


def setup_script(eval_script: str) -> str:
    """Return the portion of ``eval_script`` before the start-of-tests marker."""
    return eval_script.split(f": '{START_TEST_OUTPUT}'\n")[0]


def build_script(repo: str, eval_script: str, test_patch: str, repeats: int = 1, timeout: int = FILE_TIMEOUT) -> str:
    """Render the sharded container script reading ``/work/patch.diff`` and optional file lists."""
    attempts = "\n".join(f'    "{command}"' for command in GIT_APPLY_CMDS)
    prefix = command_prefix(repo, eval_script, test_patch)
    return f"""#!/bin/bash
set -uo pipefail
SHARD_INDEX="${{SHARD_INDEX:-${{JOB_COMPLETION_INDEX:-0}}}}"
SHARD_COUNT="${{SHARD_COUNT:-1}}"
cd /testbed
git config --global --add safe.directory /testbed
applied=0
attempts=(
{attempts}
)
for attempt in "${{!attempts[@]}}"; do
    if [ "$attempt" -gt 0 ]; then
        git checkout -- . ; git clean -fd
    fi
    if ${{attempts[$attempt]}} /work/patch.diff; then
        applied=1
        break
    fi
done
if [ "$applied" -eq 0 ] && git apply --check --reverse /work/patch.diff; then
    applied=1
fi
if [ "$applied" -eq 0 ]; then
    echo ">>>>> PATCH FAILED"
    exit 3
fi
echo ">>>>> PATCH APPLIED"
{setup_script(eval_script)}
set +x
cd /testbed
cat > /tmp/run_one.sh <<'EOF_RUN_ONE'
#!/bin/bash
{prefix} "$1"
EOF_RUN_ONE
cat > /tmp/discover.py <<'EOF_DISCOVER'
import os
import sys
from pathlib import Path
{RULE_SOURCE}
{DIRECTIVE_SOURCE}
for line in sys.stdin:
    path = line.strip()[2:]
    if path and is_test_file(path):
        print(path, directive("{repo}", path), sep="\\t")
EOF_DISCOVER
if [ -f /work/files.txt ]; then
    cp /work/files.txt /tmp/files.txt
else
    find . -type f | /opt/miniconda3/bin/python /tmp/discover.py | sort > /tmp/files.txt || {{
        echo ">>>>> DISCOVERY FAILED"
        exit 4
    }}
fi
# awk's two-file idiom reads an empty first file as the second, so guard with -s.
if [ -s /work/exclude.txt ]; then
    listed=$(wc -l < /tmp/files.txt)
    awk -F'\t' 'NR == FNR {{skip[$0]; next}} !($1 in skip)' /work/exclude.txt /tmp/files.txt > /tmp/kept.txt
    mv /tmp/kept.txt /tmp/files.txt
    echo ">>>>> EXCLUDED $((listed - $(wc -l < /tmp/files.txt)))"
fi
echo ">>>>> FILES $(wc -l < /tmp/files.txt) SHARD $SHARD_INDEX OF $SHARD_COUNT"
if [ ! -s /tmp/files.txt ]; then
    echo ">>>>> DISCOVERY FAILED"
    exit 4
fi
index=0
while IFS=$'\\t' read -r file target; do
    for run in $(seq 1 {repeats}); do
        if [ $((index % SHARD_COUNT)) -eq "$SHARD_INDEX" ]; then
            echo ">>>>> FILE $file RUN $run"
            start=$(date +%s.%N)
            timeout {timeout} bash /tmp/run_one.sh "$target" 2>&1 < /dev/null
            code=$?
            echo ""
            echo ">>>>> END $file RUN $run EXIT $code SECONDS $(awk "BEGIN {{print $(date +%s.%N) - $start}}")"
        fi
        index=$((index + 1))
    done
done < /tmp/files.txt
echo ">>>>> SHARD DONE"
"""


def parse_output(repo: str, output: str) -> list[dict[str, Any]]:
    """Parse fenced shard logs into per-file status records, dropping timed-out file statuses."""
    parser = MAP_REPO_TO_PARSER_PY[repo]
    records: list[dict[str, Any]] = []

    for start in FILE_MARKER.finditer(output):
        file_name = start.group(1)
        run_number = int(start.group(2))
        end = END_MARKER.search(output, start.end())
        if end is None:
            records.append({"file": file_name, "run": run_number, "exit": None, "seconds": None, "tests": {}})
            continue

        exit_code = int(end.group(3))
        tests: dict[str, str] = {}
        if exit_code != TIMEOUT_EXIT_CODE:
            section = output[start.end() : end.start()]
            if repo == "sympy/sympy":
                # SymPy appends a file-level [OK]/[FAIL] suffix on the final test line that SWE-bench's parser keeps.
                section = SYMPY_FILE_STATUS.sub("", section)
            for test_name, status in parser(section, None).items():
                key = test_name if test_name.startswith(file_name) else f"{file_name}::{test_name}"
                tests[key] = status

        records.append(
            {
                "file": file_name,
                "run": run_number,
                "exit": exit_code,
                "seconds": float(end.group(4)),
                "tests": tests,
            }
        )
    return records


def statuses(records: list[dict[str, Any]], run: int = 1) -> dict[str, str]:
    merged: dict[str, str] = {}
    for record in records:
        if record["run"] == run:
            merged.update(record["tests"])
    return merged


def gold_timeouts(records: list[dict[str, Any]]) -> list[str]:
    """Return sorted test files killed by the per-file timeout under gold."""
    return sorted({record["file"] for record in records if record["exit"] == TIMEOUT_EXIT_CODE})


def differing_tests(gold: dict[str, str], candidate: dict[str, str]) -> set[str]:
    """Return tests passing under gold that fail or error under the candidate patch."""
    return {
        test for test, status in gold.items() if status in PASSED_STATUSES and candidate.get(test) in FAILED_STATUSES
    }


def confirmed_tests(
    differing: set[str],
    gold_reruns: list[dict[str, Any]],
    candidate_reruns: list[dict[str, Any]],
) -> set[str]:
    """Keep differing tests that pass in every gold rerun and fail in at least one candidate rerun."""
    consistently_passing_gold = set(differing)
    for run in sorted({record["run"] for record in gold_reruns}):
        passed = {test for test, status in statuses(gold_reruns, run).items() if status in PASSED_STATUSES}
        consistently_passing_gold &= passed

    failed_in_candidate: set[str] = set()
    for run in sorted({record["run"] for record in candidate_reruns}):
        failed_in_candidate |= {
            test for test, status in statuses(candidate_reruns, run).items() if status in FAILED_STATUSES
        }
    return consistently_passing_gold & failed_in_candidate


def load_row(instance_id: str) -> dict[str, Any]:
    cursor = duckdb.execute(f"select * from '{DATASET}' where instance_id = ?", [instance_id])
    names = [column[0] for column in cursor.description]
    return dict(zip(names, cursor.fetchall()[0], strict=True))


def load_candidate(instance_id: str, submission: str) -> str:
    patch_glob = f"{DERIVED}/patches/**/*.parquet"
    rows = duckdb.execute(
        f"select patch from read_parquet('{patch_glob}', hive_partitioning=true) "
        f"where instance_id = ? and submission = ?",
        [instance_id, submission],
    ).fetchall()
    return str(rows[0][0])


def run_shard(image: str, work: Path, shard: int, shards: int, log: Path) -> float:
    """Execute one local Docker shard container, capture combined output to ``log``, and return wall seconds."""
    started = time.monotonic()
    command = [
        "docker",
        "run",
        "--rm",
        "--platform",
        "linux/amd64",
        "-e",
        f"SHARD_INDEX={shard}",
        "-e",
        f"SHARD_COUNT={shards}",
        "-v",
        f"{work.resolve()}:/work:ro",
        image,
        "/bin/bash",
        "/work/run.sh",
    ]
    with log.open("w") as out:
        subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=False)
    return time.monotonic() - started


def prepare_work_inputs(
    row: dict[str, Any],
    patch: str,
    repeats: int,
    files: list[str] | None,
    exclude: list[str] | None,
) -> dict[str, str]:
    inputs = {
        "patch.diff": patch,
        "run.sh": build_script(row["repo"], row["eval_script"], row["test_patch"], repeats),
    }
    if files is not None:
        inputs["files.txt"] = "".join(f"{file}\t{directive(row['repo'], file)}\n" for file in files)
    if exclude:
        inputs["exclude.txt"] = "".join(f"{file}\n" for file in exclude)
    return inputs


def reset_work_dir(work: Path, out: Path, inputs: dict[str, str], shards_path: Path, shards: int) -> None:
    work.mkdir(parents=True, exist_ok=True)
    for existing in work.iterdir():
        existing.unlink()
    for name, text in inputs.items():
        (work / name).write_text(text)
    for old_log in out.glob("shard-*.log"):
        old_log.unlink()
    shards_path.write_text(json.dumps(shards) + "\n")


def run_side(
    row: dict[str, Any],
    image: str,
    side: str,
    patch: str,
    out: Path,
    shards: int,
    parallel: int,
    repeats: int,
    files: list[str] | None,
    executor: str = "docker",
    exclude: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run one patch across ``shards`` containers with checkpointed resume on unchanged inputs."""
    work = out / "work"
    inputs = prepare_work_inputs(row, patch, repeats, files, exclude)

    records_path = out / "records.json"
    shards_path = out / "shards.json"
    unchanged = work.is_dir() and {path.name: path.read_text() for path in work.iterdir()} == inputs
    if records_path.exists() and unchanged:
        return list(json.loads(records_path.read_text()))

    records_path.unlink(missing_ok=True)
    # Local Docker runs can reuse finished shards when inputs and shard count match; Indexed Jobs always run fresh.
    resumable = (
        unchanged and executor == "docker" and shards_path.exists() and json.loads(shards_path.read_text()) == shards
    )
    if not resumable:
        reset_work_dir(work, out, inputs, shards_path, shards)

    logs = [out / f"shard-{shard}.log" for shard in range(shards)]
    walls: list[float | None]
    if executor == "kubernetes":
        walls = list(run_job(image, work, shards, parallel, logs, out))
    else:
        pending = [
            shard
            for shard in range(shards)
            if not logs[shard].exists() or ">>>>> SHARD DONE" not in logs[shard].read_text(errors="replace")
        ]
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            durations = pool.map(lambda shard: run_shard(image, work, shard, shards, logs[shard]), pending)
            ran = dict(zip(pending, durations, strict=True))
        walls = [ran.get(shard) for shard in range(shards)]

    records: list[dict[str, Any]] = []
    for log in logs:
        text = log.read_text(errors="replace")
        if ">>>>> PATCH FAILED" in text:
            raise RuntimeError(f"{side} patch did not apply, see {log}")
        if ">>>>> DISCOVERY FAILED" in text or ">>>>> SHARD DONE" not in text:
            raise RuntimeError(f"{side} shard did not run its files, see {log}")
        records.extend(parse_output(row["repo"], text))

    (out / "walls.json").write_text(
        json.dumps({"executor": executor, "shards": shards, "parallel": parallel, "seconds": walls}) + "\n"
    )
    records_path.write_text(json.dumps(records) + "\n")
    return records


def label_instance(
    instance_id: str,
    submissions: list[str],
    shards: int,
    parallel: int,
    executor: str,
) -> list[dict[str, Any]]:
    """Label each candidate patch against one gold run with PatchDiff's 20x flaky rerun filter."""
    row = load_row(instance_id)
    image = f"sweb-eval/{instance_id}:pilot"
    base = RUNS / instance_id

    gold = run_side(row, image, "gold", row["patch"], base / "gold", shards, parallel, 1, None, executor)
    skipped = gold_timeouts(gold)

    candidates: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    differing: dict[str, set[str]] = {}
    for submission in submissions:
        patch = load_candidate(instance_id, submission)
        records = run_side(
            row,
            image,
            submission,
            patch,
            base / submission,
            shards,
            parallel,
            1,
            None,
            executor,
            exclude=skipped,
        )
        candidates[submission] = (patch, records)
        differing[submission] = differing_tests(statuses(gold), statuses(records))

    rerun_files = sorted({test.split("::")[0] for tests in differing.values() for test in tests})
    gold_reruns: list[dict[str, Any]] = []
    if rerun_files:
        gold_reruns = run_side(
            row,
            image,
            "gold",
            row["patch"],
            base / "gold-reruns",
            min(len(rerun_files) * FLAKY_REPEATS, shards),
            parallel,
            FLAKY_REPEATS,
            rerun_files,
            executor,
        )

    # Confirmation requires passing in every gold rerun, so candidate reruns skip gold-timed-out files.
    rerun_skipped = gold_timeouts(gold_reruns)
    labels: list[dict[str, Any]] = []
    for submission, (patch, records) in candidates.items():
        confirmed: set[str] = set()
        files = sorted({test.split("::")[0] for test in differing[submission]} - set(rerun_skipped))
        if files:
            candidate_reruns = run_side(
                row,
                image,
                submission,
                patch,
                base / f"{submission}-reruns",
                min(len(files) * FLAKY_REPEATS, shards),
                parallel,
                FLAKY_REPEATS,
                files,
                executor,
            )
            confirmed = confirmed_tests(differing[submission], gold_reruns, candidate_reruns)

        label: dict[str, Any] = {
            "instance_id": instance_id,
            "submission": submission,
            "wrong": bool(confirmed),
            "confirmed": sorted(confirmed),
            "differing": sorted(differing[submission]),
            "timeouts": sorted({rec["file"] for rec in gold + records if rec["exit"] == TIMEOUT_EXIT_CODE}),
            "skipped_after_gold_timeout": skipped,
            "reruns_skipped_after_gold_timeout": rerun_skipped,
        }
        (base / f"label-{submission}.json").write_text(json.dumps(label, indent=2) + "\n")
        labels.append(label)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--instance", required=True)
    parser.add_argument("--submission", action="append", required=True, help="repeat to label several on one gold run")
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--executor", choices=["docker", "kubernetes"], default="docker")
    args = parser.parse_args()
    for label in label_instance(args.instance, args.submission, args.shards, args.parallel, args.executor):
        print(json.dumps(label, indent=2))


if __name__ == "__main__":
    main()
