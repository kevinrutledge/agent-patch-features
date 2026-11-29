"""Runs every developer test file of a SWE-bench Verified instance under one patch, the run Wang, Pradel, and Liu
labeled the 877 patches with.

The container applies the patch with the harness's own chain of apply commands, runs the row's `eval_script` up to
its start-of-tests marker, which installs the repo and applies the test patch, and then runs each file PatchDiff's
`is_test_file` selects as its own invocation of the row's test command. Nothing in the source is instrumented, unlike
PatchDiff, which wraps every function the patch modified in a call-trace decorator before it runs the tests.

The files are split into shards by index, so one script runs as N local containers or as a Kubernetes Indexed Job.
The patch and an optional file list are mounted at /work, and each file's output is fenced by markers the parser
splits on.
"""

import argparse
import hashlib
import inspect
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import yaml
from swebench.harness.constants import END_TEST_OUTPUT, START_TEST_OUTPUT
from swebench.harness.log_parsers.python import MAP_REPO_TO_PARSER_PY
from swebench.harness.run_evaluation import GIT_APPLY_CMDS

from patches import DATASET, DERIVED

__all__ = [
    "main",
    "is_test_file",
    "directive",
    "command_prefix",
    "setup_script",
    "build_script",
    "parse_output",
    "differing_tests",
    "gold_timeouts",
    "confirmed_tests",
    "job_manifests",
    "job_outcome",
    "succeeded_pods",
    "label_instance",
]

RUNS = Path("data/runs")
NAMESPACE = "agent-patch-features"
FILE_TIMEOUT = 3600
JOB_POLL_SECONDS = 10
FLAKY_REPEATS = 20
PASSED = {"PASSED"}
FAILED = {"FAILED", "ERROR"}
FILE_MARKER = re.compile(r"^>>>>> FILE (\S+) RUN (\d+)$", re.M)
END_MARKER = re.compile(r"^>>>>> END (\S+) RUN (\d+) EXIT (\d+) SECONDS (\S+)$", re.M)
SYMPY_FILE_STATUS = re.compile(r"\s+\[(OK|FAIL)\]$", re.M)


def is_test_file(file_path: str) -> bool:
    """PatchDiff's rule: a .py file other than __init__.py under a tests or testing directory, or test_requests.py."""
    if not file_path.endswith(".py"):
        return False
    if os.path.basename(file_path) in ["__init__.py"]:
        return False
    if os.path.basename(file_path) in ["test_requests.py"]:
        return True
    path_parts = list(Path(file_path).parts)
    return any((s in ["tests", "testing", "pytest.py"]) for s in path_parts)


def directive(repo: str, path: str) -> str:
    """The argument the test command takes for a file. Django's runner takes a module label under tests/."""
    if repo != "django/django":
        return path
    if path.endswith(".py"):
        path = path[: -len(".py")]
    if path.startswith("tests/"):
        path = path[len("tests/") :]
    return path.replace("/", ".")


# read once at import, since inspect reads the file on each call and an edit during a run would copy the wrong lines
RULE_SOURCE = inspect.getsource(is_test_file)
DIRECTIVE_SOURCE = inspect.getsource(directive)


def test_command_line(eval_script: str) -> str:
    return eval_script.split(f": '{START_TEST_OUTPUT}'\n")[1].split(f"\n: '{END_TEST_OUTPUT}'")[0]


def command_prefix(repo: str, eval_script: str, test_patch: str) -> str:
    """The row's test command without its file arguments, the tokens before the first test-patch directive."""
    directives = {directive(repo, path) for path in re.findall(r"^diff --git a/\S+ b/(\S+)$", test_patch, re.M)}
    tokens = test_command_line(eval_script).split(" ")
    for index, token in enumerate(tokens):
        if token in directives:
            return " ".join(tokens[:index])
    return " ".join(tokens)


def setup_script(eval_script: str) -> str:
    """The row's `eval_script` up to the start-of-tests marker: the environment, the install, and the test patch."""
    return eval_script.split(f": '{START_TEST_OUTPUT}'\n")[0]


def build_script(repo: str, eval_script: str, test_patch: str, repeats: int = 1, timeout: int = FILE_TIMEOUT) -> str:
    """The container script. It reads /work/patch.diff, and /work/files.txt, tab-separated file and directive
    lines, when present in place of discovery. /work/exclude.txt names files to drop from the list, one a line.

    SHARD_INDEX and SHARD_COUNT pick every SHARD_COUNT-th run of a file starting at SHARD_INDEX, so the reruns of one
    slow file spread over the shards, with JOB_COMPLETION_INDEX, a Kubernetes Indexed Job's index, as the default
    index.
    """
    attempts = "\n".join(f'    "{command}"' for command in GIT_APPLY_CMDS)
    rule = RULE_SOURCE
    to_directive = DIRECTIVE_SOURCE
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
{rule}
{to_directive}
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
# awk's two-file idiom reads an empty first file as the second, so an empty list is never applied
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


def parse_output(repo: str, output: str) -> list[dict]:
    """One record per file run: the file, the run number, the exit code, the seconds, and each test's status.

    A run the timeout killed has exit code 124 and keeps no statuses, as PatchDiff drops a timed-out file's output.
    Test names are prefixed with the file, PatchDiff's key.
    """
    parser = MAP_REPO_TO_PARSER_PY[repo]
    records: list[dict] = []
    for start in FILE_MARKER.finditer(output):
        end = END_MARKER.search(output, start.end())
        if end is None:
            records.append(
                {"file": start.group(1), "run": int(start.group(2)), "exit": None, "seconds": None, "tests": {}}
            )
            continue
        file = start.group(1)
        exit_code = int(end.group(3))
        tests: dict[str, str] = {}
        if exit_code != 124:
            section = output[start.end() : end.start()]
            if repo == "sympy/sympy":
                # sympy's runner ends a file's last test line with the file's status, which SWE-bench's parser does
                # not strip, so that test is otherwise read only from its failure banner, under a key gold never has
                section = SYMPY_FILE_STATUS.sub("", section)
            for name, status in parser(section, None).items():
                key = name if name.startswith(file) else f"{file}::{name}"
                tests[key] = status
        records.append(
            {
                "file": file,
                "run": int(start.group(2)),
                "exit": exit_code,
                "seconds": float(end.group(4)),
                "tests": tests,
            }
        )
    return records


def statuses(records: list[dict], run: int = 1) -> dict[str, str]:
    merged: dict[str, str] = {}
    for record in records:
        if record["run"] == run:
            merged.update(record["tests"])
    return merged


def gold_timeouts(records: list[dict]) -> list[str]:
    """The files the timeout killed. Such a file keeps no statuses, so no test in it passes under gold and the
    candidate side can skip it without changing a label."""
    return sorted({record["file"] for record in records if record["exit"] == 124})


def differing_tests(gold: dict[str, str], candidate: dict[str, str]) -> set[str]:
    """Tests that pass under the gold patch and fail or error under the candidate, PatchDiff's first-pass label."""
    return {test for test, status in gold.items() if status in PASSED and candidate.get(test) in FAILED}


def confirmed_tests(differing: set[str], gold_reruns: list[dict], candidate_reruns: list[dict]) -> set[str]:
    """PatchDiff's flaky filter: kept when it passes in every gold rerun and fails in at least one candidate rerun."""
    kept = set(differing)
    for run in sorted({record["run"] for record in gold_reruns}):
        passed = {test for test, status in statuses(gold_reruns, run).items() if status in PASSED}
        kept &= passed
    failed_once: set[str] = set()
    for run in sorted({record["run"] for record in candidate_reruns}):
        failed_once |= {test for test, status in statuses(candidate_reruns, run).items() if status in FAILED}
    return kept & failed_once


def load_row(instance_id: str) -> dict:
    cursor = duckdb.execute(f"select * from '{DATASET}' where instance_id = ?", [instance_id])
    names = [column[0] for column in cursor.description]
    return dict(zip(names, cursor.fetchall()[0], strict=True))


def load_candidate(instance_id: str, submission: str) -> str:
    glob = f"{DERIVED}/patches/**/*.parquet"
    rows = duckdb.execute(
        f"select patch from read_parquet('{glob}', hive_partitioning=true) where instance_id = ? and submission = ?",
        [instance_id, submission],
    ).fetchall()
    return rows[0][0]


def run_shard(image: str, work: Path, shard: int, shards: int, log: Path) -> float:
    """One container for one shard, its output written to `log`. Returns the wall seconds."""
    started = time.monotonic()
    command = [
        "docker", "run", "--rm", "--platform", "linux/amd64",
        "-e", f"SHARD_INDEX={shard}", "-e", f"SHARD_COUNT={shards}",
        "-v", f"{work.resolve()}:/work:ro",
        image, "/bin/bash", "/work/run.sh",
    ]  # fmt: skip
    with log.open("w") as out:
        subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=False)
    return time.monotonic() - started


def job_manifests(name: str, image: str, work: dict[str, str], shards: int, parallel: int, cpu: str, memory: str,
                  deadline: int) -> list[dict]:  # fmt: skip
    """The ConfigMap with the script and its inputs, and the Indexed Job that runs one shard per completion index.

    The image keeps a non-latest tag and IfNotPresent, so the kubelet runs the amd64 image already in the engine
    rather than pulling for the arm64 node.
    """
    config_map = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": name, "namespace": NAMESPACE},
        "data": work,
    }
    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": NAMESPACE},
        "spec": {
            "completionMode": "Indexed",
            "completions": shards,
            "parallelism": parallel,
            "backoffLimitPerIndex": 0,
            # a pod evicted by a node drain or a spot reclaim carries DisruptionTarget, so it reruns without failing its index
            "podFailurePolicy": {"rules": [{"action": "Ignore", "onPodConditions": [{"type": "DisruptionTarget"}]}]},
            "activeDeadlineSeconds": deadline,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "shard",
                            "image": image,
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["/bin/bash", "/work/run.sh"],
                            "env": [{"name": "SHARD_COUNT", "value": str(shards)}],
                            "resources": {"requests": {"cpu": cpu, "memory": memory}, "limits": {"memory": memory}},
                            "volumeMounts": [{"name": "work", "mountPath": "/work", "readOnly": True}],
                        }
                    ],
                    "volumes": [{"name": "work", "configMap": {"name": name}}],
                }
            },
        },
    }
    return [config_map, job]


def job_name(out: Path) -> str:
    """A DNS label from the run directory, hashed to stay under 63 characters."""
    digest = hashlib.sha256(str(out).encode()).hexdigest()[:10]
    stem = re.sub(r"[^a-z0-9]+", "-", out.parent.name.lower() + "-" + out.name.lower())[:40].strip("-")
    return f"fs-{stem}-{digest}"


def kubectl(*args: str, stdin: str | None = None) -> str:
    result = subprocess.run(["kubectl", *args], input=stdin, capture_output=True, text=True, check=True)
    return result.stdout


def job_outcome(status: dict) -> str | None:
    """The Job's outcome, "Complete" or a failure naming the failed indexes, or None while it still runs."""
    conditions = {condition["type"]: condition["status"] for condition in status.get("conditions", [])}
    if conditions.get("Complete") == "True":
        return "Complete"
    if conditions.get("Failed") == "True":
        return f"failed indexes {status.get('failedIndexes', 'unknown')}"
    return None


def succeeded_pods(pods: list[dict]) -> dict[int, dict]:
    """Each completion index's succeeded pod, so a rerun's log is read rather than the evicted pod's."""
    chosen = {}
    for pod in pods:
        if pod["status"].get("phase") == "Succeeded":
            chosen[int(pod["metadata"]["annotations"]["batch.kubernetes.io/job-completion-index"])] = pod
    return chosen


def run_job(image: str, work: Path, shards: int, parallel: int, logs: list[Path], out: Path) -> list[float]:
    """Runs the shards as one Indexed Job, writes each index's pod log, and returns each pod's run seconds."""
    name = job_name(out)
    files = {path.name: path.read_text() for path in work.iterdir()}
    manifests = job_manifests(name, image, files, shards, parallel, "1", "2Gi", 6 * 3600)
    kubectl("apply", "-f", "-", stdin=yaml.safe_dump({"apiVersion": "v1", "kind": "Namespace",
                                                       "metadata": {"name": NAMESPACE}}))  # fmt: skip
    kubectl("apply", "-f", "-", stdin=yaml.safe_dump_all(manifests))
    try:
        deadline = time.monotonic() + 6 * 3600
        outcome = None
        while outcome is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"job {name} did not finish within 6 hours")
            time.sleep(JOB_POLL_SECONDS)
            outcome = job_outcome(json.loads(kubectl("get", "job", "-n", NAMESPACE, name, "-o", "json"))["status"])
        if outcome != "Complete":
            raise RuntimeError(f"job {name} failed: {outcome}")
        pods = json.loads(kubectl("get", "pods", "-n", NAMESPACE, "-l", f"job-name={name}", "-o", "json"))["items"]
        chosen = succeeded_pods(pods)
        missing = sorted(set(range(shards)) - set(chosen))
        if missing:
            # an evicted pod whose shard exits 0 inside its grace period counts as succeeded and is then deleted with its log
            raise RuntimeError(f"job {name} has no succeeded pod for indexes {missing}, so their logs are gone")
        seconds = [0.0] * shards
        for index, pod in chosen.items():
            logs[index].write_text(kubectl("logs", "-n", NAMESPACE, pod["metadata"]["name"]))
            state = pod["status"]["containerStatuses"][0]["state"]["terminated"]
            started = time.mktime(time.strptime(state["startedAt"], "%Y-%m-%dT%H:%M:%SZ"))
            finished = time.mktime(time.strptime(state["finishedAt"], "%Y-%m-%dT%H:%M:%SZ"))
            seconds[index] = finished - started
        return seconds
    finally:
        kubectl("delete", "-n", NAMESPACE, f"job/{name}", f"configmap/{name}", "--wait=false")


def run_side(row: dict, image: str, side: str, patch: str, out: Path, shards: int, parallel: int, repeats: int,
             files: list[str] | None, executor: str = "docker", exclude: list[str] | None = None) -> list[dict]:  # fmt: skip
    """Runs one patch over the test files in `shards` containers, `parallel` at a time, on local Docker or as a
    Kubernetes Indexed Job, and writes the records.

    A side whose records exist and whose work files are byte for byte the ones this call would write is not run
    again, so a stopped replication resumes at the side it stopped in. The records are written last, so a side that
    did not finish has none. Within an unfinished side on local Docker, a shard whose log reached SHARD DONE under the
    same work files and shard count is kept, and only the rest run, so a stop costs the shards in flight. An Indexed
    Job runs every index, so on Kubernetes the side starts over. A kept shard's wall seconds are null in walls.json.
    """
    work = out / "work"
    inputs = {
        "patch.diff": patch,
        "run.sh": build_script(row["repo"], row["eval_script"], row["test_patch"], repeats),
    }
    if files is not None:
        inputs["files.txt"] = "".join(f"{file}\t{directive(row['repo'], file)}\n" for file in files)
    if exclude:
        inputs["exclude.txt"] = "".join(f"{file}\n" for file in exclude)
    # the shard count and the executor are left out, since they change where a run happens and not its record, and
    # the shard count is kept in shards.json, since it decides which files a finished shard's log covers
    records_path = out / "records.json"
    shards_path = out / "shards.json"
    unchanged = work.is_dir() and {path.name: path.read_text() for path in work.iterdir()} == inputs
    if records_path.exists() and unchanged:
        return json.loads(records_path.read_text())
    records_path.unlink(missing_ok=True)
    resumable = (
        unchanged and executor == "docker" and shards_path.exists() and json.loads(shards_path.read_text()) == shards
    )
    if not resumable:
        work.mkdir(parents=True, exist_ok=True)
        for path in work.iterdir():
            path.unlink()
        for name, text in inputs.items():
            (work / name).write_text(text)
        for log in out.glob("shard-*.log"):
            log.unlink()
        shards_path.write_text(json.dumps(shards) + "\n")
    logs = [out / f"shard-{shard}.log" for shard in range(shards)]
    walls: list[float | None]
    if executor == "kubernetes":
        walls = list(run_job(image, work, shards, parallel, logs, out))
    else:
        pending = []
        for shard in range(shards):
            if not logs[shard].exists() or ">>>>> SHARD DONE" not in logs[shard].read_text(errors="replace"):
                pending.append(shard)
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            walled = pool.map(lambda shard: run_shard(image, work, shard, shards, logs[shard]), pending)
            ran = dict(zip(pending, walled, strict=True))
        walls = [ran.get(shard) for shard in range(shards)]
    records = []
    for log in logs:
        text = log.read_text(errors="replace")
        if ">>>>> PATCH FAILED" in text:
            raise RuntimeError(f"{side} patch did not apply, see {log}")
        if ">>>>> DISCOVERY FAILED" in text or ">>>>> SHARD DONE" not in text:
            raise RuntimeError(f"{side} shard did not run its files, see {log}")
        records += parse_output(row["repo"], text)
    (out / "walls.json").write_text(
        json.dumps({"executor": executor, "shards": shards, "parallel": parallel, "seconds": walls}) + "\n"
    )
    records_path.write_text(json.dumps(records) + "\n")
    return records


def label_instance(instance_id: str, submissions: list[str], shards: int, parallel: int, executor: str) -> list[dict]:
    """Labels each submission's patch on one instance against one gold run, and writes each label beside the runs."""
    row = load_row(instance_id)
    image = f"sweb-eval/{instance_id}:pilot"
    base = RUNS / instance_id
    gold = run_side(row, image, "gold", row["patch"], base / "gold", shards, parallel, 1, None, executor)
    skipped = gold_timeouts(gold)
    candidates = {}
    differing = {}
    for submission in submissions:
        patch = load_candidate(instance_id, submission)
        records = run_side(
            row, image, submission, patch, base / submission, shards, parallel, 1, None, executor, exclude=skipped
        )
        candidates[submission] = (patch, records)
        differing[submission] = differing_tests(statuses(gold), statuses(records))
    rerun_files = sorted({test.split("::")[0] for tests in differing.values() for test in tests})
    gold_reruns: list[dict] = []
    if rerun_files:
        gold_reruns = run_side(row, image, "gold", row["patch"], base / "gold-reruns",
                               min(len(rerun_files) * FLAKY_REPEATS, shards), parallel, FLAKY_REPEATS, rerun_files,
                               executor)  # fmt: skip
    # a test is kept only when it passes in every gold rerun, so no candidate rerun of these files can keep one
    rerun_skipped = gold_timeouts(gold_reruns)
    labels = []
    for submission, (patch, records) in candidates.items():
        confirmed: set[str] = set()
        files = sorted({test.split("::")[0] for test in differing[submission]} - set(rerun_skipped))
        if files:
            candidate_reruns = run_side(row, image, submission, patch, base / f"{submission}-reruns",
                                        min(len(files) * FLAKY_REPEATS, shards), parallel, FLAKY_REPEATS, files,
                                        executor)  # fmt: skip
            confirmed = confirmed_tests(differing[submission], gold_reruns, candidate_reruns)
        label = {
            "instance_id": instance_id,
            "submission": submission,
            "wrong": bool(confirmed),
            "confirmed": sorted(confirmed),
            "differing": sorted(differing[submission]),
            "timeouts": sorted({r["file"] for r in gold + records if r["exit"] == 124}),
            "skipped_after_gold_timeout": skipped,
            "reruns_skipped_after_gold_timeout": rerun_skipped,
        }
        (base / f"label-{submission}.json").write_text(json.dumps(label, indent=2) + "\n")
        labels.append(label)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
