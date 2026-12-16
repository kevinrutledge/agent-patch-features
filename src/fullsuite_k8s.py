"""Build and execute Kubernetes Indexed Jobs for sharded SWE-bench test runs.

Container script generation and log parsing live in ``fullsuite.py``; this module
builds ConfigMap/Job manifests, polls completion status, retrieves pod logs, and
cleans up cluster resources.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "DEFAULT_POD_CPU",
    "DEFAULT_POD_MEMORY",
    "JOB_DEADLINE_SECONDS",
    "JOB_POLL_SECONDS",
    "NAMESPACE",
    "job_manifests",
    "job_name",
    "job_outcome",
    "kubectl",
    "run_job",
    "succeeded_pods",
]

NAMESPACE = "agent-patch-features"
JOB_POLL_SECONDS = 10
JOB_DEADLINE_SECONDS = 6 * 3600
DEFAULT_POD_CPU = "1"
DEFAULT_POD_MEMORY = "2Gi"

# DNS-1123 labels are capped at 63 chars; prefix (3) + stem (40) + dash (1) + hash (10) stays safely under.
JOB_STEM_MAX_CHARS = 40
JOB_HASH_CHARS = 10


def job_manifests(
    name: str,
    image: str,
    work: dict[str, str],
    shards: int,
    parallel: int,
    cpu: str,
    memory: str,
    deadline: int,
) -> list[dict[str, Any]]:
    """Return ConfigMap and Indexed Job manifests mounting ``work`` read-only at ``/work``.

    Uses ``imagePullPolicy: IfNotPresent`` with a non-latest tag so the kubelet
    uses the preloaded ``amd64`` image rather than pulling for an ``arm64`` node.
    """
    config_map: dict[str, Any] = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": name, "namespace": NAMESPACE},
        "data": work,
    }
    job: dict[str, Any] = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": NAMESPACE},
        "spec": {
            "completionMode": "Indexed",
            "completions": shards,
            "parallelism": parallel,
            "backoffLimitPerIndex": 0,
            # Ignore spot-reclaim or drain evictions so Kubernetes reschedules the index without failing the job.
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
                            "resources": {
                                "requests": {"cpu": cpu, "memory": memory},
                                "limits": {"memory": memory},
                            },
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
    """Derive a DNS-safe Kubernetes Job name from ``out`` with a deterministic hash suffix."""
    digest = hashlib.sha256(str(out).encode()).hexdigest()[:JOB_HASH_CHARS]
    raw_stem = f"{out.parent.name.lower()}-{out.name.lower()}"
    stem = re.sub(r"[^a-z0-9]+", "-", raw_stem)[:JOB_STEM_MAX_CHARS].strip("-")
    return f"fs-{stem}-{digest}"


def kubectl(*args: str, stdin: str | None = None) -> str:
    result = subprocess.run(["kubectl", *args], input=stdin, capture_output=True, text=True, check=True)
    return result.stdout


def job_outcome(status: dict[str, Any]) -> str | None:
    """Return ``"Complete"``, a failure message with failed indexes, or ``None`` while still running."""
    conditions = {condition["type"]: condition["status"] for condition in status.get("conditions", [])}
    if conditions.get("Complete") == "True":
        return "Complete"
    if conditions.get("Failed") == "True":
        return f"failed indexes {status.get('failedIndexes', 'unknown')}"
    return None


def succeeded_pods(pods: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Map each completion index to its succeeded pod, ignoring evicted or failed attempts."""
    chosen: dict[int, dict[str, Any]] = {}
    for pod in pods:
        if pod["status"].get("phase") == "Succeeded":
            index = int(pod["metadata"]["annotations"]["batch.kubernetes.io/job-completion-index"])
            chosen[index] = pod
    return chosen


def parse_pod_duration(pod: dict[str, Any]) -> float:
    terminated = pod["status"]["containerStatuses"][0]["state"]["terminated"]
    started = time.mktime(time.strptime(terminated["startedAt"], "%Y-%m-%dT%H:%M:%SZ"))
    finished = time.mktime(time.strptime(terminated["finishedAt"], "%Y-%m-%dT%H:%M:%SZ"))
    return finished - started


def run_job(image: str, work: Path, shards: int, parallel: int, logs: list[Path], out: Path) -> list[float]:
    """Run all shards as one Indexed Job, save each shard's log, and return pod durations in seconds."""
    name = job_name(out)
    files = {path.name: path.read_text() for path in work.iterdir()}
    manifests = job_manifests(
        name=name,
        image=image,
        work=files,
        shards=shards,
        parallel=parallel,
        cpu=DEFAULT_POD_CPU,
        memory=DEFAULT_POD_MEMORY,
        deadline=JOB_DEADLINE_SECONDS,
    )
    namespace_manifest = {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": NAMESPACE}}
    kubectl("apply", "-f", "-", stdin=yaml.safe_dump(namespace_manifest))
    kubectl("apply", "-f", "-", stdin=yaml.safe_dump_all(manifests))

    try:
        deadline = time.monotonic() + JOB_DEADLINE_SECONDS
        outcome: str | None = None
        while outcome is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"job {name} did not finish within 6 hours")
            time.sleep(JOB_POLL_SECONDS)
            job_json = json.loads(kubectl("get", "job", "-n", NAMESPACE, name, "-o", "json"))
            outcome = job_outcome(job_json["status"])

        if outcome != "Complete":
            raise RuntimeError(f"job {name} failed: {outcome}")

        pods_json = json.loads(kubectl("get", "pods", "-n", NAMESPACE, "-l", f"job-name={name}", "-o", "json"))
        chosen = succeeded_pods(pods_json["items"])
        missing = sorted(set(range(shards)) - set(chosen))
        if missing:
            # A pod evicted right as it exits 0 can be deleted before log collection finishes.
            raise RuntimeError(f"job {name} has no succeeded pod for indexes {missing}, so their logs are gone")

        seconds = [0.0] * shards
        for index, pod in chosen.items():
            logs[index].write_text(kubectl("logs", "-n", NAMESPACE, pod["metadata"]["name"]))
            seconds[index] = parse_pod_duration(pod)
        return seconds
    finally:
        kubectl("delete", "-n", NAMESPACE, f"job/{name}", f"configmap/{name}", "--wait=false")
