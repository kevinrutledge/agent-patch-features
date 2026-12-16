"""Orchestrate the AWS k3s smoke test lifecycle before launching the full label farm.

Generates AWS CLI commands (dry run unless ``--execute`` is passed) to create a cost budget,
launch a self-terminating spot ``c7a.4xlarge`` node running k3s on Docker, relabel 10 pilot
instances, compare native x86 timings and labels against the pilot, and tear down every
tagged resource; Kubernetes job execution itself lives in ``fullsuite.py`` and ``fullsuite_k8s.py``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

__all__ = [
    "BUDGET_USD",
    "LIFETIME_MINUTES",
    "SMOKE",
    "budget_commands",
    "compare",
    "launch_command",
    "main",
    "teardown_commands",
    "user_data",
]

REGION = "us-west-2"
INSTANCE_TYPE = "c7a.4xlarge"
TAG = "agent-patch-features-smoke"

# Hard 3-hour self-shutdown cap so a runaway or forgotten smoke node terminates itself automatically.
LIFETIME_MINUTES = 180

# 200 GB root volume leaves headroom for pulled SWE-bench images and container layers during the run.
DISK_GB = 200
BUDGET_USD = 20
ALERT_THRESHOLDS = (50, 100)

# Reserve two vCPUs on the 16-vCPU node for k3s and Docker overhead, leaving 14 parallel worker slots.
DEFAULT_PARALLEL = 14
MIN_SHARDS = 8

# Print only the leading tokens of each AWS CLI command in dry-run logs to keep long JSON payloads readable.
COMMAND_PREVIEW_TOKENS = 6
SSH_PORT = "22"

AMI_PARAMETER = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
KEY = Path.home() / ".ssh" / "id_ed25519.pub"

# Seven cheapest pilot-correct instances (one per repo) plus three pilot-wrong patches
# (django 11149, 7530, sympy 13551) so mislabeling fails the check; stale django 13012
# and slow sympy 12096 are omitted to stay inside the 3-hour lifetime.
SMOKE = {
    "psf__requests-1724": ["20241221_codestory_midwit_claude-3-5-sonnet_swe-search"],
    "pytest-dev__pytest-7571": ["20241029_OpenHands-CodeAct-2.1-sonnet-20241022"],
    "sphinx-doc__sphinx-7440": ["20241221_codestory_midwit_claude-3-5-sonnet_swe-search"],
    "astropy__astropy-7671": ["20241029_OpenHands-CodeAct-2.1-sonnet-20241022"],
    "pydata__xarray-6721": ["20241029_OpenHands-CodeAct-2.1-sonnet-20241022"],
    "scikit-learn__scikit-learn-12585": ["20241029_OpenHands-CodeAct-2.1-sonnet-20241022"],
    "matplotlib__matplotlib-22719": ["20241221_codestory_midwit_claude-3-5-sonnet_swe-search"],
    "django__django-11149": ["20241221_codestory_midwit_claude-3-5-sonnet_swe-search"],
    "django__django-7530": ["20241029_OpenHands-CodeAct-2.1-sonnet-20241022"],
    "sympy__sympy-13551": ["20241221_codestory_midwit_claude-3-5-sonnet_swe-search"],
}


def user_data(lifetime_minutes: int = LIFETIME_MINUTES) -> str:
    """Build cloud-init user data that schedules shutdown first, then installs Docker, k3s, and uv.

    ``launch_command`` maps instance-initiated shutdown to termination so the VM and disk are
    destroyed even if the caller disconnects, and k3s runs with ``--docker`` so pods share
    locally pulled images.
    """
    return "\n".join(
        [
            "#!/bin/bash",
            "set -euxo pipefail",
            f"shutdown -h +{lifetime_minutes}",
            "apt-get update",
            "apt-get install -y docker.io git rsync python3",
            "curl -sfL https://get.k3s.io | INSTALL_K3S_EXEC='--docker --write-kubeconfig-mode 644' sh -",
            "sudo -u ubuntu bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'",
            "usermod -aG docker ubuntu",
            "",
        ]
    )


def aws(*arguments: str) -> list[str]:
    """Prefix ``arguments`` with the pinned region AWS CLI invocation."""
    return ["aws", "--region", REGION, *arguments]


def launch_command(
    ami: str,
    key_name: str,
    security_group: str,
    lifetime_minutes: int = LIFETIME_MINUTES,
) -> list[str]:
    """Build the ``ec2 run-instances`` command for one one-time spot node with tagged EBS storage."""
    disk = [
        {
            "DeviceName": "/dev/sda1",
            "Ebs": {"VolumeSize": DISK_GB, "VolumeType": "gp3", "DeleteOnTermination": True},
        }
    ]
    tags = [
        {"ResourceType": resource_type, "Tags": [{"Key": "project", "Value": TAG}]}
        for resource_type in ("instance", "volume")
    ]
    market_options = {"MarketType": "spot", "SpotOptions": {"SpotInstanceType": "one-time"}}

    return aws(
        "ec2",
        "run-instances",
        "--image-id",
        ami,
        "--instance-type",
        INSTANCE_TYPE,
        "--count",
        "1",
        "--key-name",
        key_name,
        "--security-group-ids",
        security_group,
        "--instance-initiated-shutdown-behavior",
        "terminate",
        "--instance-market-options",
        json.dumps(market_options),
        "--block-device-mappings",
        json.dumps(disk),
        "--tag-specifications",
        json.dumps(tags),
        "--user-data",
        user_data(lifetime_minutes),
    )


def budget_commands(account: str, email: str, limit: int = BUDGET_USD) -> list[list[str]]:
    """Build the AWS Budgets command for 50% and 100% monthly spend email alerts."""
    budget = {
        "BudgetName": TAG,
        "BudgetLimit": {"Amount": str(limit), "Unit": "USD"},
        "TimeUnit": "MONTHLY",
        "BudgetType": "COST",
    }
    notifications = [
        {
            "Notification": {
                "NotificationType": "ACTUAL",
                "ComparisonOperator": "GREATER_THAN",
                "Threshold": threshold,
                "ThresholdType": "PERCENTAGE",
            },
            "Subscribers": [{"SubscriptionType": "EMAIL", "Address": email}],
        }
        for threshold in ALERT_THRESHOLDS
    ]

    return [
        aws(
            "budgets",
            "create-budget",
            "--account-id",
            account,
            "--budget",
            json.dumps(budget),
            "--notifications-with-subscribers",
            json.dumps(notifications),
        )
    ]


def tagged(resource: str) -> list[str]:
    """Build the EC2 describe command listing remaining smoke-tagged ``instances`` or ``volumes``."""
    if resource == "instances":
        command = "describe-instances"
        query = "Reservations[].Instances[].InstanceId"
        state_filters = ["Name=instance-state-name,Values=pending,running,stopping,stopped"]
    else:
        command = "describe-volumes"
        query = "Volumes[].VolumeId"
        state_filters = []

    return aws(
        "ec2",
        command,
        "--filters",
        f"Name=tag:project,Values={TAG}",
        *state_filters,
        "--query",
        query,
        "--output",
        "text",
    )


def teardown_commands(instance_ids: list[str]) -> list[list[str]]:
    """Build commands to terminate instances, wait for termination, remove SSH assets, and verify cleanup."""
    commands: list[list[str]] = []
    if instance_ids:
        commands.append(aws("ec2", "terminate-instances", "--instance-ids", *instance_ids))
        commands.append(aws("ec2", "wait", "instance-terminated", "--instance-ids", *instance_ids))

    commands.extend(
        [
            aws("ec2", "delete-security-group", "--group-name", TAG),
            aws("ec2", "delete-key-pair", "--key-name", TAG),
            tagged("instances"),
            tagged("volumes"),
        ]
    )
    return commands


def compare(
    pilot: dict[str, dict[str, Any]],
    smoke: dict[str, dict[str, Any]],
    pilot_seconds: float,
    smoke_seconds: float,
) -> dict[str, Any]:
    """Compare smoke labels and total test seconds against the pilot runs on the same patches."""
    disagree = sorted(key for key in pilot if key in smoke and pilot[key]["wrong"] != smoke[key]["wrong"])
    overlap = sum(1 for key in pilot if key in smoke)
    missing = sorted(set(pilot) - set(smoke))
    ratio = smoke_seconds / pilot_seconds if pilot_seconds else None

    return {
        "labels": len(smoke),
        "agree": overlap - len(disagree),
        "disagree": disagree,
        "missing": missing,
        "native_over_rosetta": ratio,
    }


def label_smoke(parallel: int) -> None:
    """Pull and tag each smoke image locally, then label its patches through the Kubernetes executor."""
    from fullsuite import label_instance, load_row

    shards = max(parallel, MIN_SHARDS)
    for instance_id, submissions in SMOKE.items():
        image = load_row(instance_id)["image"]
        tag = f"sweb-eval/{instance_id}:pilot"
        subprocess.run(["docker", "pull", "--quiet", image], check=True)
        subprocess.run(["docker", "tag", image, tag], check=True)
        label_instance(instance_id, submissions, shards, parallel, "kubernetes")
        print(f"{instance_id}: labeled", flush=True)


def read_labels(runs: Path) -> tuple[dict[str, dict[str, Any]], float]:
    """Read label files and sum measured test seconds across all smoke instances under ``runs``."""
    from cost import side_seconds

    labels: dict[str, dict[str, Any]] = {}
    seconds = 0.0

    for instance_id, submissions in SMOKE.items():
        for submission in submissions:
            label_path = runs / instance_id / f"label-{submission}.json"
            if label_path.exists():
                labels[f"{instance_id}/{submission}"] = json.loads(label_path.read_text())

        for records_path in (runs / instance_id).glob("*/records.json"):
            seconds += side_seconds(json.loads(records_path.read_text()))

    return labels, seconds


def run_command(command: list[str], execute: bool) -> str:
    """Print a preview of ``command`` and execute it only when ``execute`` is true."""
    preview = " ".join(command[:COMMAND_PREVIEW_TOKENS])
    if len(command) > COMMAND_PREVIEW_TOKENS:
        preview += " ..."
    print(preview, flush=True)

    if not execute:
        return ""

    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def setup(execute: bool) -> tuple[str, str, str]:
    """Resolve the Ubuntu 24.04 AMI, import the SSH key, and open port 22 only to the caller's IP."""
    ami_command = aws(
        "ssm",
        "get-parameters",
        "--names",
        AMI_PARAMETER,
        "--query",
        "Parameters[0].Value",
        "--output",
        "text",
    )
    ami = run_command(ami_command, execute) or "<ami>"

    run_command(
        aws("ec2", "import-key-pair", "--key-name", TAG, "--public-key-material", f"fileb://{KEY}"),
        execute,
    )

    group_command = aws(
        "ec2",
        "create-security-group",
        "--group-name",
        TAG,
        "--description",
        TAG,
        "--query",
        "GroupId",
        "--output",
        "text",
    )
    security_group = run_command(group_command, execute) or "<group>"

    address = "<your ip>"
    if execute:
        address = subprocess.run(
            ["curl", "-s", "https://checkip.amazonaws.com"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    ingress_command = aws(
        "ec2",
        "authorize-security-group-ingress",
        "--group-id",
        security_group,
        "--protocol",
        "tcp",
        "--port",
        SSH_PORT,
        "--cidr",
        f"{address}/32",
    )
    run_command(ingress_command, execute)

    return ami, TAG, security_group


def main() -> None:
    parser = argparse.ArgumentParser(description="the AWS smoke test's lifecycle, a dry run unless --execute")
    parser.add_argument("step", choices=["budget", "launch", "label", "compare", "teardown"])
    parser.add_argument("--parallel", type=int, default=DEFAULT_PARALLEL)
    parser.add_argument("--fetched", type=Path, default=Path("data/smoke/runs"), help="the runs copied back")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--email", help="where the budget alerts go")
    args = parser.parse_args()

    if args.step == "budget":
        if not args.email:
            parser.error("budget needs --email")
        identity_cmd = aws("sts", "get-caller-identity", "--query", "Account", "--output", "text")
        account = run_command(identity_cmd, args.execute)
        for command in budget_commands(account or "<account>", args.email):
            run_command(command, args.execute)
        return

    if args.step == "label":
        label_smoke(args.parallel)
        return

    if args.step == "compare":
        pilot, pilot_seconds = read_labels(Path("data/runs"))
        smoke, smoke_seconds = read_labels(args.fetched)
        print(json.dumps(compare(pilot, smoke, pilot_seconds, smoke_seconds), indent=2))
        return

    if args.step == "launch":
        ami, key_name, security_group = setup(args.execute)
        print(run_command(launch_command(ami, key_name, security_group), args.execute))
        return

    found = run_command(tagged("instances"), args.execute)
    for command in teardown_commands(found.split()):
        try:
            print(run_command(command, args.execute) or "(none)")
        except subprocess.CalledProcessError as error:
            # An already-removed security group or key pair is not a teardown failure.
            print(error.stderr.strip())


if __name__ == "__main__":
    main()
