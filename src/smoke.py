"""Run the AWS smoke test lifecycle before the label farm spends its budget.

One spot c7a.4xlarge running k3s relabels 10 pilot instances with known labels, so a run checks whether the farm setup
matches the pilot and measures native x86 speed against the pilot's Rosetta timings. Every AWS step defaults to a dry
run that prints its commands unless ``--execute`` is passed.
"""

import argparse
import json
import subprocess
from pathlib import Path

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
LIFETIME_MINUTES = 180
DISK_GB = 200
BUDGET_USD = 20
AMI_PARAMETER = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
KEY = Path.home() / ".ssh" / "id_ed25519.pub"
# Seven cheapest pilot-correct instances (one per repo) and three pilot-wrong patches (django 11149, 7530, sympy 13551)
# let mislabeling fail the run; stale django 13012 and costly sympy 12096 are omitted to fit the 3-hour lifetime.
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
    """Build the instance startup script, starting with a scheduled shutdown after the lifetime; launch maps shutdown to
    termination so the instance and disk are destroyed however the run ends, since a budget only alerts. The script runs
    k3s on Docker so pods see the images the label step pulls.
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
    return ["aws", "--region", REGION, *arguments]


def launch_command(ami: str, key_name: str, security_group: str, lifetime_minutes: int = LIFETIME_MINUTES) -> list[str]:
    """Build the ``run-instances`` call for one one-time spot instance (not relaunched on interruption), deleting its disk on
    termination and tagging both instance and disk so teardown finds them.
    """
    disk = [
        {"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": DISK_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}
    ]
    tags = [{"ResourceType": kind, "Tags": [{"Key": "project", "Value": TAG}]} for kind in ("instance", "volume")]
    return aws(
        "ec2", "run-instances",
        "--image-id", ami,
        "--instance-type", INSTANCE_TYPE,
        "--count", "1",
        "--key-name", key_name,
        "--security-group-ids", security_group,
        "--instance-initiated-shutdown-behavior", "terminate",
        "--instance-market-options", json.dumps({"MarketType": "spot", "SpotOptions": {"SpotInstanceType": "one-time"}}),
        "--block-device-mappings", json.dumps(disk),
        "--tag-specifications", json.dumps(tags),
        "--user-data", user_data(lifetime_minutes),
    )  # fmt: skip


def budget_commands(account: str, email: str, limit: int = BUDGET_USD) -> list[list[str]]:
    """Build commands for a monthly cost budget with email alerts at half and at the full limit, without stopping spending."""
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
        for threshold in (50, 100)
    ]
    return [
        aws("budgets", "create-budget", "--account-id", account, "--budget", json.dumps(budget),
            "--notifications-with-subscribers", json.dumps(notifications)),
    ]  # fmt: skip


def tagged(resource: str) -> list[str]:
    query = {"instances": "Reservations[].Instances[].InstanceId", "volumes": "Volumes[].VolumeId"}[resource]
    command = "describe-instances" if resource == "instances" else "describe-volumes"
    states = ["Name=instance-state-name,Values=pending,running,stopping,stopped"] if resource == "instances" else []
    return aws(
        "ec2", command, "--filters", f"Name=tag:project,Values={TAG}", *states, "--query", query, "--output", "text"
    )


def teardown_commands(instance_ids: list[str]) -> list[list[str]]:
    """Build commands to terminate tagged instances and wait for them, remove the security group and key pair, then list any
    remaining tagged instance or disk, which must print nothing.
    """
    commands = []
    if instance_ids:
        commands.append(aws("ec2", "terminate-instances", "--instance-ids", *instance_ids))
        commands.append(aws("ec2", "wait", "instance-terminated", "--instance-ids", *instance_ids))
    commands += [
        aws("ec2", "delete-security-group", "--group-name", TAG),
        aws("ec2", "delete-key-pair", "--key-name", TAG),
        tagged("instances"),
        tagged("volumes"),
    ]
    return commands


def compare(pilot: dict[str, dict], smoke: dict[str, dict], pilot_seconds: float, smoke_seconds: float) -> dict:
    """Compare smoke-run labels against the pilot on the same patches, report disagreements or missing labels, and compute
    native test seconds over pilot Rosetta seconds to get the factor that reprices the farm.
    """
    disagree = sorted(key for key in pilot if key in smoke and pilot[key]["wrong"] != smoke[key]["wrong"])
    return {
        "labels": len(smoke),
        "agree": len([key for key in pilot if key in smoke]) - len(disagree),
        "disagree": disagree,
        "missing": sorted(set(pilot) - set(smoke)),
        "native_over_rosetta": smoke_seconds / pilot_seconds if pilot_seconds else None,
    }


def label_smoke(parallel: int) -> None:
    """Run on the machine to pull and tag each smoke instance's image as the pilot did, then label its patches with the
    Kubernetes executor.
    """
    from fullsuite import label_instance, load_row

    for instance_id, submissions in SMOKE.items():
        image = load_row(instance_id)["image"]
        tag = f"sweb-eval/{instance_id}:pilot"
        subprocess.run(["docker", "pull", "--quiet", image], check=True)
        subprocess.run(["docker", "tag", image, tag], check=True)
        label_instance(instance_id, submissions, max(parallel, 8), parallel, "kubernetes")
        print(f"{instance_id}: labeled", flush=True)


def read_labels(runs: Path) -> tuple[dict[str, dict], float]:
    from cost import side_seconds

    labels = {}
    seconds = 0.0
    for instance_id, submissions in SMOKE.items():
        for submission in submissions:
            path = runs / instance_id / f"label-{submission}.json"
            if path.exists():
                labels[f"{instance_id}/{submission}"] = json.loads(path.read_text())
        for records in (runs / instance_id).glob("*/records.json"):
            seconds += side_seconds(json.loads(records.read_text()))
    return labels, seconds


def run(command: list[str], execute: bool) -> str:
    print(" ".join(command[:6]) + (" ..." if len(command) > 6 else ""), flush=True)
    if not execute:
        return ""
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def setup(execute: bool) -> tuple[str, str, str]:
    """Look up the current Ubuntu 24.04 image, import the local SSH key, and open SSH only from this machine's public address."""
    ami = run(aws("ssm", "get-parameters", "--names", AMI_PARAMETER, "--query", "Parameters[0].Value",
                  "--output", "text"), execute) or "<ami>"  # fmt: skip
    run(aws("ec2", "import-key-pair", "--key-name", TAG, "--public-key-material", f"fileb://{KEY}"), execute)
    group = run(aws("ec2", "create-security-group", "--group-name", TAG, "--description", TAG, "--query", "GroupId",
                    "--output", "text"), execute) or "<group>"  # fmt: skip
    address = "<your ip>"
    if execute:
        address = subprocess.run(["curl", "-s", "https://checkip.amazonaws.com"], capture_output=True, text=True,
                                 check=True).stdout.strip()  # fmt: skip
    run(aws("ec2", "authorize-security-group-ingress", "--group-id", group, "--protocol", "tcp", "--port", "22",
            "--cidr", f"{address}/32"), execute)  # fmt: skip
    return ami, TAG, group


def main() -> None:
    parser = argparse.ArgumentParser(description="the AWS smoke test's lifecycle, a dry run unless --execute")
    parser.add_argument("step", choices=["budget", "launch", "label", "compare", "teardown"])
    parser.add_argument("--parallel", type=int, default=14)
    parser.add_argument("--fetched", type=Path, default=Path("data/smoke/runs"), help="the runs copied back")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--email", help="where the budget alerts go")
    args = parser.parse_args()
    if args.step == "budget":
        account = run(aws("sts", "get-caller-identity", "--query", "Account", "--output", "text"), args.execute)
        if not args.email:
            parser.error("budget needs --email")
        for command in budget_commands(account or "<account>", args.email):
            run(command, args.execute)
    elif args.step == "label":
        label_smoke(args.parallel)
    elif args.step == "compare":
        pilot, pilot_seconds = read_labels(Path("data/runs"))
        smoke, smoke_seconds = read_labels(args.fetched)
        print(json.dumps(compare(pilot, smoke, pilot_seconds, smoke_seconds), indent=2))
    elif args.step == "launch":
        ami, key_name, group = setup(args.execute)
        print(run(launch_command(ami, key_name, group), args.execute))
    else:
        found = run(tagged("instances"), args.execute)
        for command in teardown_commands(found.split()):
            try:
                print(run(command, args.execute) or "(none)")
            except subprocess.CalledProcessError as error:
                # An already-removed security group or key pair is not a teardown failure.
                print(error.stderr.strip())


if __name__ == "__main__":
    main()
