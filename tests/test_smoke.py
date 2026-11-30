import json

from smoke import (
    BUDGET_USD,
    LIFETIME_MINUTES,
    SMOKE,
    budget_commands,
    compare,
    launch_command,
    teardown_commands,
    user_data,
)


def option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_the_machine_schedules_its_own_shutdown_before_anything_else_runs():
    lines = user_data().splitlines()
    assert lines[2] == f"shutdown -h +{LIFETIME_MINUTES}"
    assert any("get.k3s.io" in line and "--docker" in line for line in lines)


def test_the_launch_terminates_on_shutdown_runs_one_time_spot_and_deletes_its_disk():
    command = launch_command("ami-1", "key", "sg-1")
    assert option(command, "--instance-initiated-shutdown-behavior") == "terminate"
    assert json.loads(option(command, "--instance-market-options")) == {
        "MarketType": "spot",
        "SpotOptions": {"SpotInstanceType": "one-time"},
    }
    disk = json.loads(option(command, "--block-device-mappings"))[0]["Ebs"]
    assert disk["DeleteOnTermination"] is True
    tags = json.loads(option(command, "--tag-specifications"))
    assert {tag["ResourceType"] for tag in tags} == {"instance", "volume"}


def test_the_budget_alerts_at_half_and_at_the_limit():
    command = budget_commands("123", "me@example.com")[0]
    assert json.loads(option(command, "--budget"))["BudgetLimit"] == {"Amount": str(BUDGET_USD), "Unit": "USD"}
    thresholds = [
        entry["Notification"]["Threshold"] for entry in json.loads(option(command, "--notifications-with-subscribers"))
    ]
    assert thresholds == [50, 100]


def test_teardown_terminates_waits_and_then_lists_what_is_left():
    commands = teardown_commands(["i-1"])
    assert commands[0][3:5] == ["ec2", "terminate-instances"] and commands[1][3:6] == [
        "ec2",
        "wait",
        "instance-terminated",
    ]
    assert commands[-2][4] == "describe-instances" and commands[-1][4] == "describe-volumes"
    assert [command[4] for command in teardown_commands([])] == [
        "delete-security-group",
        "delete-key-pair",
        "describe-instances",
        "describe-volumes",
    ]


def test_the_smoke_set_has_ten_instances_three_of_them_wrong_in_the_pilot():
    assert len(SMOKE) == 10
    assert {"django__django-11149", "django__django-7530", "sympy__sympy-13551"} <= set(SMOKE)


def test_compare_reports_agreement_disagreement_missing_and_the_speed_ratio():
    pilot = {"a/x": {"wrong": True}, "b/x": {"wrong": False}, "c/x": {"wrong": False}}
    smoke = {"a/x": {"wrong": True}, "b/x": {"wrong": True}}
    result = compare(pilot, smoke, pilot_seconds=100.0, smoke_seconds=60.0)
    assert result["agree"] == 1 and result["disagree"] == ["b/x"] and result["missing"] == ["c/x"]
    assert result["native_over_rosetta"] == 0.6
