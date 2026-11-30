from contract import asset_prefix, check_row, trajectory_key
from test_graded import BASE, DOCS, SHIFTED, SIGNING, log

INSTANCE = "astropy__astropy-12907"


def test_asset_prefix_keeps_the_bash_only_root():
    assert asset_prefix("s3://swe-bench-submissions/bash-only/x/trajs") == "bash-only/x/trajs/"
    assert asset_prefix("s3://swe-bench-submissions/verified/x/logs/") == "verified/x/logs/"


def test_trajectory_key_prefers_the_traj_file_over_side_files_and_alternates():
    folder = f"bash-only/x/trajs/{INSTANCE}/{INSTANCE}"
    keys = [f"{folder}.config.yaml", f"{folder}.debug.log", f"{folder}.info.log", f"{folder}.traj.json"]
    assert trajectory_key(INSTANCE, keys) == f"{folder}.traj.json"
    flat = [f"v/x/trajs/{INSTANCE}_alternate.txt", f"v/x/trajs/{INSTANCE}.txt", "v/x/trajs/README.md"]
    assert trajectory_key(INSTANCE, flat) == f"v/x/trajs/{INSTANCE}.txt"
    assert trajectory_key(INSTANCE, ["v/x/trajs/README.md"]) is None


def test_check_row_passes_a_graded_match_and_quarantines_each_failure():
    assert check_row(SIGNING, log(SIGNING), BASE, DOCS) == ("pass", "")
    assert check_row(SHIFTED, log(SIGNING), BASE, DOCS) == ("pass", "")
    assert check_row(None, log(SIGNING), BASE, DOCS) == ("quarantine", "no patch.diff")
    assert check_row("\n", log(SIGNING), BASE, DOCS) == ("quarantine", "empty patch")
    assert check_row(SIGNING, None, BASE, DOCS) == ("quarantine", "no test_output.txt")
    other = SIGNING.replace("decode('ascii')", "decode('utf-8')")
    assert check_row(other, log(SIGNING), BASE, DOCS) == ("quarantine", "graded mismatch")
