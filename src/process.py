"""Compute process features from stored agent trajectories over a shared action stream.

Shell tokenization lives in ``process_bash.py`` and harness log parsers live in
``process_parsers.py``; this module dispatches by submission format, verifies
patch coverage, aggregates trajectory features, and writes the Parquet table.
"""

from __future__ import annotations

import json
from itertools import pairwise

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from features import sections
from graded import ENVIRONMENT_FILES
from patches import DERIVED, S3_DIR, WANG_SUBMISSIONS
from process_bash import RUN_KINDS, Action, bash_actions, classify_command
from process_parsers import (
    TOOL_CALL_FORMATS,
    map_call,
    parse_codestory,
    parse_lbi,
    parse_mini,
    parse_moatless,
    parse_openhands,
    parse_refact,
    parse_sweagent,
    parse_tool_calls,
    text_calls,
)

__all__ = [
    "Action",
    "bash_actions",
    "classify_command",
    "covers_patch",
    "main",
    "parse",
    "parse_codestory",
    "parse_lbi",
    "parse_mini",
    "parse_moatless",
    "parse_openhands",
    "parse_refact",
    "parse_sweagent",
    "parse_tool_calls",
    "process_features",
]

OUT = DERIVED / "features_process.parquet"
UNPARSED = DERIVED / "process_unparsed.json"
MAX_ERROR_CHARS = 200


def process_features(actions: list[Action]) -> dict[str, int | float]:
    """Aggregate step counts, edit-run cycles, rewrites, and timing features from ``actions``."""
    steps = [action for action in actions if action.kind != "finish"]
    writes = [action for action in steps if action.kind == "write"]

    writes_per_file: dict[str | None, int] = {}
    for action in writes:
        writes_per_file[action.path] = writes_per_file.get(action.path, 0) + 1

    edit_run_cycles = 0
    rewrites_after_run = 0
    written_since_run = False
    run_since_write: dict[str | None, bool] = {}

    for action in steps:
        if action.kind == "write":
            if run_since_write.get(action.path):
                rewrites_after_run += 1
            run_since_write[action.path] = False
            written_since_run = True
        elif action.kind in RUN_KINDS:
            if written_since_run:
                edit_run_cycles += 1
            written_since_run = False
            for path in run_since_write:
                run_since_write[path] = True

    repeated_actions = sum(1 for previous, current in pairwise(steps) if previous == current)
    first_write_index = next((index for index, action in enumerate(steps) if action.kind == "write"), len(steps))
    first_write_fraction = first_write_index / len(steps) if steps else 1.0

    return {
        "steps": len(steps),
        "explore_steps": sum(1 for action in steps if action.kind == "explore"),
        "writes": len(writes),
        "files_written": len(writes_per_file),
        "max_writes_per_file": max(writes_per_file.values(), default=0),
        "runs": sum(1 for action in steps if action.kind in RUN_KINDS),
        "test_runs": sum(1 for action in steps if action.kind == "test"),
        "script_runs": sum(1 for action in steps if action.kind == "script"),
        "env_runs": sum(1 for action in steps if action.kind == "env"),
        "edit_run_cycles": edit_run_cycles,
        "rewrites_after_run": rewrites_after_run,
        "repeated_actions": repeated_actions,
        "first_write_fraction": first_write_fraction,
    }


def covers_patch(patch: str, actions: list[Action]) -> bool:
    """Return whether ``actions`` wrote every tracked non-environment file modified by ``patch``."""
    written_paths = {action.path for action in actions if action.kind == "write"}
    # Environment pins (setup.py, tox.ini, pyproject.toml) come from the image, not agent edits.
    return all(
        section.path in written_paths
        for section in sections(patch)
        if not section.created and section.path not in ENVIRONMENT_FILES
    )


def parse(submission: str, trajectory: str) -> list[Action]:
    """Dispatch ``trajectory`` to its submission's parser and raise if no actions are recovered."""
    if submission == WANG_SUBMISSIONS[0]:
        return parse_codestory(trajectory)
    if submission == WANG_SUBMISSIONS[1]:
        return parse_lbi(json.loads(trajectory))
    if submission == WANG_SUBMISSIONS[2]:
        return parse_openhands(json.loads(trajectory))

    lowered = submission.lower()
    if "mini-v" in lowered or "sweagent" in lowered:
        # Early mini-SWE-agent releases wrote SWE-agent's trajectory key; live-SWE-agent uses messages.
        data = json.loads(trajectory)
        actions = parse_sweagent(data) if isinstance(data.get("trajectory"), list) else parse_mini(data["messages"])
    elif "refact" in lowered:
        actions = parse_refact(json.loads(trajectory))
    elif any(format_name in lowered for format_name in TOOL_CALL_FORMATS):
        data = json.loads(trajectory)
        actions = parse_tool_calls(data["messages"] if isinstance(data, dict) else data)
    elif "moatless" in lowered:
        actions = parse_moatless(json.loads(trajectory))
    elif "agentless" in lowered:
        # Agentless is a fixed localize-then-repair pipeline rather than an interactive action trajectory.
        raise ValueError(f"agentless has no agent steps: {submission}")
    else:
        actions = [
            action
            for call_name, arguments in text_calls(submission, trajectory)
            for action in map_call(call_name, arguments, strict=False)
        ]

    if not actions:
        raise ValueError(f"no action parsed from {submission}")
    return actions


def main() -> None:
    patch_glob = f"{DERIVED}/patches/**/*.parquet"
    rows = duckdb.execute(
        f"""
        select submission, instance_id, patch_sha, patch, trajectory, trajectory_key
        from read_parquet('{patch_glob}', hive_partitioning=true, union_by_name=true)
        order by submission, instance_id
        """
    ).fetchall()

    records: list[dict[str, object]] = []
    unparsed: list[dict[str, str]] = []

    for submission, instance_id, patch_sha, patch, trajectory, trajectory_key in rows:
        if trajectory is None and trajectory_key:
            trajectory = (S3_DIR / trajectory_key).read_bytes().decode(errors="replace")
        if trajectory is None:
            unparsed.append({"submission": submission, "instance_id": instance_id, "reason": "no trajectory"})
            continue

        try:
            actions = parse(submission, trajectory)
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            unparsed.append(
                {"submission": submission, "instance_id": instance_id, "reason": str(error)[:MAX_ERROR_CHARS]}
            )
            continue

        records.append(
            {
                "submission": submission,
                "instance_id": instance_id,
                "patch_sha": patch_sha,
                "covers_patch": covers_patch(patch, actions),
                **process_features(actions),
            }
        )

    pq.write_table(pa.Table.from_pylist(records), OUT)
    # Record unparsable trajectories separately so downstream models never receive zeroed rows.
    UNPARSED.write_text(json.dumps(unparsed, indent=1) + "\n")
    uncovered = sum(1 for row in records if not row["covers_patch"])
    print(
        f"{len(records)} patches to {OUT}, {len(unparsed)} unparsed, {uncovered} whose trajectory does not write the patch"
    )


if __name__ == "__main__":
    main()
