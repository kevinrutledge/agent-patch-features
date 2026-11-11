"""Process features of each stored patch's trajectory, counted over one action sequence all three agents share.

Each format is parsed to the same five action kinds, explore, write, a run (test, script, env, or other), and
finish. Learn-by-interact's trajectories record only the agent's messages, with no tool output, so no feature reads an
outcome: a feature missing for one agent would tell a model which agent wrote the patch. For the same reason a write
is any edit or creation, since Learn-by-interact's `<file_edit>` does both, and steps that call no tool, CodeStory's
search root and its failed tool calls, are skipped.

CodeStory's log has one search tree per attempt and names the attempt behind the patch in its PICKING BEST
TRAJECTORY marker. The steps of a branching attempt list the path to the picked leaf, not every node of the tree.
"""

import json
import re
from dataclasses import dataclass
from itertools import pairwise

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from features import sections
from patches import DERIVED, WANG_SUBMISSIONS

__all__ = [
    "covers_patch",
    "main",
    "Action",
    "classify_command",
    "parse_openhands",
    "parse_lbi",
    "parse_codestory",
    "process_features",
]

OUT = DERIVED / "features_process.parquet"
# the agents' checkouts sit under a per-run directory, a tmpXXXX temp directory for CodeStory, under /tmp or macOS's
# /var/folders, and /workspace/<repo>__<version> or /testbed for the other two, which also write scratch files to
# /workspace itself; a relative path can start with ./
ROOT = re.compile(
    r"^(?:\./|/(?:tmp/tmp[^/]+|(?:private/)?var/folders/[^/]+/[^/]+/T/tmp[^/]+|workspace/[^/]+__[^/]+|workspace|testbed)/)"
)
PREFIX = re.compile(r"^(?:\s*cd\s+\S+\s*(?:&&|;)\s*|[A-Z_]+=\S+\s+)+")
EXPLORE = {"ls", "find", "grep", "egrep", "rg", "cat", "head", "tail", "sed", "awk", "tree", "pwd", "wc", "less", "git"}
ENV = {"pip", "pip3", "conda", "apt", "apt-get"}
TEST = re.compile(r"\bpytest\b|-m\s+(?:pytest|unittest)\b|runtests\.py|manage\.py\s+test\b|^tox\b")
SCRIPT = re.compile(r"^python[0-9.]*\s+(?:-c\b|\S+\.py\b)")
IPYTHON_EXPLORE = re.compile(r"^\s*(?:open_file|scroll_up|scroll_down|goto_line|search_file|search_dir|find_file)\(")
RUNS = {"test", "script"}
STRENGTH = ["test", "script", "env", "explore", "other"]


@dataclass(frozen=True)
class Action:
    kind: str
    path: str | None
    command: str | None


def repo_path(path: str) -> str:
    return ROOT.sub("", path)


def classify_part(command: str) -> str:
    stripped = PREFIX.sub("", command.strip())
    if TEST.search(stripped):
        return "test"
    if SCRIPT.match(stripped):
        return "script"
    first = stripped.split()[0] if stripped.split() else ""
    if first in EXPLORE:
        return "explore"
    if first in ENV:
        return "env"
    return "other"


def classify_command(command: str) -> str:
    """The strongest kind among the command's parts, since agents write `cd` on one line and the run on the next."""
    parts = [part for part in re.split(r"\n|&&|\|\||;", command) if part.strip()]
    kinds = [classify_part(part) for part in parts] or ["other"]
    return min(kinds, key=STRENGTH.index)


def parse_openhands(messages: list[dict]) -> list[Action]:
    actions = []
    for message in messages:
        for tool_call in message.get("tool_calls") or []:
            name = tool_call["function"]["name"]
            arguments = json.loads(tool_call["function"]["arguments"])
            if name == "str_replace_editor":
                kind = "explore" if arguments["command"] == "view" else "write"
                actions.append(Action(kind, repo_path(arguments["path"]), None))
            elif name == "execute_bash":
                actions.append(Action(classify_command(arguments["command"]), None, arguments["command"]))
            else:
                raise ValueError(f"unknown OpenHands tool {name}")
    return actions


def parse_lbi(messages: list[str]) -> list[Action]:
    actions = []
    tags = re.compile(
        r"<execute_bash>\n?(?P<bash>.*?)</execute_bash>"
        r"|<execute_ipython>\n?(?P<ipython>.*?)</execute_ipython>"
        r'|<file_edit path=(?:"(?P<quoted>[^"]+)"|(?P<path>[^>\s"]+))[^>]*>'
        r"|(?P<finish><finish>)",
        re.S,
    )
    for message in messages:
        for tag in tags.finditer(message):
            if tag.group("bash") is not None:
                command = tag.group("bash").strip()
                actions.append(Action(classify_command(command), None, command))
            elif tag.group("ipython") is not None:
                kind = "explore" if IPYTHON_EXPLORE.match(tag.group("ipython")) else "script"
                actions.append(Action(kind, None, None))
            elif tag.group("quoted") is not None or tag.group("path") is not None:
                actions.append(Action("write", repo_path(tag.group("quoted") or tag.group("path")), None))
            else:
                actions.append(Action("finish", None, None))
    return actions


def parse_codestory(log: str) -> list[Action]:
    pick = re.search(r"PICKING BEST TRAJECTORY =+\n<traj>(\d+)</traj>", log)
    if pick is None:
        raise ValueError("no PICKING BEST TRAJECTORY marker")
    blocks = re.findall(r"START OF TRAJECTORY =+\n(.*?)\n=+ END OF TRAJECTORY", log, re.S)
    steps = blocks[int(pick.group(1))].split("## Action Taken:\n")[1:]
    actions = []
    for step in steps:
        tool = re.search(r"tool_input_partial: (\w+)\(", step)
        if tool is None:
            continue
        name = tool.group(1)
        path = re.search(r'(?:path|fs_file_path): \\"(.*?)\\"', step)
        if name == "CodeEditorParameters":
            editor = re.search(r"command: (\w+)", step)
            kind = "explore" if editor is not None and editor.group(1) == "View" else "write"
            actions.append(Action(kind, repo_path(path.group(1)) if path else None, None))
        elif name == "OpenFile":
            actions.append(Action("explore", repo_path(path.group(1)) if path else None, None))
        elif name in {"ListFiles", "SearchFileContentWithRegex"}:
            actions.append(Action("explore", None, None))
        elif name == "TerminalCommand":
            command_match = re.search(r'command: \\"(.*?)\\" \}', step, re.S)
            if command_match is None:
                raise ValueError(f"terminal step with no command: {step[:200]}")
            command = command_match.group(1).replace('\\\\"', '"')
            actions.append(Action(classify_command(command), None, command))
        elif name == "AttemptCompletion":
            actions.append(Action("finish", None, None))
        else:
            raise ValueError(f"unknown CodeStory tool {name}")
    return actions


def process_features(actions: list[Action]) -> dict[str, int | float]:
    steps = [action for action in actions if action.kind != "finish"]
    writes = [action for action in steps if action.kind == "write"]
    per_file: dict[str | None, int] = {}
    for action in writes:
        per_file[action.path] = per_file.get(action.path, 0) + 1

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
        elif action.kind in RUNS:
            if written_since_run:
                edit_run_cycles += 1
            written_since_run = False
            for path in run_since_write:
                run_since_write[path] = True

    repeated = sum(1 for previous, action in pairwise(steps) if previous == action)
    first_write = next((index for index, action in enumerate(steps) if action.kind == "write"), len(steps))
    return {
        "steps": len(steps),
        "explore_steps": sum(1 for action in steps if action.kind == "explore"),
        "writes": len(writes),
        "files_written": len(per_file),
        "max_writes_per_file": max(per_file.values(), default=0),
        "runs": sum(1 for action in steps if action.kind in RUNS),
        "test_runs": sum(1 for action in steps if action.kind == "test"),
        "script_runs": sum(1 for action in steps if action.kind == "script"),
        "env_runs": sum(1 for action in steps if action.kind == "env"),
        "edit_run_cycles": edit_run_cycles,
        "rewrites_after_run": rewrites_after_run,
        "repeated_actions": repeated,
        "first_write_fraction": first_write / len(steps) if steps else 1.0,
    }


def covers_patch(patch: str, actions: list[Action]) -> bool:
    """Whether the trajectory writes every tracked file the patch changes, so its process features describe the patch.

    A file the patch creates can come from a run, Sphinx output or a regenerated parser table, so only tracked files
    count. A trajectory cut off before its edits, or recorded from another run, fails.
    """
    written = {action.path for action in actions if action.kind == "write"}
    return all(section.path in written for section in sections(patch) if not section.created)


def parse(submission: str, trajectory: str) -> list[Action]:
    if submission == WANG_SUBMISSIONS[0]:
        return parse_codestory(trajectory)
    if submission == WANG_SUBMISSIONS[1]:
        return parse_lbi(json.loads(trajectory))
    return parse_openhands(json.loads(trajectory))


def main() -> None:
    glob = f"{DERIVED}/patches/**/*.parquet"
    rows = duckdb.execute(
        f"""
        select submission, instance_id, patch_sha, patch, trajectory
        from read_parquet('{glob}', hive_partitioning=true)
        order by submission, instance_id
        """
    ).fetchall()
    missing = [(submission, instance_id) for submission, instance_id, _, _, trajectory in rows if trajectory is None]
    if missing:
        raise ValueError(f"{len(missing)} patches have no trajectory: {missing[:5]}")
    table = []
    for submission, instance_id, sha, patch, trajectory in rows:
        actions = parse(submission, trajectory)
        table.append(
            {
                "submission": submission,
                "instance_id": instance_id,
                "patch_sha": sha,
                "covers_patch": covers_patch(patch, actions),
                **process_features(actions),
            }
        )
    pq.write_table(pa.Table.from_pylist(table), OUT)
    uncovered = [(row["submission"], row["instance_id"]) for row in table if not row["covers_patch"]]
    print(f"{len(table)} patches to {OUT}, {len(uncovered)} whose trajectory does not write the patch: {uncovered}")


if __name__ == "__main__":
    main()
