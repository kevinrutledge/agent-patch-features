"""Tokenize agent bash commands and classify them into unified trajectory actions.

Harness-specific trajectory log formats live in ``process_parsers.py``; this
module handles shell splitting, heredoc extraction, path normalization, write
target detection, and command strength ranking.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from itertools import pairwise

__all__ = [
    "Action",
    "RUN_KINDS",
    "bash_actions",
    "classify_command",
    "classify_part",
    "repo_path",
    "simple_commands",
    "wrapped_command",
    "write_targets",
]

# Agents run checkouts under harness-specific roots (CodeStory temp dirs, /workspace, /testbed, etc.).
ROOT_PREFIX = re.compile(
    r"^(?:\./|/(?:tmp/tmp[^/]+|(?:private/)?var/folders/[^/]+/[^/]+/T/tmp[^/]+"
    r"|workspace/[^/]+__[^/]+|workspace|testbed|home/engine/app/project"
    r"|tmp/swebench_workdir/[^/]+|run/determined/workdir/swe_work/workspace_[^/]+/[^/]+"
    r"|[^/]+__[^/]+)/)"
)
COMMAND_PREFIX = re.compile(r"^(?:\s*cd\s+\S+\s*(?:&&|;)\s*|[A-Z_]+=\S+\s+)+")
ENV_ASSIGNMENT = re.compile(r"^[A-Z_]+=")

EXPLORE_COMMANDS = frozenset(
    {"ls", "find", "grep", "egrep", "rg", "cat", "head", "tail", "sed", "awk", "tree", "pwd", "wc", "less", "git"}
)
ENV_COMMANDS = frozenset({"pip", "pip3", "conda", "apt", "apt-get"})
TEST_COMMAND = re.compile(r"\bpytest\b|-m\s+(?:pytest|unittest)\b|runtests\.py|manage\.py\s+test\b|^tox\b")
PYTHON_SCRIPT = re.compile(r"^python[0-9.]*\s+(?:-c\b|-(?:\s|$)|\S+\.py\b)")

RUN_KINDS = frozenset({"test", "script"})
KIND_PRIORITY = ("test", "script", "env", "write", "explore", "other")
SHELL_SEPARATORS = frozenset({"&&", "||", ";", "|", "&", ";;"})

# Harnesses without an editor tool modify files through bash redirects, in-place editors, patches, or inline Python.
HEREDOC_OPENER = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?")
PATCH_TARGET = re.compile(r"^(?:\*\*\* (?:Update|Add|Delete) File: |\+\+\+ b/)(\S+)", re.M)
PYTHON_WRITE_CALL = re.compile(r"\.write_text\(|\.write_bytes\(|\bopen\([^)]*['\"][wa]\+?['\"]")
PYTHON_PATH_ARG = re.compile(r"(?:Path|open)\(\s*['\"]([^'\"]+)['\"]")


@dataclass(frozen=True)
class Action:
    kind: str
    path: str | None
    command: str | None


def repo_path(path: str) -> str:
    """Strip known harness checkout prefixes so paths match repository-relative diff paths."""
    return ROOT_PREFIX.sub("", path)


def tokenize_shell_line(line: str) -> list[str]:
    try:
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return line.split()


def simple_commands(command: str) -> list[tuple[list[str], str]]:
    """Split a bash script into simple commands paired with any heredoc body they open."""
    lines = command.split("\n")
    commands: list[tuple[list[str], str]] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        index += 1

        heredoc_body = ""
        heredoc_match = HEREDOC_OPENER.search(line)
        if heredoc_match is not None:
            delimiter = heredoc_match.group(1)
            collected: list[str] = []
            while index < len(lines) and lines[index].strip() != delimiter:
                collected.append(lines[index])
                index += 1
            index += 1
            heredoc_body = "\n".join(collected)

        current: list[str] = []
        for token in [*tokenize_shell_line(line), ";"]:
            if token in SHELL_SEPARATORS:
                if current:
                    body = heredoc_body if any(part.startswith("<<") for part in current) else ""
                    commands.append((current, body))
                current = []
            else:
                current.append(token)
    return commands


def extract_python_inline_code(words: list[str], heredoc_body: str) -> str:
    if heredoc_body:
        return heredoc_body
    if "-c" in words:
        flag_index = words.index("-c")
        if flag_index + 1 < len(words):
            return words[flag_index + 1]
    return ""


def write_targets(tokens: list[str], body: str, redirects: bool = True) -> list[str]:
    """Return file paths written by one tokenized shell command.

    When ``redirects`` is false, shell output redirections are ignored so a test
    or script logging stdout to a file is not mistaken for a code edit.
    """
    words = [token for token in tokens if not ENV_ASSIGNMENT.match(token)]
    if not words:
        return []

    program = words[0].rsplit("/", 1)[-1]
    targets: list[str] = []

    if redirects:
        for operator, target in pairwise(words):
            if operator in (">", ">>") and not target.startswith("&") and target != "/dev/null":
                targets.append(target)

    if program in ("sed", "perl") and any(word.startswith("-i") for word in words[1:]):
        operands = [word for word in words[1:] if not word.startswith("-")]
        if len(operands) >= 2:
            targets.append(operands[-1])

    if program == "tee":
        targets.extend(word for word in words[1:] if not word.startswith("-") and word != "/dev/null")

    if program in ("apply_patch", "patch") or words[:2] == ["git", "apply"]:
        targets.extend(PATCH_TARGET.findall(body))

    if program.startswith("python"):
        code = extract_python_inline_code(words, body)
        if PYTHON_WRITE_CALL.search(code):
            targets.extend(PYTHON_PATH_ARG.findall(code))

    return [target for target in targets if target]


def classify_part(command: str) -> str:
    """Classify a single non-writing shell command into ``test``, ``script``, ``env``, ``explore``, or ``other``."""
    stripped = COMMAND_PREFIX.sub("", command.strip())
    if TEST_COMMAND.search(stripped):
        return "test"
    if PYTHON_SCRIPT.match(stripped):
        return "script"
    parts = stripped.split()
    first = parts[0] if parts else ""
    if first in ENV_COMMANDS:
        return "env"
    if first in EXPLORE_COMMANDS:
        return "explore"
    return "other"


def wrapped_command(tokens: list[str]) -> str | None:
    """Return the inner script of a ``bash -c`` / ``sh -c`` wrapper, or ``None`` if absent."""
    for index, token in enumerate(tokens[:-1]):
        if token.rsplit("/", 1)[-1] not in ("bash", "sh"):
            continue
        window = tokens[index + 1 : index + 3]
        if any(flag in ("-c", "-lc") for flag in window):
            flag_pos = next(pos for pos in range(index + 1, len(tokens)) if tokens[pos] in ("-c", "-lc"))
            return tokens[flag_pos + 1] if flag_pos + 1 < len(tokens) else None
    return None


def strongest_kind(kinds: list[str]) -> str:
    return min(kinds or ["other"], key=KIND_PRIORITY.index)


def bash_actions(command: str) -> list[Action]:
    """Return write actions for every file modified by ``command`` plus any run action it executes."""
    kinds: list[str] = []
    targets: list[str] = []

    for tokens, body in simple_commands(command):
        inner = wrapped_command(tokens)
        if inner is not None:
            for action in bash_actions(inner):
                kinds.append(action.kind)
                if action.kind == "write" and action.path:
                    targets.append(action.path)
            continue

        base_kind = classify_part(" ".join(tokens))
        if base_kind in ("test", "env"):
            kinds.append(base_kind)
            continue

        found_targets = write_targets(tokens, body, redirects=base_kind != "script")
        targets.extend(found_targets)
        kinds.append("write" if found_targets else base_kind)

    if not targets:
        return [Action(kind=strongest_kind(kinds), path=None, command=command)]

    unique_paths = list(dict.fromkeys(repo_path(target) for target in targets))
    actions = [Action(kind="write", path=path, command=command) for path in unique_paths]

    # Preserve both the edit and subsequent run so single-command edit-and-test cycles still register.
    run_kinds = [kind for kind in kinds if kind in RUN_KINDS or kind == "env"]
    if run_kinds:
        actions.append(Action(kind=strongest_kind(run_kinds), path=None, command=command))
    return actions


def classify_command(command: str) -> str:
    """Return the highest-priority action kind represented by ``command``."""
    return bash_actions(command)[0].kind
