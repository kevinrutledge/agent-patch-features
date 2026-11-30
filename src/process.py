"""Process features of each stored patch's trajectory, counted over one action sequence every parsed harness
shares.

Each format is parsed to the same five action kinds, explore, write, a run (test, script, env, or other), and
finish. Learn-by-interact's trajectories record only the agent's messages, with no tool output, so no feature reads an
outcome: a feature missing for one agent would tell a model which agent wrote the patch. For the same reason a write
is any edit or creation, since Learn-by-interact's `<file_edit>` does both, whether an editor tool or a bash command
made it, and steps that call no tool, CodeStory's search root and its failed tool calls, are skipped.

CodeStory's log has one search tree per attempt and names the attempt behind the patch in its PICKING BEST
TRAJECTORY marker. The steps of a branching attempt list the path to the picked leaf, not every node of the tree.
"""

import ast
import json
import re
import shlex
from dataclasses import dataclass
from itertools import pairwise

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from features import sections
from graded import ENVIRONMENT_FILES
from patches import DERIVED, S3_DIR, WANG_SUBMISSIONS

__all__ = [
    "covers_patch",
    "main",
    "Action",
    "classify_command",
    "parse_openhands",
    "parse_lbi",
    "bash_actions",
    "parse",
    "parse_codestory",
    "parse_mini",
    "parse_refact",
    "parse_sweagent",
    "parse_moatless",
    "parse_tool_calls",
    "process_features",
]

OUT = DERIVED / "features_process.parquet"
UNPARSED = DERIVED / "process_unparsed.json"
# the agents' checkouts sit under a per-run directory, a tmpXXXX temp directory for CodeStory, under /tmp or macOS's
# /var/folders, and /workspace/<repo>__<version> or /testbed for the other two, which also write scratch files to
# /workspace itself; a relative path can start with ./
ROOT = re.compile(
    r"^(?:\./|/(?:tmp/tmp[^/]+|(?:private/)?var/folders/[^/]+/[^/]+/T/tmp[^/]+|workspace/[^/]+__[^/]+|workspace|testbed|home/engine/app/project|tmp/swebench_workdir/[^/]+|run/determined/workdir/swe_work/workspace_[^/]+/[^/]+|[^/]+__[^/]+)/)"
)
PREFIX = re.compile(r"^(?:\s*cd\s+\S+\s*(?:&&|;)\s*|[A-Z_]+=\S+\s+)+")
EXPLORE = {"ls", "find", "grep", "egrep", "rg", "cat", "head", "tail", "sed", "awk", "tree", "pwd", "wc", "less", "git"}
ENV = {"pip", "pip3", "conda", "apt", "apt-get"}
TEST = re.compile(r"\bpytest\b|-m\s+(?:pytest|unittest)\b|runtests\.py|manage\.py\s+test\b|^tox\b")
SCRIPT = re.compile(r"^python[0-9.]*\s+(?:-c\b|-(?:\s|$)|\S+\.py\b)")
IPYTHON_EXPLORE = re.compile(r"^\s*(?:open_file|scroll_up|scroll_down|goto_line|search_file|search_dir|find_file)\(")
RUNS = {"test", "script"}
STRENGTH = ["test", "script", "env", "write", "explore", "other"]
# Harnesses with no editor tool edit through bash, so a write is read from the command: a redirect, sed or perl -i,
# tee, a patch applied from a heredoc, or a Python script that writes a file. Quoted text never counts.
CONTROL = {"&&", "||", ";", "|", "&", ";;"}
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?")
PATCH_FILE = re.compile(r"^(?:\*\*\* (?:Update|Add|Delete) File: |\+\+\+ b/)(\S+)", re.M)
PY_WRITE = re.compile(r"\.write_text\(|\.write_bytes\(|\bopen\([^)]*['\"][wa]\+?['\"]")
PY_PATH = re.compile(r"(?:Path|open)\(\s*['\"]([^'\"]+)['\"]")
TEXT_CALL = re.compile(r"<function=(?P<name>\w+)>(?P<body>.*?)</function>", re.S)
TEXT_PARAMETER = re.compile(r"<parameter=(\w+)>(.*?)</parameter>", re.S)
BASH_TOOLS = {"bash", "Bash", "execute_bash", "sendShellInput", "shell", "run_command", "execute_command"}
EDITOR_TOOLS = {
    "str_replace_based_edit_tool", "file_editor", "str_replace_editor", "stringReplaceEditor", "smart_str_replace_editor",
}  # fmt: skip
SEARCH_TOOLS = {
    "find_function_usage", "search", "searchDirectory", "searchFile", "findFile", "find_symbols", "search_file", "search_dir", "list_directory",
    "read_file", "read_file_lines", "search_files", "read_multiple_files", "ripgrep_search", "directory_tree",
    "list_allowed_directories", "get_file_info", "FileRead", "FileList", "RecursiveGrep", "ProjectSummary", "GitStatus",
    "GitDiff", "view_file_content", "search_files_by_keywords", "view_directory", "ask_repository_agent",
}  # fmt: skip
WRITE_TOOLS = {
    "write_file", "replace_in_file", "edit_file", "delete_file", "delete_multiple_files", "move_file", "CodeEdit",
    "FileAdd", "FileDelete", "FileRemove",
}  # fmt: skip
FINISH_TOOLS = {"finish", "submit", "complete"}
SKIP_TOOLS = {
    "think", "sequential_thinking", "sequentialthinking", "Todo", "Think", "Feedback", "CompleteStage", "general_agent",
}  # fmt: skip
SCRIPT_TOOLS = {"execute_ipython_cell"}
OTHER_TOOLS = {"create_directory"}
# the tag prefix a transcript of Anthropic's tool calls carries, which another export may drop
PREFIXED_INVOKE = r'<(?:\w+:)?invoke name="(\w+)">(.*?)</(?:\w+:)?invoke>'
PREFIXED_PARAMETER = r'<(?:\w+:)?parameter name="(\w+)">(.*?)</(?:\w+:)?parameter>'
PATH_KEYS = ("path", "file_path", "file_name", "filePath", "dir_path", "directory", "source")
MOATLESS = {
    "ReadFileArgs": "explore", "GrepToolArgs": "explore", "GlobArgs": "explore", "ListFilesArgs": "explore",
    "SemanticSearchArgs": "explore", "FindClassArgs": "explore", "FindFunctionArgs": "explore", "ViewCodeArgs": "explore",
    "CreatePythonFileArgs": "write", "StringReplaceArgs": "write", "AppendStringArgs": "write", "RunTestsArgs": "test",
    "RunPythonScriptArgs": "script", "VerifiedFinishArgs": "finish", "FinishArgs": "finish",
}  # fmt: skip
# each format's parser, matched on the submission name, since the same JSON shape carries different tool sets
TOOL_CALL_FORMATS = (
    "openhands",
    "skywork",
    "bloop",
    "enginelabs",
    "entropo",
    "sonar-foundation",
    "frogboss",
    "frogmini",
)
MINI_SUBMIT = ("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "MINI_SWE_AGENT_FINAL_OUTPUT")
SWEAGENT_EXPLORE = {"open", "goto", "scroll_up", "scroll_down", "search_dir", "search_file", "find_file", "filemap"}
REFACT_EXPLORE = {"cat", "tree", "search_pattern", "search_symbol_definition", "search_symbol_usages", "locate"}
REFACT_WRITE = {"create_textdoc", "update_textdoc", "update_textdoc_regex", "replace_textdoc", "rm", "mv"}


@dataclass(frozen=True)
class Action:
    kind: str
    path: str | None
    command: str | None


def repo_path(path: str) -> str:
    return ROOT.sub("", path)


def simple_commands(command: str) -> list[tuple[list[str], str]]:
    """Each simple command in a bash command as shell tokens, with the heredoc body it opens, so a quoted `;` or `>`
    stays inside its argument."""
    lines = command.split("\n")
    commands: list[tuple[list[str], str]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        body = ""
        heredoc = HEREDOC.search(line)
        if heredoc is not None:
            collected = []
            while index < len(lines) and lines[index].strip() != heredoc.group(1):
                collected.append(lines[index])
                index += 1
            index += 1
            body = "\n".join(collected)
        try:
            lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            tokens = list(lexer)
        except ValueError:
            tokens = line.split()
        current: list[str] = []
        for token in [*tokens, ";"]:
            if token in CONTROL:
                if current:
                    commands.append((current, body if any(t.startswith("<<") for t in current) else ""))
                current = []
            else:
                current.append(token)
    return commands


def write_targets(tokens: list[str], body: str, redirects: bool = True) -> list[str]:
    """The files one simple command writes. A run's own output redirect is left out when `redirects` is off, since a script
    that logs to a file did not edit the code."""
    words = [token for token in tokens if not re.match(r"^[A-Z_]+=", token)]
    if not words:
        return []
    name = words[0].rsplit("/", 1)[-1]
    targets = []
    for operator, target in pairwise(words):
        if redirects and operator in (">", ">>") and not target.startswith("&") and target != "/dev/null":
            targets.append(target)
    if name in ("sed", "perl") and any(word.startswith("-i") for word in words[1:]):
        operands = [word for word in words[1:] if not word.startswith("-")]
        if len(operands) >= 2:
            targets.append(operands[-1])
    if name == "tee":
        targets += [word for word in words[1:] if not word.startswith("-") and word != "/dev/null"]
    if name in ("apply_patch", "patch") or words[:2] == ["git", "apply"]:
        targets += PATCH_FILE.findall(body)
    if name.startswith("python"):
        code = body or (words[words.index("-c") + 1] if "-c" in words and words.index("-c") + 1 < len(words) else "")
        if PY_WRITE.search(code):
            targets += PY_PATH.findall(code)
    return [target for target in targets if target]


def classify_part(command: str) -> str:
    stripped = PREFIX.sub("", command.strip())
    if TEST.search(stripped):
        return "test"
    if SCRIPT.match(stripped):
        return "script"
    first = stripped.split()[0] if stripped.split() else ""
    if first in ENV:
        return "env"
    if first in EXPLORE:
        return "explore"
    return "other"


def classify_command(command: str) -> str:
    """The strongest kind among the command's parts, since agents write `cd` on one line and the run on the next."""
    return bash_actions(command)[0].kind


def wrapped_command(tokens: list[str]) -> str | None:
    """The command inside a `bash -c` or `sh -c` wrapper, such as harness_ai's `docker exec <id> /bin/bash -l -c "..."`,
    or None when the tokens run no wrapper."""
    for index, token in enumerate(tokens[:-1]):
        if token.rsplit("/", 1)[-1] in ("bash", "sh") and any(
            flag in ("-c", "-lc") for flag in tokens[index + 1 : index + 3]
        ):
            flag = next(position for position in range(index + 1, len(tokens)) if tokens[position] in ("-c", "-lc"))
            return tokens[flag + 1] if flag + 1 < len(tokens) else None
    return None


def bash_actions(command: str) -> list[Action]:
    """The actions one bash command takes: a write per file it writes, then the run it starts, or its single strongest
    kind when it writes nothing."""
    kinds = []
    targets = []
    for tokens, body in simple_commands(command):
        inner = wrapped_command(tokens)
        if inner is not None:
            for action in bash_actions(inner):
                kinds.append(action.kind)
                if action.kind == "write" and action.path:
                    targets.append(action.path)
            continue
        base = classify_part(" ".join(tokens))
        if base in ("test", "env"):
            kinds.append(base)
            continue
        found = write_targets(tokens, body, redirects=base != "script")
        targets += found
        kinds.append("write" if found else base)
    if not targets:
        return [Action(min(kinds or ["other"], key=STRENGTH.index), None, command)]
    paths = list(dict.fromkeys(repo_path(target) for target in targets))
    writes = [Action("write", path, command) for path in paths]
    # a command that writes a file and then runs something is both, so an edit-and-run cycle still counts
    runs = [kind for kind in kinds if kind in RUNS or kind == "env"]
    if runs:
        writes.append(Action(min(runs, key=STRENGTH.index), None, command))
    return writes


def openhands_calls(message: dict) -> list[tuple[str, dict]]:
    """A message's tool calls as names and arguments, read from `tool_calls`, or from the text form a model with no
    native tool calls writes, `<function=NAME>` with `<parameter=KEY>` tags."""
    calls = [
        (tool_call["function"]["name"], json.loads(tool_call["function"]["arguments"]))
        for tool_call in message.get("tool_calls") or []
    ]
    if calls or message.get("role") != "assistant":
        return calls
    for function in TEXT_CALL.finditer(message_text(message.get("content"))):
        arguments = {name: value.strip("\n") for name, value in TEXT_PARAMETER.findall(function.group("body"))}
        calls.append((function.group("name"), arguments))
    return calls


def parse_openhands(messages: list[dict]) -> list[Action]:
    actions = []
    for message in messages:
        for name, arguments in openhands_calls(message):
            if name == "str_replace_editor":
                kind = "explore" if arguments["command"] == "view" else "write"
                actions.append(Action(kind, repo_path(arguments["path"]), None))
            elif name == "execute_bash":
                actions.extend(bash_actions(arguments["command"]))
            elif name == "execute_ipython_cell":
                actions.append(Action("script", None, None))
            elif name == "finish":
                actions.append(Action("finish", None, None))
            elif name == "think":
                continue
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
                actions.extend(bash_actions(command))
            elif tag.group("ipython") is not None:
                kind = "explore" if IPYTHON_EXPLORE.match(tag.group("ipython")) else "script"
                actions.append(Action(kind, None, None))
            elif tag.group("quoted") is not None or tag.group("path") is not None:
                actions.append(Action("write", repo_path(tag.group("quoted") or tag.group("path")), None))
            else:
                actions.append(Action("finish", None, None))
    return actions


def message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def parse_mini(messages: list[dict]) -> list[Action]:
    """mini-SWE-agent's actions, one bash command a step, from a fenced bash block, a `<bash_code>` tag, or a bash tool
    call. Its submit sentinel is the finish."""
    actions = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        text = message_text(message.get("content"))
        blocks = re.findall(r"```bash\n(.*?)```|<bash_code>(.*?)</bash_code>", text, re.S)
        commands = [fenced or tagged for fenced, tagged in blocks]
        for tool_call in message.get("tool_calls") or []:
            if tool_call["function"]["name"] == "bash":
                commands.append(json.loads(tool_call["function"]["arguments"]).get("command", ""))
        for block in commands:
            if any(sentinel in block for sentinel in MINI_SUBMIT):
                actions.append(Action("finish", None, None))
            elif block.strip():
                actions.extend(bash_actions(block.strip()))
    return actions


def parse_sweagent(data: dict) -> list[Action]:
    """SWE-agent's actions from both of its command sets, the editor commands of version 0, where `edit` changes the open
    file, and the `str_replace_editor` subcommands of version 1. Anything else is bash."""
    actions = []
    for step in data.get("trajectory") or []:
        command = (step.get("action") or "").strip()
        words = command.split()
        if not words:
            continue
        state = step.get("state") or {}
        if isinstance(state, str):
            state = json.loads(state) if state.strip().startswith("{") else {}
        name = words[0]
        if name == "str_replace_editor" and len(words) >= 3:
            kind = "explore" if words[1] == "view" else "write"
            actions.append(Action(kind, repo_path(words[2]), None))
        elif name in SWEAGENT_EXPLORE:
            path = repo_path(words[1]) if name == "open" and len(words) > 1 else None
            actions.append(Action("explore", path, None))
        elif name == "edit":
            open_file = state.get("open_file")
            actions.append(Action("write", repo_path(open_file) if open_file and open_file != "n/a" else None, None))
        elif name == "create" and len(words) > 1:
            actions.append(Action("write", repo_path(words[1]), None))
        elif name == "submit":
            actions.append(Action("finish", None, None))
        else:
            actions.extend(bash_actions(command))
    return actions


def parse_refact(messages: list[dict]) -> list[Action]:
    """Refact's actions from its tool calls, its file readers and searches as explore and its document tools as writes."""
    actions = []
    for message in messages:
        for tool_call in message.get("tool_calls") or []:
            name = tool_call["function"]["name"]
            arguments = json.loads(tool_call["function"].get("arguments") or "{}")
            if name == "shell":
                actions.extend(bash_actions(arguments.get("command", "")))
            elif name in REFACT_EXPLORE:
                paths = arguments.get("paths") or arguments.get("path")
                actions.append(
                    Action("explore", repo_path(paths) if isinstance(paths, str) and "," not in paths else None, None)
                )
            elif name in REFACT_WRITE:
                path = arguments.get("path")
                actions.append(Action("write", repo_path(path) if isinstance(path, str) else None, None))
    return actions


def calls_in(message: dict) -> list[tuple[str, dict]]:
    """A message's or step's tool calls as names and arguments: native `tool_calls`, LangChain's `additional_kwargs`, or
    the `<function=NAME>` text form in an assistant message or a step's action. A system prompt's example call is not a
    call."""
    native = message.get("tool_calls") or (message.get("additional_kwargs") or {}).get("tool_calls") or []
    calls = [(call["function"]["name"], json.loads(call["function"].get("arguments") or "{}")) for call in native]
    if calls:
        return calls
    if message.get("role") == "assistant":
        text = message_text(message.get("content"))
    elif "action" in message and "role" not in message:
        text = str(message.get("action") or "")
    else:
        return []
    for function in TEXT_CALL.finditer(text):
        arguments = {name: value.strip("\n") for name, value in TEXT_PARAMETER.findall(function.group("body"))}
        calls.append((function.group("name"), arguments))
    return calls


def call_path(arguments: dict) -> str | None:
    for key in PATH_KEYS:
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return repo_path(value)
    return None


def map_call(name: str, arguments: dict, strict: bool = True) -> list[Action]:
    """The actions one tool call takes, by the tool's kind across every format. An unknown tool raises when `strict`, since
    a native tool list names every tool the harness gave, and is skipped otherwise, since a text call can name a tool the
    harness rejected."""
    if name in BASH_TOOLS:
        return bash_actions(str(arguments.get("command") or arguments.get("cmd") or arguments.get("input") or ""))
    if name in EDITOR_TOOLS:
        return [Action("explore" if arguments.get("command") == "view" else "write", call_path(arguments), None)]
    if name in SEARCH_TOOLS:
        return [Action("explore", call_path(arguments), None)]
    if name in WRITE_TOOLS:
        return [Action("write", call_path(arguments), None)]
    if name in FINISH_TOOLS:
        return [Action("finish", None, None)]
    if name in SCRIPT_TOOLS:
        return [Action("script", None, None)]
    if name in OTHER_TOOLS:
        return [Action("other", None, None)]
    if name in SKIP_TOOLS or not strict:
        return []
    raise ValueError(f"unknown tool {name}")


def parse_tool_calls(messages: list[dict]) -> list[Action]:
    """The actions of a message list whose tool calls are native, LangChain-wrapped, or text, mapped by tool name."""
    actions = []
    for message in messages:
        if isinstance(message, dict):
            for name, arguments in calls_in(message):
                actions.extend(map_call(name, arguments))
    return actions


def literal(text: str) -> dict:
    try:
        value = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}


def text_calls(submission: str, text: str) -> list[tuple[str, dict]]:
    """The tool calls a plain-text log records, read by its harness's own markup: Anthropic's invoke tags, JoyCode's TOOL
    CALL blocks, Qodo's tool lines, Augment's input fields, Artemis's JSON messages, Lingxi's action lines, harness_ai's
    echoed results, devlo's editor output, and R2E's function tags."""
    name = submission.lower()
    if "tools_claude" in name:
        return [
            (invoke.group(1), dict(re.findall(PREFIXED_PARAMETER, invoke.group(2), re.S)))
            for invoke in re.finditer(PREFIXED_INVOKE, text, re.S)
        ]
    if "joycode" in name:
        return [
            (call.group(1), literal(call.group(2)))
            for call in re.finditer(r"TOOL CALL \[(\w+)\]:\n(?:[^\n]*\n)*?\s*Tool Input: ([^\n]*)", text)
        ]
    if "qodo" in name:
        calls = []
        for call in re.finditer(r"^- Used tool: (\w+)\n((?:  \S[^\n]*\n)*)", text, re.M):
            arguments = dict(re.findall(r"^  (\w+): (.*)$", call.group(2), re.M))
            calls.append((call.group(1), arguments))
        return calls
    if "augment" in name:
        clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
        calls = []
        for call in re.finditer(r"calling tool '(\w+)' with input:\n(.*?)(?=\n\s*tool '\w+' output|\Z)", clean, re.S):
            fields = [field.strip() for field in re.split(r"\n\s*-------(?:\n|$)", call.group(2).rstrip())]
            calls.append((call.group(1), dict(zip(fields[0::2], fields[1::2], strict=False))))
        return calls
    if "artemis" in name:
        calls = []
        decoder = json.JSONDecoder()
        for found in re.finditer(r"New message \([^)]*\):\s*\n(?=\{)", text):
            try:
                message, _ = decoder.raw_decode(text, found.end())
            except json.JSONDecodeError:
                continue
            calls += [(call["name"], call.get("args") or {}) for call in message.get("toolCalls") or []]
        return calls
    if "lingxi" in name:
        return [
            (call.group(1), literal(call.group(2)))
            for call in re.finditer(r"### 🎯 Action\n(\w+)\((\{.*?\})\)\s*$", text, re.S | re.M)
        ]
    if "harness_ai" in name:
        calls = []
        decoder = json.JSONDecoder()
        for found in re.finditer(r"\[Result: (\w+)\]\n", text):
            if not text.startswith("{", found.end()):
                # a result that is not a JSON object reports a failed call, which the other parsers skip as well
                continue
            try:
                result, _ = decoder.raw_decode(text, found.end())
            except json.JSONDecodeError:
                # the log prints a multi-line search pattern with raw newlines, so the object does not decode
                echoed = re.search(r'"(?:file_path|path|command)": "([^"\n]+)"', text[found.end() : found.end() + 2000])
                result = {"file_path": echoed.group(1)} if echoed else {}
            calls.append((found.group(1), result if isinstance(result, dict) else {}))
        return calls
    if "devlo" in name:
        calls = []
        for found in re.finditer(
            r"Here's the result of running `cat -n` on (\S+?):|The file (\S+) has been edited|File created successfully at: (\S+)",
            text,
        ):
            viewed, edited, created = found.groups()
            calls.append(("read_file", {"path": viewed}) if viewed else ("write_file", {"path": edited or created}))
        return calls
    if "r2eagent" in name:
        return [
            (
                function.group("name"),
                {key: value.strip("\n") for key, value in TEXT_PARAMETER.findall(function.group("body"))},
            )
            for function in TEXT_CALL.finditer(text)
        ]
    raise ValueError(f"no parser for the trajectory format of {submission}")


def parse_moatless(data: dict) -> list[Action]:
    """Moatless's actions from its search tree's action steps, each kind set by the action's argument class."""
    actions = []
    for node in data.get("nodes") or []:
        for step in node.get("action_steps") or []:
            action = step.get("action") or {}
            kind = MOATLESS.get(str(action.get("action_args_class", "")).rsplit(".", 1)[-1])
            if kind is not None:
                actions.append(Action(kind, call_path(action) if kind in ("explore", "write") else None, None))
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
            actions.extend(bash_actions(command))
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
    # the environment pins in setup.py, tox.ini, and pyproject.toml come from the image, as the graded check sets aside
    return all(
        section.path in written
        for section in sections(patch)
        if not section.created and section.path not in ENVIRONMENT_FILES
    )


def parse(submission: str, trajectory: str) -> list[Action]:
    """The action sequence of a trajectory, by the format its submission name matches. An unknown format, or one that
    yields no action, raises, so the row is counted as unparsed rather than given empty features."""
    if submission == WANG_SUBMISSIONS[0]:
        return parse_codestory(trajectory)
    if submission == WANG_SUBMISSIONS[1]:
        return parse_lbi(json.loads(trajectory))
    if submission == WANG_SUBMISSIONS[2]:
        return parse_openhands(json.loads(trajectory))
    name = submission.lower()
    if "mini-v" in name or "sweagent" in name:
        # mini-SWE-agent's first release wrote SWE-agent's format, and live-SWE-agent writes mini's
        data = json.loads(trajectory)
        if isinstance(data.get("trajectory"), list):
            actions = parse_sweagent(data)
        else:
            actions = parse_mini(data["messages"])
    elif "refact" in name:
        actions = parse_refact(json.loads(trajectory))
    elif any(format_name in name for format_name in TOOL_CALL_FORMATS):
        data = json.loads(trajectory)
        actions = parse_tool_calls(data["messages"] if isinstance(data, dict) else data)
    elif "moatless" in name:
        actions = parse_moatless(json.loads(trajectory))
    elif "agentless" in name:
        # a fixed localize-then-repair pipeline, so its only edits are the patch itself and no step is an agent's choice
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
    glob = f"{DERIVED}/patches/**/*.parquet"
    rows = duckdb.execute(
        f"""
        select submission, instance_id, patch_sha, patch, trajectory, trajectory_key
        from read_parquet('{glob}', hive_partitioning=true, union_by_name=true)
        order by submission, instance_id
        """
    ).fetchall()
    table = []
    unparsed = []
    for submission, instance_id, sha, patch, trajectory, trajectory_key in rows:
        if trajectory is None and trajectory_key:
            trajectory = (S3_DIR / trajectory_key).read_bytes().decode(errors="replace")
        if trajectory is None:
            unparsed.append({"submission": submission, "instance_id": instance_id, "reason": "no trajectory"})
            continue
        try:
            actions = parse(submission, trajectory)
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            unparsed.append({"submission": submission, "instance_id": instance_id, "reason": str(error)[:200]})
            continue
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
    # a row with no parsable trajectory is left out of the table and listed here, so no row gets empty features
    UNPARSED.write_text(json.dumps(unparsed, indent=1) + "\n")
    uncovered = sum(1 for row in table if not row["covers_patch"])
    print(
        f"{len(table)} patches to {OUT}, {len(unparsed)} unparsed, {uncovered} whose trajectory does not write the patch"
    )


if __name__ == "__main__":
    main()
