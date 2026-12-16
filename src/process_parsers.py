"""Parse harness-specific trajectory formats into unified ``Action`` sequences.

Shell tokenization lives in ``process_bash.py`` and feature aggregation lives in
``process.py``; this module maps each SWE-bench submission harness's JSON or
plain-text log format into the shared five-kind action stream.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable
from typing import Any

from process_bash import Action, bash_actions, repo_path

__all__ = [
    "TOOL_CALL_FORMATS",
    "map_call",
    "parse_codestory",
    "parse_lbi",
    "parse_mini",
    "parse_moatless",
    "parse_openhands",
    "parse_refact",
    "parse_sweagent",
    "parse_tool_calls",
    "text_calls",
]

IPYTHON_EXPLORE = re.compile(r"^\s*(?:open_file|scroll_up|scroll_down|goto_line|search_file|search_dir|find_file)\(")
TEXT_CALL = re.compile(r"<function=(?P<name>\w+)>(?P<body>.*?)</function>", re.S)
TEXT_PARAMETER = re.compile(r"<parameter=(\w+)>(.*?)</parameter>", re.S)

# Anthropic XML invoke tags carry an optional namespace prefix depending on the log exporter.
PREFIXED_INVOKE = r'<(?:\w+:)?invoke name="(\w+)">(.*?)</(?:\w+:)?invoke>'
PREFIXED_PARAMETER = r'<(?:\w+:)?parameter name="(\w+)">(.*?)</(?:\w+:)?parameter>'

BASH_TOOLS = frozenset({"bash", "Bash", "execute_bash", "sendShellInput", "shell", "run_command", "execute_command"})
EDITOR_TOOLS = frozenset(
    {
        "str_replace_based_edit_tool",
        "file_editor",
        "str_replace_editor",
        "stringReplaceEditor",
        "smart_str_replace_editor",
    }
)
SEARCH_TOOLS = frozenset(
    {
        "find_function_usage",
        "search",
        "searchDirectory",
        "searchFile",
        "findFile",
        "find_symbols",
        "search_file",
        "search_dir",
        "list_directory",
        "read_file",
        "read_file_lines",
        "search_files",
        "read_multiple_files",
        "ripgrep_search",
        "directory_tree",
        "list_allowed_directories",
        "get_file_info",
        "FileRead",
        "FileList",
        "RecursiveGrep",
        "ProjectSummary",
        "GitStatus",
        "GitDiff",
        "view_file_content",
        "search_files_by_keywords",
        "view_directory",
        "ask_repository_agent",
    }
)
WRITE_TOOLS = frozenset(
    {
        "write_file",
        "replace_in_file",
        "edit_file",
        "delete_file",
        "delete_multiple_files",
        "move_file",
        "CodeEdit",
        "FileAdd",
        "FileDelete",
        "FileRemove",
    }
)
FINISH_TOOLS = frozenset({"finish", "submit", "complete"})
SKIP_TOOLS = frozenset(
    {
        "think",
        "sequential_thinking",
        "sequentialthinking",
        "Todo",
        "Think",
        "Feedback",
        "CompleteStage",
        "general_agent",
    }
)
SCRIPT_TOOLS = frozenset({"execute_ipython_cell"})
OTHER_TOOLS = frozenset({"create_directory"})

PATH_KEYS = ("path", "file_path", "file_name", "filePath", "dir_path", "directory", "source")

MOATLESS_KINDS: dict[str, str] = {
    "ReadFileArgs": "explore",
    "GrepToolArgs": "explore",
    "GlobArgs": "explore",
    "ListFilesArgs": "explore",
    "SemanticSearchArgs": "explore",
    "FindClassArgs": "explore",
    "FindFunctionArgs": "explore",
    "ViewCodeArgs": "explore",
    "CreatePythonFileArgs": "write",
    "StringReplaceArgs": "write",
    "AppendStringArgs": "write",
    "RunTestsArgs": "test",
    "RunPythonScriptArgs": "script",
    "VerifiedFinishArgs": "finish",
    "FinishArgs": "finish",
}

# Submissions using native or LangChain JSON message lists with standard tool-call schemas.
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
MINI_SUBMIT_SENTINELS = ("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "MINI_SWE_AGENT_FINAL_OUTPUT")
SWEAGENT_EXPLORE = frozenset(
    {"open", "goto", "scroll_up", "scroll_down", "search_dir", "search_file", "find_file", "filemap"}
)
REFACT_EXPLORE = frozenset(
    {"cat", "tree", "search_pattern", "search_symbol_definition", "search_symbol_usages", "locate"}
)
REFACT_WRITE = frozenset({"create_textdoc", "update_textdoc", "update_textdoc_regex", "replace_textdoc", "rm", "mv"})

LBI_TAGS = re.compile(
    r"<execute_bash>\n?(?P<bash>.*?)</execute_bash>"
    r"|<execute_ipython>\n?(?P<ipython>.*?)</execute_ipython>"
    r'|<file_edit path=(?:"(?P<quoted>[^"]+)"|(?P<path>[^>\s"]+))[^>]*>'
    r"|(?P<finish><finish>)",
    re.S,
)
MINI_BASH_BLOCK = re.compile(r"```bash\n(.*?)```|<bash_code>(.*?)</bash_code>", re.S)
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")

# Cap fallback regex scanning when malformed harness_ai JSON spans multiple lines.
HARNESS_AI_SCAN_WINDOW = 2000


def message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def parse_text_function_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for match in TEXT_CALL.finditer(text):
        arguments = {name: value.strip("\n") for name, value in TEXT_PARAMETER.findall(match.group("body"))}
        calls.append((match.group("name"), arguments))
    return calls


def call_path(arguments: dict[str, Any]) -> str | None:
    for key in PATH_KEYS:
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return repo_path(value)
    return None


def map_call(name: str, arguments: dict[str, Any], strict: bool = True) -> list[Action]:
    """Translate one tool invocation into unified ``Action`` items.

    When ``strict`` is true, unknown tool names raise :class:`ValueError` because
    native tool schemas enumerate every tool exposed by the harness.
    """
    if name in BASH_TOOLS:
        raw_command = str(arguments.get("command") or arguments.get("cmd") or arguments.get("input") or "")
        return bash_actions(raw_command)
    if name in EDITOR_TOOLS:
        kind = "explore" if arguments.get("command") == "view" else "write"
        return [Action(kind=kind, path=call_path(arguments), command=None)]
    if name in SEARCH_TOOLS:
        return [Action(kind="explore", path=call_path(arguments), command=None)]
    if name in WRITE_TOOLS:
        return [Action(kind="write", path=call_path(arguments), command=None)]
    if name in FINISH_TOOLS:
        return [Action(kind="finish", path=None, command=None)]
    if name in SCRIPT_TOOLS:
        return [Action(kind="script", path=None, command=None)]
    if name in OTHER_TOOLS:
        return [Action(kind="other", path=None, command=None)]
    if name in SKIP_TOOLS or not strict:
        return []
    raise ValueError(f"unknown tool {name}")


def openhands_calls(message: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    calls = [
        (tool_call["function"]["name"], json.loads(tool_call["function"]["arguments"]))
        for tool_call in message.get("tool_calls") or []
    ]
    if calls or message.get("role") != "assistant":
        return calls
    return parse_text_function_calls(message_text(message.get("content")))


def parse_openhands(messages: list[dict[str, Any]]) -> list[Action]:
    """Parse OpenHands messages using native tool calls or XML function blocks."""
    actions: list[Action] = []
    for message in messages:
        for name, arguments in openhands_calls(message):
            if name == "str_replace_editor":
                kind = "explore" if arguments["command"] == "view" else "write"
                actions.append(Action(kind=kind, path=repo_path(arguments["path"]), command=None))
            elif name == "execute_bash":
                actions.extend(bash_actions(arguments["command"]))
            elif name == "execute_ipython_cell":
                actions.append(Action(kind="script", path=None, command=None))
            elif name == "finish":
                actions.append(Action(kind="finish", path=None, command=None))
            elif name == "think":
                continue
            else:
                raise ValueError(f"unknown OpenHands tool {name}")
    return actions


def parse_lbi(messages: list[str]) -> list[Action]:
    """Parse Learn-by-Interact assistant message strings into actions."""
    actions: list[Action] = []
    for message in messages:
        for match in LBI_TAGS.finditer(message):
            if match.group("bash") is not None:
                actions.extend(bash_actions(match.group("bash").strip()))
            elif match.group("ipython") is not None:
                kind = "explore" if IPYTHON_EXPLORE.match(match.group("ipython")) else "script"
                actions.append(Action(kind=kind, path=None, command=None))
            elif match.group("quoted") is not None or match.group("path") is not None:
                target = match.group("quoted") or match.group("path")
                actions.append(Action(kind="write", path=repo_path(target), command=None))
            else:
                actions.append(Action(kind="finish", path=None, command=None))
    return actions


def parse_mini(messages: list[dict[str, Any]]) -> list[Action]:
    """Parse mini-SWE-agent fenced bash blocks, ``<bash_code>`` tags, or bash tool calls."""
    actions: list[Action] = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        text = message_text(message.get("content"))
        commands = [fenced or tagged for fenced, tagged in MINI_BASH_BLOCK.findall(text)]
        for tool_call in message.get("tool_calls") or []:
            if tool_call["function"]["name"] == "bash":
                commands.append(json.loads(tool_call["function"]["arguments"]).get("command", ""))
        for block in commands:
            if any(sentinel in block for sentinel in MINI_SUBMIT_SENTINELS):
                actions.append(Action(kind="finish", path=None, command=None))
            elif block.strip():
                actions.extend(bash_actions(block.strip()))
    return actions


def parse_sweagent(data: dict[str, Any]) -> list[Action]:
    """Parse SWE-agent v0 editor commands and v1 ``str_replace_editor`` trajectories."""
    actions: list[Action] = []
    for step in data.get("trajectory") or []:
        command = (step.get("action") or "").strip()
        words = command.split()
        if not words:
            continue

        raw_state = step.get("state") or {}
        if isinstance(raw_state, str):
            state = json.loads(raw_state) if raw_state.strip().startswith("{") else {}
        else:
            state = raw_state

        name = words[0]
        if name == "str_replace_editor" and len(words) >= 3:
            kind = "explore" if words[1] == "view" else "write"
            actions.append(Action(kind=kind, path=repo_path(words[2]), command=None))
        elif name in SWEAGENT_EXPLORE:
            path = repo_path(words[1]) if name == "open" and len(words) > 1 else None
            actions.append(Action(kind="explore", path=path, command=None))
        elif name == "edit":
            open_file = state.get("open_file")
            path = repo_path(open_file) if open_file and open_file != "n/a" else None
            actions.append(Action(kind="write", path=path, command=None))
        elif name == "create" and len(words) > 1:
            actions.append(Action(kind="write", path=repo_path(words[1]), command=None))
        elif name == "submit":
            actions.append(Action(kind="finish", path=None, command=None))
        else:
            actions.extend(bash_actions(command))
    return actions


def parse_refact(messages: list[dict[str, Any]]) -> list[Action]:
    """Parse Refact message tool calls into shell, explore, and document-write actions."""
    actions: list[Action] = []
    for message in messages:
        for tool_call in message.get("tool_calls") or []:
            name = tool_call["function"]["name"]
            arguments = json.loads(tool_call["function"].get("arguments") or "{}")
            if name == "shell":
                actions.extend(bash_actions(arguments.get("command", "")))
            elif name in REFACT_EXPLORE:
                paths = arguments.get("paths") or arguments.get("path")
                target = repo_path(paths) if isinstance(paths, str) and "," not in paths else None
                actions.append(Action(kind="explore", path=target, command=None))
            elif name in REFACT_WRITE:
                path = arguments.get("path")
                target = repo_path(path) if isinstance(path, str) else None
                actions.append(Action(kind="write", path=target, command=None))
    return actions


def extract_message_calls(message: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    native_calls = message.get("tool_calls") or (message.get("additional_kwargs") or {}).get("tool_calls") or []
    calls = [(call["function"]["name"], json.loads(call["function"].get("arguments") or "{}")) for call in native_calls]
    if calls:
        return calls

    # Ignore system prompts so example tool definitions do not count as executed actions.
    if message.get("role") == "assistant":
        text = message_text(message.get("content"))
    elif "action" in message and "role" not in message:
        text = str(message.get("action") or "")
    else:
        return []
    return parse_text_function_calls(text)


def parse_tool_calls(messages: list[dict[str, Any]]) -> list[Action]:
    """Parse native, LangChain, or text-encoded tool calls across standard message logs."""
    actions: list[Action] = []
    for message in messages:
        if isinstance(message, dict):
            for name, arguments in extract_message_calls(message):
                actions.extend(map_call(name, arguments))
    return actions


def parse_moatless(data: dict[str, Any]) -> list[Action]:
    """Parse Moatless search-tree action steps by their argument class names."""
    actions: list[Action] = []
    for node in data.get("nodes") or []:
        for step in node.get("action_steps") or []:
            action = step.get("action") or {}
            class_name = str(action.get("action_args_class", "")).rsplit(".", 1)[-1]
            kind = MOATLESS_KINDS.get(class_name)
            if kind is not None:
                path = call_path(action) if kind in ("explore", "write") else None
                actions.append(Action(kind=kind, path=path, command=None))
    return actions


def parse_codestory(log: str) -> list[Action]:
    """Parse the winning branch selected by CodeStory's ``PICKING BEST TRAJECTORY`` marker."""
    pick = re.search(r"PICKING BEST TRAJECTORY =+\n<traj>(\d+)</traj>", log)
    if pick is None:
        raise ValueError("no PICKING BEST TRAJECTORY marker")
    blocks = re.findall(r"START OF TRAJECTORY =+\n(.*?)\n=+ END OF TRAJECTORY", log, re.S)
    steps = blocks[int(pick.group(1))].split("## Action Taken:\n")[1:]

    actions: list[Action] = []
    for step in steps:
        tool_match = re.search(r"tool_input_partial: (\w+)\(", step)
        if tool_match is None:
            continue
        name = tool_match.group(1)
        path_match = re.search(r'(?:path|fs_file_path): \\"(.*?)\\"', step)
        path = repo_path(path_match.group(1)) if path_match else None

        if name == "CodeEditorParameters":
            editor_match = re.search(r"command: (\w+)", step)
            kind = "explore" if editor_match is not None and editor_match.group(1) == "View" else "write"
            actions.append(Action(kind=kind, path=path, command=None))
        elif name == "OpenFile":
            actions.append(Action(kind="explore", path=path, command=None))
        elif name in {"ListFiles", "SearchFileContentWithRegex"}:
            actions.append(Action(kind="explore", path=None, command=None))
        elif name == "TerminalCommand":
            command_match = re.search(r'command: \\"(.*?)\\" \}', step, re.S)
            if command_match is None:
                raise ValueError(f"terminal step with no command: {step[:200]}")
            command = command_match.group(1).replace('\\\\"', '"')
            actions.extend(bash_actions(command))
        elif name == "AttemptCompletion":
            actions.append(Action(kind="finish", path=None, command=None))
        else:
            raise ValueError(f"unknown CodeStory tool {name}")
    return actions


def parse_python_dict_literal(text: str) -> dict[str, Any]:
    try:
        value = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}


def parse_tools_claude_text(text: str) -> list[tuple[str, dict[str, Any]]]:
    return [
        (invoke.group(1), dict(re.findall(PREFIXED_PARAMETER, invoke.group(2), re.S)))
        for invoke in re.finditer(PREFIXED_INVOKE, text, re.S)
    ]


def parse_joycode_text(text: str) -> list[tuple[str, dict[str, Any]]]:
    pattern = r"TOOL CALL \[(\w+)\]:\n(?:[^\n]*\n)*?\s*Tool Input: ([^\n]*)"
    return [(match.group(1), parse_python_dict_literal(match.group(2))) for match in re.finditer(pattern, text)]


def parse_qodo_text(text: str) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for match in re.finditer(r"^- Used tool: (\w+)\n((?:  \S[^\n]*\n)*)", text, re.M):
        arguments = dict(re.findall(r"^  (\w+): (.*)$", match.group(2), re.M))
        calls.append((match.group(1), arguments))
    return calls


def parse_augment_text(text: str) -> list[tuple[str, dict[str, Any]]]:
    clean = ANSI_ESCAPE.sub("", text)
    calls: list[tuple[str, dict[str, Any]]] = []
    pattern = r"calling tool '(\w+)' with input:\n(.*?)(?=\n\s*tool '\w+' output|\Z)"
    for match in re.finditer(pattern, clean, re.S):
        fields = [field.strip() for field in re.split(r"\n\s*-------(?:\n|$)", match.group(2).rstrip())]
        calls.append((match.group(1), dict(zip(fields[0::2], fields[1::2], strict=False))))
    return calls


def parse_artemis_text(text: str) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"New message \([^)]*\):\s*\n(?=\{)", text):
        try:
            message, _ = decoder.raw_decode(text, match.end())
        except json.JSONDecodeError:
            continue
        for call in message.get("toolCalls") or []:
            calls.append((call["name"], call.get("args") or {}))
    return calls


def parse_lingxi_text(text: str) -> list[tuple[str, dict[str, Any]]]:
    pattern = r"### 🎯 Action\n(\w+)\((\{.*?\})\)\s*$"
    return [
        (match.group(1), parse_python_dict_literal(match.group(2))) for match in re.finditer(pattern, text, re.S | re.M)
    ]


def parse_harness_ai_text(text: str) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[Result: (\w+)\]\n", text):
        if not text.startswith("{", match.end()):
            # Non-JSON results report failed tool calls, which every other parser skips.
            continue
        try:
            result, _ = decoder.raw_decode(text, match.end())
        except json.JSONDecodeError:
            # Multi-line search patterns are printed with raw newlines, breaking JSON decoding.
            window = text[match.end() : match.end() + HARNESS_AI_SCAN_WINDOW]
            echoed = re.search(r'"(?:file_path|path|command)": "([^"\n]+)"', window)
            result = {"file_path": echoed.group(1)} if echoed else {}
        calls.append((match.group(1), result if isinstance(result, dict) else {}))
    return calls


def parse_devlo_text(text: str) -> list[tuple[str, dict[str, Any]]]:
    pattern = (
        r"Here's the result of running `cat -n` on (\S+?):"
        r"|The file (\S+) has been edited"
        r"|File created successfully at: (\S+)"
    )
    calls: list[tuple[str, dict[str, Any]]] = []
    for match in re.finditer(pattern, text):
        viewed, edited, created = match.groups()
        if viewed:
            calls.append(("read_file", {"path": viewed}))
        else:
            calls.append(("write_file", {"path": edited or created}))
    return calls


TextLogParser = Callable[[str], list[tuple[str, dict[str, Any]]]]
TEXT_LOG_PARSERS: tuple[tuple[str, TextLogParser], ...] = (
    ("tools_claude", parse_tools_claude_text),
    ("joycode", parse_joycode_text),
    ("qodo", parse_qodo_text),
    ("augment", parse_augment_text),
    ("artemis", parse_artemis_text),
    ("lingxi", parse_lingxi_text),
    ("harness_ai", parse_harness_ai_text),
    ("devlo", parse_devlo_text),
    ("r2eagent", parse_text_function_calls),
)


def text_calls(submission: str, text: str) -> list[tuple[str, dict[str, Any]]]:
    """Extract tool calls from a plain-text harness log matched by ``submission`` name."""
    lowered = submission.lower()
    for token, parser in TEXT_LOG_PARSERS:
        if token in lowered:
            return parser(text)
    raise ValueError(f"no parser for the trajectory format of {submission}")
