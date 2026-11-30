import json

import pytest

from process import (
    Action,
    bash_actions,
    classify_command,
    covers_patch,
    parse,
    parse_codestory,
    parse_lbi,
    parse_mini,
    parse_openhands,
    parse_refact,
    parse_sweagent,
    parse_tool_calls,
    process_features,
)


def call(name: str, **arguments: str) -> dict:
    return {"function": {"name": name, "arguments": json.dumps(arguments)}}


def test_classify_command_strips_cd_and_environment_variables():
    assert classify_command("cd /workspace/django__django__3.0 && python reproduce.py") == "script"
    assert classify_command("PYTHONPATH=. pytest tests/test_a.py -x") == "test"
    assert classify_command("python -m pytest tests") == "test"
    assert classify_command("./tests/runtests.py basic") == "test"
    assert classify_command("python -c 'import django'") == "script"
    assert classify_command("grep -rn 'def f' .") == "explore"
    assert classify_command("pip install -e .") == "env"
    assert classify_command("mkdir -p build") == "other"


def test_parse_openhands_reads_tool_calls_in_order():
    messages = [
        {"role": "system", "content": "..."},
        {
            "role": "assistant",
            "tool_calls": [call("str_replace_editor", command="view", path="/workspace/astropy__astropy__4.3/a.py")],
        },
        {"role": "tool", "content": "..."},
        {
            "role": "assistant",
            "tool_calls": [
                call("str_replace_editor", command="str_replace", path="/workspace/astropy__astropy__4.3/a.py"),
                call("execute_bash", command="python3 /workspace/reproduce.py"),
            ],
        },
    ]
    assert parse_openhands(messages) == [
        Action("explore", "a.py", None),
        Action("write", "a.py", None),
        Action("script", None, "python3 /workspace/reproduce.py"),
    ]


def test_parse_openhands_fails_on_an_unknown_tool():
    with pytest.raises(ValueError):
        parse_openhands([{"role": "assistant", "tool_calls": [call("browse", url="x")]}])


def test_parse_lbi_reads_tags_in_order():
    messages = [
        "Let's look.\n<execute_ipython>\nopen_file('/workspace/django__django__3.0/a.py')\n</execute_ipython>",
        "<file_edit path=/workspace/django__django__3.0/a.py>\nx = 1\n</file_edit>\n<execute_bash>\npython3 reproduce.py\n</execute_bash>",
        "<execute_ipython>\nimport sys\nprint(sys.path)\n</execute_ipython>",
        "Done.\n<finish></finish>",
    ]
    assert parse_lbi(messages) == [
        Action("explore", None, None),
        Action("write", "a.py", None),
        Action("script", None, "python3 reproduce.py"),
        Action("script", None, None),
        Action("finish", None, None),
    ]


CODESTORY = """=================================== START OF TRAJECTORY ===================================
MCTS Tree
└── [-] Node () (ex: 1, re: 0)
    └── [85] Node (str_replace_editor::create) (ex: 1, re: 85)
## Action Taken:
"Errored when getting action"
## Action Taken:
"Tool(ActionToolInputPartial { tool_use_id: \\"t1\\", tool_input_partial: OpenFile(OpenFileRequestPartial { fs_file_path: \\"/tmp/tmpab12/pkg/a.py\\" }) })"
=================================== END OF TRAJECTORY ===================================
=================================== START OF TRAJECTORY ===================================
MCTS Tree
## Action Taken:
"Errored when getting action"
## Action Taken:
"Tool(ActionToolInputPartial { tool_use_id: \\"t2\\", tool_input_partial: CodeEditorParameters(CodeEditorParameters { command: StrReplace, path: \\"/tmp/tmpcd34/pkg/a.py\\", file_text: None }) })"
## Action Taken:
"Errored(\\"failed to use any tool\\")"
## Action Taken:
"Tool(ActionToolInputPartial { tool_use_id: \\"t3\\", tool_input_partial: TerminalCommand(TerminalInputPartial { command: \\"python reproduce_error.py\\" }) })"
## Action Taken:
"Tool(ActionToolInputPartial { tool_use_id: \\"t4\\", tool_input_partial: AttemptCompletion(AttemptCompletionClientRequest { result: \\"done\\" }) })"
=================================== END OF TRAJECTORY ===================================
=================================== PICKING BEST TRAJECTORY ===================================
<traj>1</traj>
=================================== END ITERATION ===================================
"""


def test_parse_codestory_reads_the_picked_trajectory_and_skips_steps_with_no_tool_call():
    assert parse_codestory(CODESTORY) == [
        Action("write", "pkg/a.py", None),
        Action("script", None, "python reproduce_error.py"),
        Action("finish", None, None),
    ]


def test_parse_codestory_fails_without_a_pick():
    with pytest.raises(ValueError):
        parse_codestory(CODESTORY.replace("<traj>1</traj>", ""))


def test_process_features_count_cycles_rewrites_and_repeats():
    actions = [
        Action("explore", None, None),
        Action("explore", None, None),
        Action("write", "a.py", None),
        Action("write", "b.py", None),
        Action("script", None, "python reproduce.py"),
        Action("write", "a.py", None),
        Action("test", None, "pytest tests"),
        Action("test", None, "pytest tests"),
        Action("env", None, "pip install -e ."),
        Action("finish", None, None),
    ]
    features = process_features(actions)
    assert features["steps"] == 9
    assert features["explore_steps"] == 2
    assert (features["writes"], features["files_written"], features["max_writes_per_file"]) == (3, 2, 2)
    assert (features["runs"], features["test_runs"], features["script_runs"], features["env_runs"]) == (3, 2, 1, 1)
    assert features["edit_run_cycles"] == 2
    assert features["rewrites_after_run"] == 1
    assert features["repeated_actions"] == 2
    assert features["first_write_fraction"] == pytest.approx(2 / 9)


def test_process_features_of_a_trajectory_with_no_write():
    features = process_features([Action("explore", None, None), Action("finish", None, None)])
    assert features["first_write_fraction"] == 1.0
    assert features["writes"] == 0


def test_parse_lbi_reads_a_quoted_path_with_a_line_range():
    message = '<file_edit path="/workspace/astropy__astropy__4.3/astropy/modeling/separable.py" start=244 end=245>\nx\n</file_edit>'
    assert parse_lbi([message]) == [Action("write", "astropy/modeling/separable.py", None)]


def test_a_macos_temp_checkout_is_stripped_from_a_codestory_path():
    log = CODESTORY.replace("/tmp/tmpcd34/", "/var/folders/k6/rgrn06l15c529nn9t2j08g6c0000gn/T/tmpzt1mf9nb/")
    assert parse_codestory(log)[0] == Action("write", "pkg/a.py", None)


def test_a_multi_line_command_takes_its_strongest_kind():
    assert classify_command("cd /workspace/django__django__3.0\npython reproduce.py") == "script"
    assert classify_command("cd tests && ./runtests.py basic; ls") == "test"
    assert classify_command("cd /workspace") == "other"


def test_testbed_and_dot_slash_roots_are_stripped():
    messages = [
        "<file_edit path=/testbed/django/a.py>\nx\n</file_edit>",
        "<file_edit path=./django/b.py>\nx\n</file_edit>",
    ]
    assert [action.path for action in parse_lbi(messages)] == ["django/a.py", "django/b.py"]


def test_covers_patch_checks_every_tracked_file_is_written():
    patch = "diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-x\n+y\n"
    created = "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+z\n"
    assert covers_patch(patch + created, [Action("write", "pkg/a.py", None)])
    assert not covers_patch(patch, [Action("write", "reproduce.py", None)])
    assert covers_patch("\n", [])


def test_bash_writes_are_writes_with_their_target_path():
    command = "sed -i 's/a/b/' /testbed/pkg/a.py"
    assert bash_actions(command) == [Action("write", "pkg/a.py", command)]
    heredoc = "cat <<'EOF' > /testbed/pkg/a.py\nx = 1\nEOF"
    assert [action.path for action in bash_actions(heredoc)] == ["pkg/a.py"]
    assert [action.path for action in bash_actions("echo x | tee pkg/b.py")] == ["pkg/b.py"]
    assert classify_command("python t.py > out.txt") == "script"
    assert classify_command("ls 2>&1 | head") == "explore"
    assert classify_command("echo hi > /dev/null") == "other"
    assert classify_command("grep -rn 'x' . 2>/dev/null") == "explore"


def test_parse_mini_reads_bash_blocks_and_its_submit_sentinel():
    messages = [
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "content": "Look first.\n```bash\ngrep -rn 'def f' /testbed\n```"},
        {"role": "assistant", "content": "Plan:\n```\nnot a command\n```\n```bash\nsed -i 's/1/2/' /testbed/a.py\n```"},
        {"role": "assistant", "content": "```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A\n```"},
    ]
    assert [action.kind for action in parse_mini(messages)] == ["explore", "write", "finish"]


def test_parse_sweagent_reads_both_command_sets():
    steps = [
        {"action": "open astropy/io/a.py", "state": '{"open_file": "/astropy__astropy/astropy/io/a.py"}'},
        {"action": "edit 1:1\nx = 2\nend_of_edit", "state": {"open_file": "/testbed/astropy/io/a.py"}},
        {"action": "str_replace_editor view /testbed/b.py", "state": {}},
        {"action": "str_replace_editor str_replace /testbed/b.py --old_str x --new_str y", "state": {}},
        {"action": "python reproduce.py", "state": {}},
        {"action": "submit", "state": {}},
    ]
    actions = parse_sweagent({"trajectory": steps})
    assert [action.kind for action in actions] == ["explore", "write", "explore", "write", "script", "finish"]
    assert actions[1].path == "astropy/io/a.py" and actions[3].path == "b.py"


def test_parse_refact_maps_its_tools():
    messages = [
        {"role": "assistant", "tool_calls": [call("cat", paths="/testbed/a.py"), call("search_pattern", pattern="x")]},
        {
            "role": "assistant",
            "tool_calls": [call("update_textdoc", path="/testbed/a.py", old_str="x", replacement="y")],
        },
        {
            "role": "assistant",
            "tool_calls": [call("shell", command="python -m pytest tests"), call("compress_session")],
        },
    ]
    actions = parse_refact(messages)
    assert [action.kind for action in actions] == ["explore", "explore", "write", "test"]
    assert actions[2].path == "a.py"


def test_parse_openhands_skips_think_and_reads_finish():
    messages = [{"role": "assistant", "tool_calls": [call("think", thought="hm"), call("finish", message="done")]}]
    assert parse_openhands(messages) == [Action("finish", None, None)]


def test_edits_through_apply_patch_and_python_scripts_are_writes():
    patch = "apply_patch <<'PATCH'\n*** Begin Patch\n*** Update File: lib/a.py\n@@\n-x\n+y\n*** End Patch\nPATCH"
    assert [action.path for action in bash_actions(patch)] == ["lib/a.py"]
    script = 'python - <<\'PY\'\nfrom pathlib import Path\nPath("pkg/a.py").write_text("x")\nPY'
    assert bash_actions(script) == [Action("write", "pkg/a.py", script)]
    assert classify_command("python - <<'PY'\nprint(1)\nPY") == "script"
    quoted = 'sed -i "s/a; b/c/" pkg/a.py && grep -E "x > y" pkg/b.py'
    assert [action.path for action in bash_actions(quoted)] == ["pkg/a.py"]


def test_repo_path_strips_the_sweagent_repo_root():
    assert parse_sweagent({"trajectory": [{"action": "open /astropy__astropy/astropy/io/a.py", "state": {}}]})[
        0
    ].path == ("astropy/io/a.py")


def test_parse_mini_reads_bash_code_tags_and_bash_tool_calls():
    messages = [
        {"role": "assistant", "content": "Look.\n<bash_code>grep -rn x /testbed</bash_code>"},
        {"role": "assistant", "content": "", "tool_calls": [call("bash", command="sed -i 's/1/2/' /testbed/a.py")]},
    ]
    assert [(action.kind, action.path) for action in parse_mini(messages)] == [("explore", None), ("write", "a.py")]


def test_parse_openhands_reads_text_function_calls():
    content = (
        "Now edit.\n<function=str_replace_editor>\n<parameter=command>str_replace</parameter>\n"
        "<parameter=path>/testbed/a.py</parameter>\n</function>"
    )
    messages = [{"role": "assistant", "content": content}]
    assert parse_openhands(messages) == [Action("write", "a.py", None)]


def test_a_command_that_writes_then_runs_keeps_both():
    command = "cat > /testbed/t.py << 'EOF'\nprint(1)\nEOF\npython /testbed/t.py"
    assert [(action.kind, action.path) for action in bash_actions(command)] == [("write", "t.py"), ("script", None)]


def test_covers_patch_sets_aside_the_environment_files():
    patch = (
        "diff --git a/tox.ini b/tox.ini\n--- a/tox.ini\n+++ b/tox.ini\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-a\n+b\n"
    )
    assert covers_patch(patch, [Action("write", "pkg/a.py", None)])


def test_parse_tool_calls_reads_each_shape_and_maps_tool_names():
    messages = [
        {"role": "system", "content": "<function=example_function_name>\n<parameter=x>1</parameter>\n</function>"},
        {
            "role": "assistant",
            "tool_calls": [call("str_replace_based_edit_tool", command="view", path="/testbed/a.py")],
        },
        {
            "role": "assistant",
            "additional_kwargs": {"tool_calls": [call("bash", command="sed -i 's/1/2/' /testbed/a.py")]},
        },
        {
            "role": "assistant",
            "content": "<function=execute_bash>\n<parameter=cmd>pytest tests</parameter>\n</function>",
        },
        {"step_idx": 3, "action": "<function=search>\n<parameter=search_term>x</parameter>\n</function>"},
        {"role": "assistant", "tool_calls": [call("finish")]},
    ]
    assert [(action.kind, action.path) for action in parse_tool_calls(messages)] == [
        ("explore", "a.py"),
        ("write", "a.py"),
        ("test", None),
        ("explore", None),
        ("finish", None),
    ]


def test_parse_tool_calls_fails_on_an_unknown_tool():
    with pytest.raises(ValueError):
        parse_tool_calls([{"role": "assistant", "tool_calls": [call("teleport")]}])


def test_parse_fails_on_an_unknown_format_and_on_an_empty_sequence():
    with pytest.raises(ValueError):
        parse("20990101_unknown_agent", "[]")
    with pytest.raises(ValueError):
        parse("20250710_bloop", '[{"role": "assistant", "content": "no calls"}]')


def test_parse_picks_the_mini_or_sweagent_parser_by_the_file_shape():
    sweagent_shaped = json.dumps({"trajectory": [{"action": "submit", "state": {}}]})
    assert parse("20250720_mini-v0.0.0-claude", sweagent_shaped) == [Action("finish", None, None)]
    mini_shaped = json.dumps({"messages": [{"role": "assistant", "content": "```bash\nls\n```"}]})
    assert [action.kind for action in parse("20251215_livesweagent_claude", mini_shaped)] == ["explore"]


def kinds_and_paths(actions: list[Action]) -> list[tuple[str, str | None]]:
    return [(action.kind, action.path) for action in actions]


def test_text_formats_read_their_calls():
    claude = (
        '<function_calls>\n<invoke name="str_replace_based_edit_tool">\n<parameter name="command">str_replace</parameter>\n'
        '<parameter name="path">/testbed/a.py</parameter>\n</invoke>\n</function_calls>\n'
        '<function_calls>\n<invoke name="bash">\n<parameter name="command">pytest tests</parameter>\n</invoke>\n</function_calls>'
    )
    assert kinds_and_paths(parse("20250522_tools_claude-4-opus", claude)) == [("write", "a.py"), ("test", None)]
    joycode = "TOOL CALL [bash]:\n  Tool Call ID: x\n  Tool Input: {'command': 'grep -rn x /testbed'}\n\nTOOL CALL [complete]:\n  Tool Input: {}\n"
    assert kinds_and_paths(parse("20250915_JoyCode", joycode)) == [("explore", None), ("finish", None)]
    qodo = "- Used tool: edit_file\n  path: /testbed/a.py\n  edits: x\n\n  ✓ Success\n\n- Used tool: run_command\n  command: python -m pytest t\n"
    assert kinds_and_paths(parse("20250715_qodo_command", qodo)) == [("write", "a.py"), ("test", None)]
    augment = (
        "    \x1b[92m calling tool 'str_replace_editor' with input:\x1b[0m\n    command\n    -------\n    view\n    -------\n"
        "    path\n    -------\n    /testbed/a.py\n    -------\n    \x1b[92m tool 'str_replace_editor' output(duration: 0m 0.0s):\x1b[0m\n"
        "    \x1b[92m calling tool 'bash' with input:\x1b[0m\n    command\n    -------\n    sed -i 's/1/2/' /testbed/a.py\n    -------\n"
    )
    assert kinds_and_paths(parse("20250610_augment_agent_v1", augment)) == [("explore", "a.py"), ("write", "a.py")]
    artemis = '| New message (1):\n{\n  "role": "assistant",\n  "toolCalls": [{"taskId": "t", "name": "CodeEdit", "args": {"filePath": "/testbed/a.py"}}]\n}\n'
    assert kinds_and_paths(parse("20250924_artemis_agent_v2", artemis)) == [("write", "a.py")]
    lingxi = "### 🎯 Action\nview_file_content({'file_name': 'astropy/a.py'})\n\n### 🎯 Action\nbash({'command': 'python t.py'})\n"
    assert kinds_and_paths(parse("20250720_Lingxi-v1.5_claude", lingxi)) == [
        ("explore", "astropy/a.py"),
        ("script", None),
    ]
    harness = '[Result: read_file]\n{\n  "file_path": "/tmp/swebench_workdir/astropy__astropy-1/a.py"\n}\n[Result: write_file]\n{\n  "file_path": "/tmp/swebench_workdir/astropy__astropy-1/a.py"\n}\n'
    assert kinds_and_paths(parse("20250731_harness_ai", harness)) == [("explore", "a.py"), ("write", "a.py")]
    devlo = "TOOL RESPONSE\n*****\nHere's the result of running `cat -n` on ./pkg/a.py:\n1\nTOOL RESPONSE\n*****\nThe file ./pkg/a.py has been edited.\n"
    assert kinds_and_paths(parse("20250519_devlo", devlo)) == [("explore", "pkg/a.py"), ("write", "pkg/a.py")]
    r2e = "Action:\n\n<function=file_editor>\n  <parameter=command>create</parameter>\n  <parameter=path>/testbed/a.py</parameter>\n</function>"
    assert kinds_and_paths(parse("20250629_deepswerl_r2eagent", r2e)) == [("write", "a.py")]


def test_parse_moatless_maps_its_action_classes():
    node = {
        "action_steps": [
            {"action": {"action_args_class": "moatless.actions.read_file.ReadFileArgs", "file_path": "a.py"}},
            {"action": {"action_args_class": "moatless.actions.string_replace.StringReplaceArgs", "path": "a.py"}},
            {"action": {"action_args_class": "moatless.actions.run_tests.RunTestsArgs", "test_files": ["t.py"]}},
            {"action": {"action_args_class": "moatless.actions.verified_finish.VerifiedFinishArgs"}},
        ]
    }
    trajectory = json.dumps({"nodes": [node]})
    assert kinds_and_paths(parse("20250611_moatless_claude-4-sonnet", trajectory)) == [
        ("explore", "a.py"),
        ("write", "a.py"),
        ("test", None),
        ("finish", None),
    ]


def test_agentless_has_no_process_features_by_design():
    with pytest.raises(ValueError, match="agentless"):
        parse("20241028_agentless-1.5_gpt4o", "### Localize to Suspicious Files")


def test_a_bash_c_wrapper_is_classified_by_its_inner_command():
    command = "docker exec 211f /bin/bash -l -c \"sed -i 's/1/2/' /testbed/pkg/a.py\""
    assert kinds_and_paths(bash_actions(command)) == [("write", "pkg/a.py")]


def test_prefixed_invoke_tags_and_one_line_joycode_inputs():
    prefix = "an" + "tml:"
    claude = (
        f'<{prefix}invoke name="bash">\n<{prefix}parameter name="command">pytest t</{prefix}parameter>\n'
        f"</{prefix}invoke>"
    )
    assert kinds_and_paths(parse("20250522_tools_claude-4-opus", claude)) == [("test", None)]
    joycode = "TOOL CALL [bash]:\n  Tool Input: {'command': 'cat > /testbed/a.py << \\'EOF\\'\\nx\\nEOF'}\n  Tool Result: ok\n"
    assert kinds_and_paths(parse("20250915_JoyCode", joycode)) == [("write", "a.py")]


def test_harness_ai_reads_a_path_from_an_undecodable_result_and_skips_a_failed_call():
    harness = (
        '[Result: replace_in_file]\n{\n  "success": true,\n  "file_path": "/tmp/swebench_workdir/x__x-1/pkg/a.py",\n'
        '  "search_pattern": "line one\nline two"\n}\n[Result: replace_in_file]\nText \'x\' not found in /tmp/a.py\n'
    )
    assert kinds_and_paths(parse("20250731_harness_ai", harness)) == [("write", "pkg/a.py")]


def test_a_text_format_skips_a_tool_the_harness_rejects():
    r2e = (
        "<function=execute_bbash>\n<parameter=cmd>ls</parameter>\n</function>"
        "<function=execute_bash>\n<parameter=cmd>ls</parameter>\n</function>"
    )
    assert kinds_and_paths(parse("20250629_deepswerl_r2eagent", r2e)) == [("explore", None)]
