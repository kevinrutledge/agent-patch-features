import json

import pytest

from process import (
    Action,
    classify_command,
    covers_patch,
    parse_codestory,
    parse_lbi,
    parse_openhands,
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
