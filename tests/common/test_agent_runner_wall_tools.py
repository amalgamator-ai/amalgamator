"""Wall-time tool set: gating, edit primitives and compact check summaries."""

from __future__ import annotations

import json

from common.agent_runner import (
    ToolSchema,
    _dedup_tool_result,
    _execute_tool,
    _filter_tools,
)


def _names(tools: list[ToolSchema]) -> set[str]:
    return {t["function"]["name"] for t in tools}


def test_wall_tools_only_offered_when_enabled() -> None:
    control = _filter_tools(["Read", "Write", "Bash"])
    assert _names(control) == {"read_file", "write_file", "bash"}
    assert "commands" not in json.dumps(control)

    wall = _filter_tools(["Read", "Write", "Bash"], wall_optimizations=True)
    assert {"apply_patch", "edit_file", "batch", "run_checks"} <= _names(wall)


def test_execute_tool_rejects_wall_tool_when_disabled(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("hello\n")
    result = _execute_tool(
        "edit_file",
        {"path": "a.txt", "old_string": "hello", "new_string": "bye"},
        str(tmp_path),
    )
    assert "unknown tool" in result
    assert (tmp_path / "a.txt").read_text() == "hello\n"


def test_edit_file_replaces_single_occurrence(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("one two three\n")
    result = _execute_tool(
        "edit_file",
        {"path": "a.txt", "old_string": "two", "new_string": "2"},
        str(tmp_path),
        wall_optimizations=True,
    )
    assert "replaced 1 occurrence" in result
    assert (tmp_path / "a.txt").read_text() == "one 2 three\n"


def test_edit_file_rejects_ambiguous_and_missing_text(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("x x\n")
    ambiguous = _execute_tool(
        "edit_file",
        {"path": "a.txt", "old_string": "x", "new_string": "y"},
        str(tmp_path),
        wall_optimizations=True,
    )
    assert "appears 2 times" in ambiguous
    missing = _execute_tool(
        "edit_file",
        {"path": "a.txt", "old_string": "zzz", "new_string": "y"},
        str(tmp_path),
        wall_optimizations=True,
    )
    assert "not found" in missing
    assert (tmp_path / "a.txt").read_text() == "x x\n"


def test_apply_patch_applies_unified_diff(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("one\ntwo\n")
    patch = "--- a/a.txt\n" "+++ b/a.txt\n" "@@ -1,2 +1,2 @@\n" " one\n" "-two\n" "+2\n"
    result = _execute_tool(
        "apply_patch", {"patch": patch}, str(tmp_path), wall_optimizations=True
    )
    assert "applied" in result.lower()
    assert (tmp_path / "a.txt").read_text() == "one\n2\n"


def test_apply_patch_reports_failure_without_touching_tree(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("one\n")
    result = _execute_tool(
        "apply_patch",
        {"patch": "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-nope\n+nope2\n"},
        str(tmp_path),
        wall_optimizations=True,
    )
    assert "did not apply" in result
    assert (tmp_path / "a.txt").read_text() == "one\n"


def test_batch_runs_actions_and_rejects_nesting(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("one\n")
    result = _execute_tool(
        "batch",
        {
            "actions": [
                {"tool": "read_file", "args": {"path": "a.txt"}},
                {"tool": "batch", "args": {"actions": []}},
            ]
        },
        str(tmp_path),
        wall_optimizations=True,
    )
    assert "one" in result
    assert "unknown tool 'batch'" in result


def test_run_checks_returns_compact_summary_and_log_path(tmp_path) -> None:
    result = _execute_tool(
        "run_checks",
        {"commands": ["echo hello", "false"], "label": "unit"},
        str(tmp_path),
        wall_optimizations=True,
    )
    assert "exit 0" in result
    assert "exit 1" in result
    assert "full log:" in result


def test_dedup_collapses_identical_results_only() -> None:
    cache: dict[str, str] = {}
    payload = "x" * 500
    assert _dedup_tool_result(cache, "bash:{}", payload) == payload
    collapsed = _dedup_tool_result(cache, "bash:{}", payload)
    assert collapsed.startswith("[unchanged since your previous identical call")
    assert _dedup_tool_result(cache, "bash:{}", "different") == "different"
    assert _dedup_tool_result(cache, "read:{}", "short") == "short"


def test_batch_respects_the_session_allowlist(tmp_path) -> None:
    """A read-only allowlist must not gain write/shell access via batch."""
    from common.agent_runner import _tool_batch

    actions = [
        {"tool": "write_file", "args": {"path": "x.txt", "content": "no"}},
        {"tool": "bash", "args": {"command": "echo hi"}},
        {"tool": "read_file", "args": {"path": "x.txt"}},
    ]
    out = _tool_batch(actions, str(tmp_path), allowed_names={"read_file"})
    assert "unknown tool 'write_file'" in out
    assert "unknown tool 'bash'" in out
    assert "unknown tool 'read_file'" not in out
    assert not (tmp_path / "x.txt").exists()


def test_filter_tools_does_not_widen_a_read_only_allowlist() -> None:
    """Wall tools extend an allowlisted capability, never grant a new one."""
    from common.agent_runner import _filter_tools

    tools = _filter_tools(["Read"], wall_optimizations=True)
    names = {t["function"]["name"] for t in tools}
    assert "read_file" in names
    assert "write_file" not in names
    assert "apply_patch" not in names
    assert "edit_file" not in names
    assert "bash" not in names
    assert "run_checks" not in names
    assert "batch" not in names

    # With write+shell allowlisted, the wall tools appear.
    tools = _filter_tools(["Read", "Write", "Bash"], wall_optimizations=True)
    names = {t["function"]["name"] for t in tools}
    assert {"apply_patch", "edit_file", "run_checks", "batch"} <= names


def test_edit_file_handles_cRLF_files(tmp_path) -> None:
    """read_file normalizes CRLF; edit_file must still match the CRLF bytes."""
    from common.agent_runner import _tool_edit_file

    target = tmp_path / "win.c"
    target.write_bytes(b"int a = 1;\r\nint b = 2;\r\n")
    out = _tool_edit_file("win.c", "int b = 2;\n", "int b = 3;\n", str(tmp_path))
    assert out.startswith("Edited")
    assert target.read_bytes() == b"int a = 1;\r\nint b = 3;\r\n"


def test_run_checks_timeout_reports_partial_output(tmp_path) -> None:
    from common.agent_runner import _tool_run_checks

    out = _tool_run_checks(
        ["echo partial; sleep 30"],
        str(tmp_path),
        timeout=2,
    )
    assert "timed out after 2s" in out
    assert "partial" in out
