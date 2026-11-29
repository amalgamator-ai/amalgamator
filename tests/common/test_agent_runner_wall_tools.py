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


def test_test_command_cache_recognises_configured_commands() -> None:
    from common.agent_runner import _cacheable_test_command

    cmds = ["make check", "export PATH=/opt/tcl/bin:$PATH\n./runtest --single unit/x"]
    assert _cacheable_test_command("make check", cmds)
    assert _cacheable_test_command("cd repo && make  check", cmds)
    assert _cacheable_test_command(
        "export PATH=/opt/tcl/bin:$PATH; ./runtest --single unit/x", cmds
    )
    assert not _cacheable_test_command("make", cmds)
    assert not _cacheable_test_command("make check", None)


def test_tracked_fingerprint_ignores_build_output(tmp_path) -> None:
    import subprocess

    from common.agent_runner import _tracked_fingerprint

    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "a.c").write_text("one\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
    first = _tracked_fingerprint(str(repo))
    assert first
    (repo / "build.o").write_text("binary\n")  # untracked build output
    assert _tracked_fingerprint(str(repo)) == first
    (repo / "a.c").write_text("two\n")  # tracked source edit
    assert _tracked_fingerprint(str(repo)) != first
