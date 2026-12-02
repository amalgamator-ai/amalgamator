"""The bash tool must return when a background child keeps the pipes open."""

from __future__ import annotations

from common.agent_runner import _tool_bash


def test_timeout_returns_when_background_child_holds_pipes(tmp_path) -> None:
    # A backgrounded child inherits stdout/stderr. Without a process-group
    # kill the call would block on the pipes long after the timeout.
    start = __import__("time").monotonic()
    result = _tool_bash("sleep 60 & echo started; sleep 60", str(tmp_path), timeout=1)
    elapsed = __import__("time").monotonic() - start
    assert "timed out after 1s" in result
    assert elapsed < 20


def test_output_and_exit_code_are_reported(tmp_path) -> None:
    assert _tool_bash("echo hi", str(tmp_path)).strip() == "hi"
    failed = _tool_bash("echo bad >&2; exit 3", str(tmp_path))
    assert "bad" in failed
    assert "[exit code: 3]" in failed
