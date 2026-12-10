# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from auto_bug_fix.run_bug_fix import (
    PipelineEscalation,
    PipelineState,
    PipelineStop,
    _apply_cherry_pick,
    _clean_untracked_fix_paths,
    _phase_4_can_reuse,
    _repair_touched_paths,
    _run_pipeline_phases,
    _super_fast_complete,
    _try_super_fast_resolution,
    cherry_pick_and_resolve,
)
from auto_bug_fix.super_fast.runner import FileOutcome, SuperFastRun
from auto_bug_fix.tracker import Tracker


def _tracker(tmp_path) -> Tracker:
    return Tracker(
        issue_id="CVE-2026-0001",
        config_dict={},
        model="test-model",
        output_dir=str(tmp_path / "run"),
    )


def _fast_run(*, ok: bool) -> SuperFastRun:
    files = [
        FileOutcome(
            "f.c",
            "resolved" if ok else "failed",
            conflicts=1,
            error="" if ok else "context mismatch",
        )
    ]
    return SuperFastRun(
        repo="/tmp/repo",
        model="test-model",
        dry_run=False,
        files=files,
    )


def _gates(tracker: Tracker) -> dict[str, str]:
    gates: dict[str, str] = {}
    for phase in tracker.phases:
        gates.update(phase.gate_decisions)
    return gates


def _patch_fast_success(mocker):
    return mocker.patch(
        "auto_bug_fix.super_fast.runner.resolve_repository",
        return_value=_fast_run(ok=True),
    )


def _patch_fast_repo(mocker):
    mocker.patch("auto_bug_fix.super_fast.runner.unmerged_paths", return_value=[])
    return mocker.patch(
        "auto_bug_fix.run_bug_fix._commit_port_resolution", return_value=True
    )


def _call_fast(config, claude_cfg, state, tracker):
    with tracker.phase("Phase 2+3a — Cherry-pick and resolve"):
        return _try_super_fast_resolution(
            config,
            claude_cfg,
            state,
            tracker,
            "fixsha",
            "main commit",
            [],
            "basesha",
        )


def test_super_fast_falls_back_when_fast_resolution_fails(
    tmp_path, bug_cfg, claude_cfg, mocker
):
    config = replace(bug_cfg, super_fast=True)
    state = PipelineState()
    tracker = _tracker(tmp_path)
    mocker.patch(
        "auto_bug_fix.super_fast.runner.resolve_repository",
        return_value=_fast_run(ok=False),
    )

    accepted = _call_fast(config, claude_cfg, state, tracker)

    assert not accepted
    assert any("fallback" in item.content for item in state.dossier.items)
    assert _gates(tracker)["super_fast_resolution"] == "fallback"
    assert _gates(tracker)["resolution_mode"] == "super_fast_fallback"


def test_super_fast_falls_back_when_repair_fails(tmp_path, bug_cfg, claude_cfg, mocker):
    config = replace(
        bug_cfg,
        super_fast=True,
        build_command="make",
        test_command="make test",
    )
    state = PipelineState()
    state.verify_failures = [{"phase": "earlier", "build_output": "keep me"}]
    tracker = _tracker(tmp_path)
    _patch_fast_success(mocker)
    _patch_fast_repo(mocker)
    mocker.patch("auto_bug_fix.run_bug_fix._compute_fix_diff", return_value="diff")
    mocker.patch(
        "auto_bug_fix.run_bug_fix.phase_4a_build_recovery",
        side_effect=PipelineEscalation("build failed"),
    )

    accepted = _call_fast(config, claude_cfg, state, tracker)

    assert not accepted
    assert state.verify_failures == [{"phase": "earlier", "build_output": "keep me"}]
    assert _gates(tracker)["super_fast_repair"] == "failed"
    assert _gates(tracker)["super_fast_resolution"] == "fallback_repair"
    assert _gates(tracker)["resolution_mode"] == "super_fast_fallback"
    assert any(item.label == "Super-fast fallback" for item in state.dossier.items)


def test_super_fast_commits_port_before_repair_then_finalizes(
    tmp_path, bug_cfg, claude_cfg, mocker
):
    config = replace(
        bug_cfg,
        super_fast=True,
        build_command="make",
        test_command="make test",
    )
    state = PipelineState()
    tracker = _tracker(tmp_path)
    order: list[str] = []
    _patch_fast_success(mocker)
    mocker.patch("auto_bug_fix.super_fast.runner.unmerged_paths", return_value=[])
    mocker.patch(
        "auto_bug_fix.run_bug_fix._commit_port_resolution",
        side_effect=lambda *_args, **_kwargs: order.append("commit") or True,
    )
    mocker.patch(
        "auto_bug_fix.run_bug_fix.phase_4a_build_recovery",
        side_effect=lambda *_args, **_kwargs: order.append("repair"),
    )
    mocker.patch("auto_bug_fix.run_bug_fix._compute_fix_diff", return_value="diff")
    mocker.patch("auto_bug_fix.run_bug_fix.create_context_str", return_value="ctx")
    mocker.patch("auto_bug_fix.run_bug_fix.git_rev_parse", return_value="headsha")
    mocker.patch("auto_bug_fix.run_bug_fix.git_status_porcelain", return_value=[])
    mocker.patch(
        "auto_bug_fix.run_bug_fix._finalize_resolution",
        side_effect=lambda *_args, **_kwargs: order.append("finalize") or "resolved",
    )

    accepted = _call_fast(config, claude_cfg, state, tracker)

    assert accepted
    assert order == ["commit", "repair", "finalize"]
    assert _gates(tracker)["super_fast_port_commit"] == "created"
    assert _gates(tracker)["super_fast_repair"] == "passed"
    assert _gates(tracker)["resolution_mode"] == "super_fast"


def test_super_fast_success_calls_finalize(tmp_path, bug_cfg, claude_cfg, mocker):
    config = replace(bug_cfg, super_fast=True)
    state = PipelineState()
    tracker = _tracker(tmp_path)
    _patch_fast_success(mocker)
    _patch_fast_repo(mocker)
    mocker.patch("auto_bug_fix.run_bug_fix._compute_fix_diff", return_value="diff")
    mocker.patch("auto_bug_fix.run_bug_fix.create_context_str", return_value="ctx")
    finalize = mocker.patch(
        "auto_bug_fix.run_bug_fix._finalize_resolution", return_value="resolved"
    )

    accepted = _call_fast(config, claude_cfg, state, tracker)

    assert accepted
    finalize.assert_called_once()
    assert _gates(tracker)["super_fast_repair"] == "skipped"


def test_super_fast_does_not_swallow_pipeline_stop_from_finalize(
    tmp_path, bug_cfg, claude_cfg, mocker
):
    config = replace(bug_cfg, super_fast=True)
    state = PipelineState()
    tracker = _tracker(tmp_path)
    _patch_fast_success(mocker)
    _patch_fast_repo(mocker)
    mocker.patch("auto_bug_fix.run_bug_fix._compute_fix_diff", return_value="diff")
    mocker.patch("auto_bug_fix.run_bug_fix.create_context_str", return_value="ctx")
    mocker.patch(
        "auto_bug_fix.run_bug_fix._finalize_resolution",
        side_effect=PipelineStop("stop after the candidate was accepted"),
    )

    with pytest.raises(PipelineStop):
        _call_fast(config, claude_cfg, state, tracker)


def test_super_fast_does_not_re_resolve_after_finalize_escalation(
    tmp_path, bug_cfg, claude_cfg, mocker
):
    config = replace(bug_cfg, super_fast=True)
    state = PipelineState()
    tracker = _tracker(tmp_path)
    _patch_fast_success(mocker)
    _patch_fast_repo(mocker)
    mocker.patch("auto_bug_fix.run_bug_fix._compute_fix_diff", return_value="diff")
    mocker.patch("auto_bug_fix.run_bug_fix.create_context_str", return_value="ctx")
    mocker.patch(
        "auto_bug_fix.run_bug_fix._finalize_resolution",
        side_effect=PipelineEscalation("post-resolution check failed"),
    )

    with pytest.raises(PipelineEscalation):
        _call_fast(config, claude_cfg, state, tracker)


def test_super_fast_pipeline_skips_phase_0_through_1_5(
    tmp_path, bug_cfg, claude_cfg, mocker
):
    config = replace(
        bug_cfg,
        super_fast=True,
        repo_path=str(tmp_path),
        build_dir=str(tmp_path),
        frozen_target_sha="basesha",
        evidence_checks=False,
        allowed_modules=["lib/url.c"],
    )
    state = PipelineState()
    tracker = _tracker(tmp_path)

    for name in (
        "phase_0_triage",
        "phase_0_5_semantic_triage",
        "phase_0_5c_test_port",
        "phase_1_baseline_and_red",
        "_pre_cherry_pick_cleanup",
        "port_prerequisite_chain",
    ):
        mocker.patch(
            f"auto_bug_fix.run_bug_fix.{name}",
            side_effect=AssertionError(f"{name} must not run"),
        )
    mocker.patch("auto_bug_fix.run_bug_fix._protected_refs", return_value={})
    mocker.patch("auto_bug_fix.run_bug_fix._restore_protected_refs")
    mocker.patch("auto_bug_fix.run_bug_fix._prepare_series_clusters", return_value=[])
    cherry_pick = mocker.patch(
        "auto_bug_fix.run_bug_fix.cherry_pick_and_resolve", return_value="clean"
    )
    mocker.patch("auto_bug_fix.run_bug_fix._compute_fix_diff", return_value="")
    mocker.patch("auto_bug_fix.run_bug_fix.phase_4_verify", return_value=True)
    mocker.patch("auto_bug_fix.run_bug_fix._record_verify_gate")
    mocker.patch(
        "auto_bug_fix.run_bug_fix.phase_4_5_semantic_equivalence",
        return_value="content-identical",
    )
    mocker.patch("auto_bug_fix.run_bug_fix._squashed_backport_range", return_value=None)
    mocker.patch("auto_bug_fix.run_bug_fix.run_range_diff", return_value="")
    mocker.patch(
        "auto_bug_fix.run_bug_fix._export_candidate_patch_bytes", return_value=b""
    )
    mocker.patch(
        "auto_bug_fix.run_bug_fix._backport_completeness",
        return_value=("success", ""),
    )
    mocker.patch(
        "auto_bug_fix.run_bug_fix._force_resolve_outcome",
        side_effect=lambda _config, _state, outcome, detail: (outcome, detail),
    )

    _dossier, run_tracker = _run_pipeline_phases(config, claude_cfg, state, tracker)

    cherry_pick.assert_called_once()
    assert run_tracker.outcome == "success"
    assert _gates(run_tracker)["super_fast"] == "on"
    assert state.allowed_modules == ["lib/url.c"]
    assert any(item.label == "Super-fast mode" for item in state.dossier.items)
    assert any(item.label == "Operator allowlist" for item in state.dossier.items)


def _git(repo: Path, *args: str, check: bool = True):
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=check,
        capture_output=True,
        text=True,
    )


def _init_conflict_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "merge.conflictStyle", "diff3")
    (repo / "f.c").write_text("value = base;\n", encoding="utf-8")
    _git(repo, "add", "f.c")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    (repo / "f.c").write_text("value = theirs;\n", encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    (repo / "f.c").write_text("value = ours;\n", encoding="utf-8")
    _git(repo, "commit", "-am", "ours")
    return repo, fix


def test_super_fast_fallback_aborts_resets_and_repicks_with_real_git(
    tmp_path, bug_cfg, claude_cfg, mocker
):
    repo, fix = _init_conflict_repo(tmp_path)
    config = replace(
        bug_cfg,
        super_fast=True,
        repo_path=str(repo),
        build_dir=str(repo),
        source_branch="fix",
        target_branch="main",
        source_fix_commit=fix,
        max_resolution_retries=1,
        resolution_wall_minutes=1,
    )
    state = PipelineState()
    tracker = _tracker(tmp_path)
    mocker.patch(
        "auto_bug_fix.run_bug_fix._try_super_fast_resolution", return_value=False
    )
    mocker.patch("auto_bug_fix.run_bug_fix.create_context_str", return_value="context")
    mocker.patch("auto_bug_fix.run_bug_fix._phase_config", return_value=claude_cfg)
    mocker.patch(
        "auto_bug_fix.run_bug_fix._finalize_resolution", return_value="resolved"
    )

    calls = 0

    def resolve_after_fallback(*args):
        nonlocal calls
        calls += 1
        _config, _state, _tracker, _commit, _label, uu_files, summary = args
        if calls == 1:
            return list(uu_files)
        for path in uu_files:
            (repo / path).write_text("value = merged;\n", encoding="utf-8")
            _git(repo, "add", path)
        summary.append("mechanical after fallback")
        return []

    mocker.patch(
        "auto_bug_fix.run_bug_fix._resolve_conflicts_mechanically",
        side_effect=resolve_after_fallback,
    )

    with tracker.phase("Phase 2+3a — Cherry-pick and resolve"):
        result = cherry_pick_and_resolve(
            config, claude_cfg, state, tracker, fix, "main commit"
        )

    assert result == "resolved"
    assert calls == 2
    assert (repo / "f.c").read_text(encoding="utf-8") == "value = merged;\n"
    assert _gates(tracker)["resolution_mode"] == "mechanical"


def test_empty_pick_stops_instead_of_escalating_to_force_resolve(tmp_path, bug_cfg):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "f.c").write_text("value = base;\n", encoding="utf-8")
    _git(repo, "add", "f.c")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    (repo / "f.c").write_text("value = fixed;\n", encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    # The same content is already on the target, but the fix commit is not an
    # ancestor: the cherry-pick is empty for content reasons, not ancestry.
    (repo / "f.c").write_text("value = fixed;\n", encoding="utf-8")
    _git(repo, "commit", "-am", "already applied independently")

    config = replace(
        bug_cfg,
        super_fast=True,
        repo_path=str(repo),
        build_dir=str(repo),
        source_branch="fix",
        target_branch="main",
        source_fix_commit=fix,
    )

    with pytest.raises(PipelineStop, match="already present"):
        _apply_cherry_pick(
            config,
            PipelineState(),
            fix,
            "main commit",
            set(),
        )


def test_clean_untracked_fix_paths_only_removes_blockers(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    (repo / "added.txt").write_text("fix\n", encoding="utf-8")
    _git(repo, "add", "added.txt")
    _git(repo, "commit", "-m", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")

    (repo / "added.txt").write_text("local work\n", encoding="utf-8")
    (repo / "keep-me.txt").write_text("unrelated\n", encoding="utf-8")

    removed = _clean_untracked_fix_paths(str(repo), fix)

    assert removed == ["added.txt"]
    assert not (repo / "added.txt").exists()
    assert (repo / "keep-me.txt").exists()


def test_super_fast_complete_records_token_usage(tmp_path, claude_cfg, mocker):
    tracker = _tracker(tmp_path)
    result = mocker.Mock(
        text="resolved",
        input_tokens=123,
        output_tokens=45,
        model="test-model",
    )
    mocker.patch("common.llm_client.completion", return_value=result)
    complete = _super_fast_complete(claude_cfg, tracker)

    with tracker.phase("Phase 2+3a — Cherry-pick and resolve"):
        assert complete("prompt") == "resolved"

    query = tracker.phases[0].queries[0]
    assert query.input_tokens == 123
    assert query.output_tokens == 45


def test_phase_4_reuse_requires_a_verified_unchanged_tree_and_no_lint(
    bug_cfg,
):
    state = PipelineState()
    assert not _phase_4_can_reuse(bug_cfg, state)

    state.super_fast_phase4_reuse = True
    assert _phase_4_can_reuse(bug_cfg, state)

    assert not _phase_4_can_reuse(replace(bug_cfg, lint_command="make lint"), state)

    state.triage_assessment = {"lint_commands": ["cppcheck"]}
    assert not _phase_4_can_reuse(bug_cfg, state)


def test_repair_touched_paths_ignores_the_port_commit(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "a.txt").write_text("base\n", encoding="utf-8")
    (repo / "b.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()

    (repo / "a.txt").write_text("port\n", encoding="utf-8")
    _git(repo, "commit", "-am", "Port main commit")
    (repo / "b.txt").write_text("repair\n", encoding="utf-8")
    _git(repo, "commit", "-am", "fixup: build/test recovery")

    assert _repair_touched_paths(str(repo), base) == {"b.txt"}
