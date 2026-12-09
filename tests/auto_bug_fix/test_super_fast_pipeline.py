# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from auto_bug_fix.run_bug_fix import (
    PipelineEscalation,
    PipelineState,
    _run_pipeline_phases,
    _try_super_fast_resolution,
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

    accepted = _try_super_fast_resolution(
        config,
        claude_cfg,
        state,
        tracker,
        "fixsha",
        "main commit",
        [],
        "basesha",
    )

    assert not accepted
    assert any("fallback" in item.content for item in state.dossier.items)


def test_super_fast_falls_back_when_repair_fails(tmp_path, bug_cfg, claude_cfg, mocker):
    config = replace(
        bug_cfg,
        super_fast=True,
        build_command="make",
        test_command="make test",
    )
    state = PipelineState()
    state.verify_failures = [{"stale": "failure"}]
    tracker = _tracker(tmp_path)
    mocker.patch(
        "auto_bug_fix.super_fast.runner.resolve_repository",
        return_value=_fast_run(ok=True),
    )
    mocker.patch("auto_bug_fix.run_bug_fix._compute_fix_diff", return_value="diff")
    mocker.patch(
        "auto_bug_fix.run_bug_fix.phase_4a_build_recovery",
        side_effect=PipelineEscalation("build failed"),
    )

    accepted = _try_super_fast_resolution(
        config,
        claude_cfg,
        state,
        tracker,
        "fixsha",
        "main commit",
        [],
        "basesha",
    )

    assert not accepted
    assert state.verify_failures == []
    assert any("repair failed" in item.label for item in state.dossier.items)


def test_super_fast_repairs_before_finalizing(tmp_path, bug_cfg, claude_cfg, mocker):
    config = replace(
        bug_cfg,
        super_fast=True,
        build_command="make",
        test_command="make test",
    )
    state = PipelineState()
    tracker = _tracker(tmp_path)
    mocker.patch(
        "auto_bug_fix.super_fast.runner.resolve_repository",
        return_value=_fast_run(ok=True),
    )
    repair = mocker.patch(
        "auto_bug_fix.run_bug_fix.phase_4a_build_recovery", return_value=None
    )
    mocker.patch("auto_bug_fix.run_bug_fix._compute_fix_diff", return_value="diff")
    mocker.patch("auto_bug_fix.run_bug_fix.create_context_str", return_value="ctx")
    finalize = mocker.patch(
        "auto_bug_fix.run_bug_fix._finalize_resolution", return_value="resolved"
    )

    accepted = _try_super_fast_resolution(
        config,
        claude_cfg,
        state,
        tracker,
        "fixsha",
        "main commit",
        [],
        "basesha",
    )

    assert accepted
    repair.assert_called_once()
    finalize.assert_called_once()


def test_super_fast_success_calls_finalize(tmp_path, bug_cfg, claude_cfg, mocker):
    config = replace(bug_cfg, super_fast=True)
    state = PipelineState()
    tracker = _tracker(tmp_path)
    mocker.patch(
        "auto_bug_fix.super_fast.runner.resolve_repository",
        return_value=_fast_run(ok=True),
    )
    mocker.patch("auto_bug_fix.run_bug_fix.phase_4_verify", return_value=True)
    mocker.patch("auto_bug_fix.run_bug_fix._compute_fix_diff", return_value="diff")
    mocker.patch("auto_bug_fix.run_bug_fix.create_context_str", return_value="ctx")
    finalize = mocker.patch(
        "auto_bug_fix.run_bug_fix._finalize_resolution", return_value="resolved"
    )

    accepted = _try_super_fast_resolution(
        config,
        claude_cfg,
        state,
        tracker,
        "fixsha",
        "main commit",
        [],
        "basesha",
    )

    assert accepted
    finalize.assert_called_once()


def test_super_fast_pipeline_skips_every_phase_before_cherry_pick(
    tmp_path, bug_cfg, claude_cfg, mocker
):
    config = replace(
        bug_cfg,
        super_fast=True,
        repo_path=str(tmp_path),
        build_dir=str(tmp_path),
        frozen_target_sha="basesha",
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
    assert any(item.label == "Super-fast mode" for item in state.dossier.items)
