# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Configuration dataclass for the auto_bug_fix pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auto_bug_fix.external_context import ExternalContext
    from common.model_registry import ModelProfile


DEFAULT_RESOLUTION_MAX_ITERATIONS = 600
DEFAULT_RESOLUTION_IDLE_TURNS = 100
DEFAULT_REVIEW_MAX_ITERATIONS = 60
DEFAULT_REVIEW_WRAPUP_AT = 45


@dataclass
class BugFixConfig:
    # Repository
    repo_path: str
    build_dir: str

    # Branch identity
    source_branch: str
    target_branch: str
    source_fix_commit: str

    # Bug context
    bug_description: str
    issue_id: str

    # Optional ordered series of upstream commits to cherry-pick one at a
    # time. ``source_fix_commit`` remains the analysis anchor (merge/topic
    # head) for triage, test port and combined-diff prompts.
    source_fix_commits: list[str] = field(default_factory=list)

    # Porting constraints
    allowed_modules: list[str] | None = None
    disallowed_modules: list[str] = field(default_factory=list)

    # Build & test (empty = skip, not specified in YAML = autodetect)
    build_command: str = ""
    test_command: str = ""
    lint_command: str = ""
    auto_discover_tests: bool = False
    max_build_test_retries: int = 3
    max_resolution_retries: int = 3

    # Per-command timeout in seconds (None = no limit). Set via YAML
    # advanced.timeout_minutes. Builds/tests can legitimately run for hours, so
    # the default is unbounded; a fired timeout is treated as a hard failure.
    command_timeout: int | None = None

    # Maximum context window in tokens for the pipeline model. Used by the
    # LiteLLM agent loop to trigger context compaction before a single call
    # exceeds the model's limit. Set via YAML advanced.context_length.
    # None = auto-detect from litellm model info, else default 128K.
    context_length: int | None = None

    # Patch-ID
    forward_patch_id_lookback: str = "12 months"

    # Allowlist
    allowlist_rename_expansion_cap: int = 3

    # Deterministic adaptation machinery (Phase 3a/3a.1). Individually
    # toggleable so eval runs can ablate each mechanism.
    mechanical_resolution: bool = True  # git-apply rungs before the LLM
    snapback: bool = True  # snap drifted lines back to source bytes
    evidence_checks: bool = True  # token audit + substitution mining + follow-up scan
    post_resolution_check: bool = True  # Phase 3a.1 verification agent
    blind_review: bool = True  # Phase 3a.2 triage-blind review agent
    # Behaviour profile resolved by the loader ("quick"/"full", "" = none);
    # explicit advanced keys override the preset.
    profile: str = ""
    profile_version: int = 0
    # Collapse conflict resolution, build/test, regeneration, and Phase 3b into
    # one agent session. 3a.2 still runs as a separate blind review; the
    # deterministic 3a.1 post-passes are skipped. Phase 4 verification runs.
    fused_resolution: bool = False
    # Skip Phase 0 through Phase 1.5 and start at the cherry-pick.  The
    # explicit operator allowlist is applied directly; an empty/already-applied
    # pick stops cheaply instead of entering force-resolve.  A failed build
    # repairs the fast candidate in place; the established resolver is the last
    # resort after that bounded repair also fails.  Single-commit fixes only;
    # fix.commits series mode rejects this flag.
    super_fast: bool = False
    # Collapse semantic triage, prerequisite porting, and test port into one
    # pre-RED agent session with deterministic evidence and post-validation.
    fused_pre_red: bool = False
    # Omit the full fix diff from fused prompts; the agent fetches per-file
    # bytes with `git show <fix> -- <file>`.
    fused_compact_prompts: bool = False
    # Wall-time tool mode for the LiteLLM loop (patch/edit/batch/run_checks);
    # off keeps requests byte-identical to the control behaviour.
    wall_optimizations: bool = False
    # Confine the LiteLLM loop's file tools (read_file, write_file,
    # edit_file, apply_patch) to the session worktree plus the report paths
    # a phase declares; writes never touch .git metadata. bash stays the
    # granted command channel, and the Claude SDK path applies its own tool
    # permissions.
    tool_path_confinement: bool = True
    # Deterministic test port when the per-file patch applies cleanly;
    # verbatim ports always take the fast path.
    pre_red_fast_tests: bool = True
    # 3a.2 runs only above this many conflicted files or resolved hunks —
    # file count alone misses one file carrying the whole port. 0 reviews
    # every resolution.
    review_min_conflicts: int = 0
    review_min_resolved_hunks: int = 0
    # Per-session wall budgets (minutes) for phases that can run away: a
    # wrap-up request, then a stop. None disables the cap.
    pre_red_wall_minutes: int | None = 25
    triage_wall_minutes: int | None = 25
    triage_max_iterations: int | None = 80
    resolution_wall_minutes: int | None = 90
    # Resolution effort override; empty inherits ``claude.effort``.
    resolution_effort: str = ""
    review_wall_minutes: int | None = 20
    phase_4b_wall_minutes: int | None = 90
    # 4b turn cap: a loop that has not converged by then is not going to
    # (measured: 592 turns for a port the judge still rated wrong).
    phase_4b_max_iterations: int | None = 450
    # Ask for the result file before the hard stop, so a capped loop still
    # reports honestly.
    phase_4b_wrapup_at: int | None = 400
    # Budget for the bounded single-purpose sessions (cluster plan/repair,
    # test port, build-error recovery, post-resolution check).
    aux_wall_minutes: int | None = 25
    # Tool output caps for the agent loop (None = context-derived defaults).
    tool_read_cap: int | None = None
    tool_bash_cap: int | None = None
    context_prune_tokens: int | None = None
    context_keep_tokens: int | None = None
    # Turn budgets for the fused resolution session and the 3a.2 review.
    # Runaway guard only: PHP 8.1's fused resolution legitimately needs ~540
    # turns, and a lower cap leaves conflicts for the per-chunk fallback.
    # One fused retry covers model flakes; more doubles deterministic cost.
    pre_red_attempts: int | None = 2
    resolution_max_iterations: int | None = DEFAULT_RESOLUTION_MAX_ITERATIONS
    resolution_wrapup_at: int | None = None
    resolution_idle_turns: int | None = DEFAULT_RESOLUTION_IDLE_TURNS
    # 3a.2 is read-only by design, so idle tracking there would be the real
    # budget; it relies on max_iterations/wrapup_at instead. Opt in if wanted.
    review_max_iterations: int | None = DEFAULT_REVIEW_MAX_ITERATIONS
    review_wrapup_at: int | None = DEFAULT_REVIEW_WRAPUP_AT
    review_idle_turns: int | None = None
    # Non-bugfix ports only: fraction of the fix's files that may be dropped
    # (skipped and never regenerated) before the outcome is downgraded from
    # success to partial_success.
    partial_success_skip_ratio: float = 0.5
    # Commit-series clustering: caps decide whether commits may be merged into
    # one planning unit. They never split a single commit.
    cluster_max_net_lines: int = 300
    cluster_max_files: int = 8
    cluster_max_commits: int = 8
    # Apply a batch of commits whose predicted conflicts are identical as one
    # diff, resolved in a single session. Commit-series mode only.
    batch_conflicting_commits: bool = False
    # Triage effort (separate Phase 0.5 and fused pre-RED): the Claude SDK
    # ``effort`` level, or the ``reasoning_effort`` of a LiteLLM profile that
    # already declares one. Empty = inherit the run's ``claude.effort``. The
    # loader defaults this to "low" in every mode; set "inherit" to use the run
    # effort.
    triage_effort: str = ""
    # Model for Phase 4b recovery. Defaults to the pipeline model.
    # Set a different profile id in models.yaml to use a stronger model.
    phase_4b_model: str = ""
    phase_4b_profile: ModelProfile | None = None
    # Optional per-file check run over touched files after resolution,
    # e.g. "gcc -fsyntax-only {file}". {file} is replaced with the absolute path.
    file_check_command: str = ""

    # Patch-file ingest (Phase -1). Mutually exclusive with source_fix_commit
    # at config time; source_fix_commit is filled in after ingest.
    fix_patch: str = ""

    # Frozen baseline: SHA of target_branch recorded at pipeline start,
    # BEFORE any agent phase can move the shared branch ref (the Phase 0.5
    # agent has shell access in the worktree and may attach HEAD to the
    # branch and commit there — observed 2026-10-15). Phase 5's patch export
    # and the failure-path export range from this SHA, not the movable
    # branch name. Filled in by run_pipeline — which always re-freezes and
    # overwrites any caller-provided value (see run_pipeline) — empty = not
    # yet frozen.
    frozen_target_sha: str = ""
    fix_upstream_ref: str = ""

    # External resolver context (hybrid pipelines). Path to a Markdown
    # file carrying the output of a prior automated resolver (e.g.
    # synthmerge) plus deterministic check findings. When present and
    # non-empty it is injected into the Phase 0.5 triage, Phase 3a
    # resolution and Phase 3a.1 verification prompts; resolution reuses
    # trusted prior resolutions verbatim, verification scope is never
    # reduced. Set via the top-level YAML key ``external_context_file:``.
    external_context_file: str = ""
    external_context: ExternalContext | None = None  # loaded context
