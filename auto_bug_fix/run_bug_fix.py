# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Phase 0-5 orchestrator for the auto_bug_fix pipeline.

Usage:
    Edit ``auto_bug_fix/bug_fix_config.py`` to configure your project, then run:

        python -m auto_bug_fix.run_bug_fix
"""

from __future__ import annotations

import asyncio
import contextlib
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from fnmatch import fnmatch
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    TextIO,
    TypedDict,
    TypeGuard,
    cast,
)

from auto_bug_fix.claude_utils import (
    BugFixClaudeConfig,
    ClaudeConfig,
    PipelineStep,
)
from auto_bug_fix.claude_utils import (
    agent_run as _agent_run,
)
from common.utils import Tee

if TYPE_CHECKING:
    from common.model_registry import ModelProfile


def _external_context_section(config: BugFixConfig, phase: str, **kwargs) -> str:
    """Render the external-resolver context section for one pipeline phase.

    The strategy dispatch: an inactive/absent context renders "" for every
    phase, so prompts and call sites never branch on it.  *phase* selects
    the rendering ("triage", "resolution" or "verification") — each phase
    gets different instructions around the same underlying data.  Keyword
    arguments are forwarded to the renderer (resolution uses ``files`` to
    embed only the patches relevant to the current request).
    """
    ctx = config.external_context
    if ctx is None or not ctx.active:
        return ""
    renderers = {
        "triage": ctx.render_triage_section,
        "resolution": ctx.render_resolution_section,
        "verification": ctx.render_verification_section,
        "review": ctx.render_review_section,
    }
    renderer = renderers.get(phase)
    if renderer is None:
        log.warning("unknown external context phase: %s", phase)
        return ""
    return renderer(**kwargs)


def _phase_config(
    claude_config: ClaudeConfig,
    config: BugFixConfig,
    *,
    model: str | None = None,
    thinking: dict | None = None,
    effort: str | None = None,
    profile: ModelProfile | None = None,
    wall_minutes: int | None = None,
    max_iterations: int | None = None,
    wrapup_at: int | None = None,
    idle_turns: int | None = None,
    wall_optimizations: bool | None = None,
    tool_extra_paths: list[str] | None = None,
) -> BugFixClaudeConfig:
    """Create a per-phase ClaudeConfig that inherits transport settings.

    When *profile* is provided, overrides the model and transport config.
    Explicit model changes must carry the corresponding resolved profile.
    Copies ``command_timeout`` and ``context_length`` from the parent
    config so that context window management stays active across all
    pipeline phases. *wall_minutes* bounds the session; None inherits the
    parent's value. *tool_extra_paths* declares out-of-worktree artifact
    paths (e.g. fused report files) the session's file tools may write;
    everything else stays confined to the worktree. Pass absolute paths:
    the agent loop resolves them against the process cwd.
    """
    effective_profile = profile or claude_config.profile
    effective_model = model or (profile.model if profile else claude_config.model)

    if model and effective_profile and effective_profile.model != effective_model:
        raise ConfigError(
            "Phase model does not match its profile; supply a resolved profile"
        )

    max_wall_seconds = (
        wall_minutes * 60
        if wall_minutes is not None
        else claude_config.max_wall_seconds
    )

    return BugFixClaudeConfig(
        model=effective_model,
        allowed_tools=claude_config.allowed_tools,
        perm_mode=claude_config.perm_mode,
        cwd=config.repo_path,
        command_timeout=claude_config.command_timeout,
        context_length=claude_config.context_length,
        tool_read_cap=config.tool_read_cap,
        tool_bash_cap=config.tool_bash_cap,
        context_prune_tokens=config.context_prune_tokens,
        context_keep_tokens=config.context_keep_tokens,
        thinking=thinking if thinking is not None else claude_config.thinking,
        effort=effort or claude_config.effort,
        profile=effective_profile,
        xml_tool_fallback=claude_config.xml_tool_fallback,
        wall_optimizations=(
            wall_optimizations
            if wall_optimizations is not None
            else config.wall_optimizations
        ),
        tool_path_confinement=config.tool_path_confinement,
        tool_extra_paths=tool_extra_paths,
        max_wall_seconds=max_wall_seconds,
        max_iterations=max_iterations,
        wrapup_at=wrapup_at,
        idle_turns=idle_turns,
    )


def _triage_effort_applied(claude_config: ClaudeConfig) -> bool:
    """Whether ``advanced.triage_effort`` reaches the backend.

    This describes the outcome, so it is not the condition for rewriting a
    profile — see :func:`_needs_reasoning_effort_override`. The Claude SDK
    takes ``effort`` directly; a LiteLLM profile expresses it as
    ``reasoning_effort`` and only honours it when the profile already declares
    one.
    """
    profile = claude_config.profile
    return not (
        profile is not None
        and profile.provider != "anthropic"
        and "reasoning_effort" not in profile.params
    )


def _needs_reasoning_effort_override(
    profile: ModelProfile | None,
) -> TypeGuard[ModelProfile]:
    """Whether triage effort must rewrite a profile's ``reasoning_effort``.

    Only a non-anthropic profile that already declares the parameter may be
    rewritten: the SDK path takes ``effort`` separately, and a model never
    configured for reasoning must not receive ``reasoning_effort`` just
    because the pipeline lowered its triage default.
    """
    return (
        profile is not None
        and profile.provider != "anthropic"
        and "reasoning_effort" in profile.params
    )


def _describe_triage_effort(claude_config: ClaudeConfig, config: BugFixConfig) -> str:
    """Describe the triage effort in force, not just the requested value.

    Logging the request alone would claim ``low`` on a LiteLLM profile that
    silently ignores it.
    """
    effort = config.triage_effort
    if not effort:
        return f"inherit (run effort: {claude_config.effort or 'unset'})"
    if _triage_effort_applied(claude_config):
        return f"{effort} (applied)"
    return f"{effort} (not applied: profile declares no reasoning_effort)"


def _triage_phase_config(
    claude_config: ClaudeConfig,
    config: BugFixConfig,
    *,
    wall_minutes: int | None = None,
    tool_extra_paths: list[str] | None = None,
) -> BugFixClaudeConfig:
    """Triage config with ``advanced.triage_effort`` applied.

    Used by the separate Phase 0.5 triage and by the fused pre-RED session,
    which absorbs Phase 0.5. Triage defaults to ``low`` in every mode; the
    override is opt-out through ``triage_effort: inherit``. The series
    cluster-partition session uses the same config.

    Triage is a bounded lookup, not a resolution: cap its turns and wall time
    so a RED-triage search cannot consume an hour of the run.
    """
    effort = config.triage_effort
    wm = wall_minutes if wall_minutes is not None else config.triage_wall_minutes
    profile = claude_config.profile
    if effort and _needs_reasoning_effort_override(profile):
        profile = replace(
            profile, params={**profile.params, "reasoning_effort": effort}
        )
    base = _phase_config(
        claude_config,
        config,
        effort=effort or None,
        profile=profile if effort else None,
        wall_minutes=wm,
        max_iterations=config.triage_max_iterations,
        wall_optimizations=False,
        tool_extra_paths=tool_extra_paths,
    )
    return base


def _resolution_effort_override(
    claude_config: ClaudeConfig, config: BugFixConfig
) -> tuple[str | None, ModelProfile | None]:
    """Effort/profile pair for resolution; (None, None) inherits the run."""
    effort = config.resolution_effort
    if not effort:
        return None, None
    profile = claude_config.profile
    if _needs_reasoning_effort_override(profile):
        profile = replace(
            profile, params={**profile.params, "reasoning_effort": effort}
        )
    return effort, profile


def _run_fused_pre_red_phase(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
) -> dict | None:
    """Run the fused pre-RED session at ``advanced.triage_effort``.

    The fused session replaces Phase 0.5, so it must honour the same effort
    setting as the separate triage path. Resolution and every later phase keep
    the run's effort.
    """
    log.info(
        "Fused pre-RED effort: %s",
        _describe_triage_effort(claude_config, config),
    )
    return _run_fused_pre_red(
        config,
        _triage_phase_config(claude_config, config),
        state,
        tracker,
    )


async def _run_llm(claude_config, prompts, tracker=None):
    """Compatibility wrapper: call agent_run and feed timings into tracker.

    Uses the model-agnostic ``agent_run`` dispatcher which routes to the
    Claude Agent SDK for Claude models and to a LiteLLM tool-use loop
    for everything else.
    """
    batch_start = time.time()
    step_timings = await _agent_run(claude_config, prompts)

    if tracker and step_timings:
        cursor = batch_start
        for st in step_timings:
            # A recorded duration of 0 is a valid measurement; only a missing
            # entry falls back to the default.
            raw_dur = st.get("duration")
            dur = float(raw_dur) if raw_dur is not None else 0
            sdk_cost = st.get("cost_usd")
            if st.get("truncated"):
                tracker.record_gate("agent_truncated", st.get("name", "query"))
            record = tracker.record_query(
                prompt_name=st.get("name", "query"),
                start_time=cursor,
                end_time=cursor + dur,
                input_tokens=st.get("input_tokens", 0),
                output_tokens=st.get("output_tokens", 0),
                sdk_cost_usd=sdk_cost,
                model=claude_config.model,
                profile=claude_config.profile,
            )
            log.info(
                "LLM query %s: duration=%.1fs, tokens=%d/%d, cost=$%.4f (sdk=$%s)",
                st.get("name", "query"),
                dur,
                st.get("input_tokens", 0),
                st.get("output_tokens", 0),
                record.cost_usd,
                sdk_cost,
            )
            cursor += dur

    return step_timings


claude_run = _run_llm

from auto_bug_fix.allowlist import (
    derive_seed,
    enforce_allowlist,
    enforce_test_file_veto,
    resolve_renames,
)
from auto_bug_fix.baseline import (
    TIMEOUT_EXIT_CODE,
    check_regression,
    parse_test_failures,
    run_test_suite,
)
from auto_bug_fix.bug_fix_config import BugFixConfig
from auto_bug_fix.bug_fix_prompts import (
    RED_TRIAGE_FILE,
    SEMANTIC_TRIAGE_FILE,
    TEST_PORT_MANIFEST_FILE,
    BuildErrorRecoveryPrompt,
    ClusterPlanPrompt,
    ClusterPlanRepairPrompt,
    FusedPreRedPrompt,
    FusedResolutionPrompt,
    NarrowResolutionAgentPrompt,
    PostResolutionCheckPrompt,
    RedTriagePrompt,
    SemanticTriagePrompt,
    SeriesClustersPrompt,
    TestPortAgentPrompt,
    TriageBlindReviewPrompt,
    create_context_str,
)
from auto_bug_fix.config_loader import (
    ConfigError,
    TargetSpec,
    _sanitize_ref,
    load_multi_target_config,
)
from auto_bug_fix.dossier import (
    Dossier,
    build_trailers,
    format_dossier,
    format_dossier_human,
)
from auto_bug_fix.evidence import (
    added_lines_by_file,
    annotate_dead_config,
    apply_substitutions,
    audit_added_tokens,
    audit_line_provenance,
    find_pure_rename_restorations,
    mine_substitutions,
    port_line_changes,
    render_evidence,
    run_file_checks,
    scan_followup_fixes,
    target_config_state,
    token_exists_on_ref,
    validate_triage_prerequisites,
)
from auto_bug_fix.git_tools import (
    COAUTHOR_TRAILERS as _COAUTHOR_TRAILERS,
)
from auto_bug_fix.git_tools import (
    _pick_left_nothing_to_apply,
    _run_git,
    git_cat_file_exists,
    git_cherry_pick,
    git_cherry_pick_abort,
    git_diff_name_only,
    git_diff_name_only_range,
    git_format_patch_bytes,
    git_is_ancestor,
    git_merge_base,
    git_reset_hard,
    git_rev_parse,
    git_show_files,
    git_status_porcelain,
    git_status_porcelain_all,
    is_merge_commit,
    resolve_merge_commit,
)
from auto_bug_fix.git_tools import (
    git_commit as _git_commit_raw,
)
from auto_bug_fix.ingest import PATCH_TRAILER_KEY, IngestError, ingest_patch
from auto_bug_fix.mechanical import resolve_mechanically
from auto_bug_fix.packaging import (
    carrier_paths,
    carrier_payload,
    is_packaging_marker,
    is_packaging_path,
    is_patch_carrier,
)
from auto_bug_fix.patch_id import backward_patch_id_check, forward_patch_id_check
from auto_bug_fix.phase_4b import (
    RUN_AND_FIX_FAILURE_FILE,
    RUN_AND_FIX_SUCCESS_FILE,
    gen_RunAndFixPrompt,
)
from auto_bug_fix.range_diff import parse_equivalence, run_range_diff
from auto_bug_fix.series_clusters import (
    ClusterCaps,
    batch_groups,
    build_partition,
    parse_cluster_plan,
)
from auto_bug_fix.signature import capture_output
from auto_bug_fix.snapback import (
    _git_blob,
    snap_back_files,
)
from auto_bug_fix.tracker import Tracker
from auto_bug_fix.worktree import (
    cleanup_worktree,
    create_fresh_worktree,
)

LOG_FILE = "__run_log_bug_fix.txt"
DOSSIER_FILE = "dossier.md"
DOSSIER_HUMAN_FILE = "dossier_human.md"
PATCH_FILE = "candidate.patch"
FUSED_RESOLUTION_REPORT_FILE = "fused_resolution_report.md"
FUSED_PRE_RED_REPORT_FILE = "fused_pre_red_report.md"
FUSED_PRE_RED_RESULT_FILE = "pre_red_result.json"
_PIPELINE_ARTIFACTS = (
    SEMANTIC_TRIAGE_FILE,
    FUSED_PRE_RED_RESULT_FILE,
    FUSED_PRE_RED_REPORT_FILE,
    FUSED_RESOLUTION_REPORT_FILE,
    TEST_PORT_MANIFEST_FILE,
    RED_TRIAGE_FILE,
    RUN_AND_FIX_FAILURE_FILE,
    RUN_AND_FIX_SUCCESS_FILE,
    os.path.join("runs", SEMANTIC_TRIAGE_FILE),
    os.path.join("runs", RED_TRIAGE_FILE),
)

log = logging.getLogger(__name__)


def _sanitize_branch_slug(raw: str) -> str:
    """Make *raw* safe for use inside a git branch name (``git check-ref-format``)."""
    s = re.sub(r"[~^: \t\\]+", "-", raw)
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r"@\{", "at-", s)
    s = s.strip("-./")
    return s or "unknown"


def _unstage_pipeline_artifacts(repo_path: str) -> None:
    """Remove pipeline artifact files from the git index so they don't end up in commits."""
    for artifact in _PIPELINE_ARTIFACTS:
        subprocess.run(
            ["git", "rm", "--cached", "--ignore-unmatch", "-f", artifact],
            cwd=repo_path,
            capture_output=True,
        )


def git_commit(
    repo_path: str, message: str, trailers: dict[str, str] | None = None
) -> None:
    """Wrapper around git_commit that unstages pipeline artifacts first."""
    _unstage_pipeline_artifacts(repo_path)
    _git_commit_raw(repo_path, message, trailers=trailers)


def git_amend(repo_path: str) -> None:
    """Amend HEAD with the currently staged changes, keeping the message."""
    _unstage_pipeline_artifacts(repo_path)
    result = _run_git(repo_path, ["commit", "--amend", "--no-edit"])
    if not result.success:
        log.warning(
            "git commit --amend failed: %s", (result.stderr or result.stdout)[:300]
        )


def _git_lines(repo_path: str, *args: str) -> list[str]:
    """Run a git command and return its non-empty stdout lines."""
    return [
        line for line in _run_git(repo_path, list(args)).stdout.splitlines() if line
    ]


class PipelineEscalation(Exception):
    pass


class PipelineStop(Exception):
    pass


_CONFLICT_PREFIXES = ("UU ", "AA ", "DU ", "UD ", "DD ", "AU ", "UA ")

_MARKER_START_RE = re.compile(r"^<{7}( |\r?$)", re.MULTILINE)
_MARKER_END_RE = re.compile(r"^>{7}( |\r?$)", re.MULTILINE)

_DANGEROUS_SHELL_PATTERNS = (";", "&&", "&", "||", "|", "`", "$(", "${", ">", "<", "\n")
# Bash's ANSI-C/locale quoting changes how quotes and backslashes parse
# (`$'a\'b'` closes the quote at `\'`), which the single/double scanners do
# not model. No project command needs it, so reject it outright.
_ANSI_C_QUOTING = ("$'", '$"')
# Wrappers that turn their quoted argument back into shell syntax. Quoted text
# is otherwise argument data; these re-enable arbitrary composition.
_SHELL_WRAPPER_RE = re.compile(
    r"(?<![\w./-])(?:[\w./-]*/)?"
    r"(?:bash|sh|dash|ash|ksh|zsh|python[\d.]*|perl|ruby|node)"
    r"\b[^;|&]*?\s+-[A-Za-z]*[ce](?:\s|$)"
)
_SHELL_EVAL_RE = re.compile(
    r"^\s*(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+)*(?:eval|exec)(?:\s|$)"
)
# An ``export NAME=...`` segment may carry shell expansions in its value (paths
# like ``$(dirname "$PWD")/.gocache`` are common in project verification
# commands). Only these are rejected inside such a segment; the command that
# actually runs is still held to the full list above.
_EXPORT_SEGMENT_RE = re.compile(r"^\s*export\s+[A-Za-z_][A-Za-z0-9_]*=")
_EXPORT_FORBIDDEN = ("`", "\n", ">", "<", "|", "&&", "||", "&")
# Command substitution in an export value is executed by the pipeline (Phase
# 4.1), outside the session, so only path-helper shapes are accepted.
_EXPORT_SUBST_RE = re.compile(r"\$\(([^()]*)\)")
_EXPORT_SUBST_ALLOWED_RE = re.compile(
    r"^(?:pwd|mktemp\s+-d(?:\s+\S+)*|dirname\s+\S.*)$"
)


def _export_substitution_ok(segment: str) -> bool:
    """True when every ``$(...)`` in an export segment is an allowed shape."""
    if "`" in segment:
        return False
    remainder = _EXPORT_SUBST_RE.sub("", segment)
    if "$(" in remainder:
        return False
    for inner in _EXPORT_SUBST_RE.findall(segment):
        # A `;` or `&` inside any substitution would run a second command, even
        # when the outer segment's quoted text hides it from the splitter.
        if any(ch in inner for ch in ";&"):
            return False
        if not _EXPORT_SUBST_ALLOWED_RE.match(inner.strip()):
            return False
    return True


_BUGFIX_TYPES = ("bugfix", "bug-fix", "bug_fix", "fix", "security")


def _split_shell_segments(cmd: str) -> list[str]:
    """Split on top-level semicolons, ignoring quoted and escaped text."""
    segments: list[str] = []
    current: list[str] = []
    single = double = False
    escaped = False
    for ch in cmd:
        if escaped:
            current.append(ch)
            escaped = False
            continue
        if ch == "\\" and not single:
            current.append(ch)
            escaped = True
            continue
        if ch == "'" and not double:
            single = not single
        elif ch == '"' and not single:
            double = not double
        elif ch == ";" and not single and not double:
            segments.append("".join(current))
            current = []
            continue
        current.append(ch)
    segments.append("".join(current))
    return segments


def _outside_quotes(text: str) -> str:
    """Drop quoted spans so literal `|`/`>` in arguments are not read as syntax."""
    out: list[str] = []
    single = double = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not single:
            escaped = True
            continue
        if ch == "'" and not double:
            single = not single
            continue
        if ch == '"' and not single:
            double = not double
            continue
        if not single and not double:
            out.append(ch)
    return "".join(out)


def _strip_shell_comment(cmd: str) -> str:
    """Drop a trailing unquoted shell comment (``# annotation``)."""
    single = double = False
    escaped = False
    previous = " "
    for index, ch in enumerate(cmd):
        if escaped:
            escaped = False
            # An escaped space is data, not a token boundary: `#` after it is
            # not a comment.
            previous = ""
            continue
        if ch == "\\" and not single:
            escaped = True
            previous = ch
            continue
        if ch == "'" and not double:
            single = not single
        elif ch == '"' and not single:
            double = not double
        elif ch == "#" and not single and not double and previous.isspace():
            return cmd[:index].rstrip()
        previous = ch
    return cmd


def _validate_shell_command(cmd: str) -> bool:
    """Accept one shell command; a leading ``export NAME=...`` prefix is allowed.

    Project commands carry their own environment (PATH, caches), so export
    values may use ``$VAR``/``${VAR}`` and path-helper substitutions
    (``$(pwd)``, ``$(dirname ...)``, ``$(mktemp -d)``); the final command must
    be free of every dangerous pattern. Other substitutions in an export run
    arbitrary code in the pipeline's name, so they are rejected.
    """
    if not isinstance(cmd, str):
        return False
    if any(q in cmd for q in _ANSI_C_QUOTING):
        return False
    # A comment strip must not hide a second line: the caller runs the original
    # string. A single trailing newline is harmless; an inner one is a second
    # command.
    outside = _outside_quotes(cmd).rstrip("\r\n")
    if "\n" in outside or "\r" in outside:
        return False
    cmd = _strip_shell_comment(cmd).rstrip("\r\n")
    if not cmd.strip():
        return False
    segments = _split_shell_segments(cmd)
    *exports, final = segments
    for segment in exports:
        if not _EXPORT_SEGMENT_RE.match(segment):
            return False
        if any(p in segment for p in _EXPORT_FORBIDDEN):
            return False
        if not _export_substitution_ok(segment):
            return False
    if not final.strip():
        return False
    outside_final = _outside_quotes(final)
    if _SHELL_WRAPPER_RE.search(outside_final) or _SHELL_EVAL_RE.match(outside_final):
        return False
    # Quoted spans are argument text, not shell syntax — but command
    # substitution inside them still executes.
    if any(p in final for p in ("`", "$(", "${")):
        return False
    return not any(p in outside_final for p in _DANGEROUS_SHELL_PATTERNS)


def _conflicted_files(status_lines: list[str]) -> list[str]:
    """Extract conflicted file paths from porcelain status output."""
    return [
        line[3:]
        for line in status_lines
        if any(line.startswith(p) for p in _CONFLICT_PREFIXES)
    ]


def _has_conflicts(status_lines: list[str]) -> list[str]:
    """Return status lines that represent merge conflicts."""
    return [
        line
        for line in status_lines
        if any(line.startswith(p) for p in _CONFLICT_PREFIXES)
    ]


@dataclass
class PipelineState:
    seed: list[str] = field(default_factory=list)
    allowed_modules: list[str] = field(default_factory=list)
    baseline: set[str] = field(default_factory=set)
    ported_test_files: list[str] = field(default_factory=list)
    cherry_pick_path: str = ""
    dossier: Dossier = field(default_factory=Dossier)
    triage_assessment: dict = field(default_factory=dict)
    priority_files: list[str] = field(default_factory=list)
    clusters: list = field(default_factory=list)
    cluster_plans: dict = field(default_factory=dict)
    current_cluster: str = ""
    dropped_commits: list = field(default_factory=list)
    verify_failures: list = field(default_factory=list)
    baseline_build_exit: int = 0
    baseline_test_exit: int = 0
    baseline_build_output: str = ""
    baseline_verification: list[dict] = field(default_factory=list)
    red_passed_output: str = ""
    followup_fixes: list[str] = field(default_factory=list)
    followup_fixes_commit: str = ""
    failed_prerequisites: list[str] = field(default_factory=list)
    skipped_prerequisites: list[str] = field(default_factory=list)
    squashed_backport_range: str = ""
    # Repo-relative paths that the orchestrator's own build/test commands
    # created as untracked files (see ``_discard_verification_dirt``). They
    # are build output by construction, so commit boundaries leave them out
    # even when they reappear — the phase 4b agent runs the same build
    # command and would otherwise have its output swept into the patch.
    generated_output: set[str] = field(default_factory=set)
    # Blob hashes the orchestrator actually saw a build write at each of
    # those paths. A learned path is only a *path*: when the agent later
    # authors real source at one, matching by path alone drops the fix
    # (``_recognized_build_output``).
    generated_digests: dict[str, set[str]] = field(default_factory=dict)
    # Set when resolution failed and the tree was force-resolved with
    # --theirs. Such a tree may only be reported as success when build/test
    # commands independently verified it; otherwise the outcome is
    # "unverified".
    force_resolved: bool = False
    force_resolved_reason: str = ""
    # True only when `git checkout --theirs` actually ran. The no-conflict
    # re-apply path can leave a clean tree without using --theirs, and the
    # diagnostic must not claim otherwise.
    force_resolved_with_theirs: bool = False
    # Full refname -> SHA for branches an agent session must never move.
    protected_refs: dict[str, str] = field(default_factory=dict)
    # Set when the single-session resolver completed the resolution, internal
    # review, and regeneration; Phase 3b is then skipped.
    fused_resolution_ran: bool = False
    # Turbo Phase 4a verified this exact tree.  If finalization did not
    # amend it, Phase 4 can reuse the result instead of paying for the same
    # build and tests twice.
    turbo_verified_head: str = ""
    turbo_verified_clean: bool = False
    turbo_phase4_reuse: bool = False
    # SHA of the Port commit produced by turbo for the current pick.  Empty
    # after a turbo fallback, so the established resolver's commits are not
    # mistaken for Phase 4a repair commits.
    turbo_port_commit_sha: str = ""
    # Series-mode counters; per-commit gate names are overwritten inside one
    # cherry-pick phase, so aggregate them for the run summary.
    turbo_series_attempts: int = 0
    turbo_series_resolved: int = 0
    turbo_series_fallback: int = 0
    turbo_series_model_calls: int = 0
    turbo_series_seconds: float = 0.0
    turbo_series_port_commits: int = 0


def phase_0_triage(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
) -> dict[str, str]:
    """Run deterministic triage gates (patch-id, ancestry, seed files) and derive the allowlist."""
    repo = config.repo_path
    fix = resolve_merge_commit(repo, config.source_fix_commit)
    target = config.target_branch

    state.seed = derive_seed(repo, config.source_fix_commit)
    if not state.seed:
        seed_from_diff = (
            subprocess.run(
                [
                    "git",
                    "diff",
                    "--name-only",
                    f"{config.source_fix_commit}^1",
                    config.source_fix_commit,
                ],
                cwd=repo,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            .stdout.strip()
            .splitlines()
        )
        state.seed = [f for f in seed_from_diff if f.strip()]
        if state.seed:
            log.info("Seed derived from diff range (%d files)", len(state.seed))

    fork_point = git_merge_base(repo, config.source_branch, target)
    resolved, _ = resolve_renames(
        repo,
        state.seed,
        target,
        fork_point,
        cap=config.allowlist_rename_expansion_cap,
    )
    state.allowed_modules = resolved

    fwd = forward_patch_id_check(repo, fix, target, config.forward_patch_id_lookback)
    if fwd:
        raise PipelineStop(f"Fix already present on target as {fwd}")

    bwd = backward_patch_id_check(repo, fix, target, config.forward_patch_id_lookback)
    is_ancestor = git_is_ancestor(repo, fix, target)

    ancestry_status = "affected"
    if not is_ancestor and not bwd:
        seed_exists_on_target = any(
            git_cat_file_exists(repo, target, f) for f in state.seed
        )
        if not seed_exists_on_target:
            ancestry_status = "no_seed_files"
            state.allowed_modules = list(state.seed)
            log.warning(
                "No ancestry, no patch-id match, and seed files not found on target. "
                "The upstream fix touches: %s — the equivalent code may live in a "
                "different file on the target branch. Proceeding anyway.",
                ", ".join(state.seed),
            )
        else:
            ancestry_status = "seed_files_only"
            log.info(
                "Ancestry/patch-id checks failed but seed files exist on target — proceeding with caution"
            )

    # The operator-supplied allowlist is authoritative. Apply it after the
    # ancestry block so the no_seed_files fallback cannot clobber it.
    if config.allowed_modules is not None:
        state.allowed_modules = config.allowed_modules

    return {"forward_patch_id": "not_found", "ancestry": ancestry_status}


def _scan_followup_fixes(
    config: BugFixConfig,
    state: PipelineState,
    tracker,
) -> None:
    """Record upstream ``Fixes:`` commits that follow the ported fix.

    Single-commit turbo skips Phase 0, but this is one ``git log --grep`` and
    its result feeds the evidence report, the fallback prompt, and the human
    dossier.  It must not depend on which phase is doing the triage.
    """

    if not config.evidence_checks:
        return
    try:
        followup_ref = config.fix_upstream_ref or config.source_fix_commit
        if git_rev_parse(config.repo_path, config.source_branch) != git_rev_parse(
            config.repo_path, config.target_branch
        ):
            state.followup_fixes = scan_followup_fixes(
                config.repo_path, followup_ref, config.source_branch
            )
        if state.followup_fixes:
            state.followup_fixes_commit = git_rev_parse(
                config.repo_path, config.source_fix_commit
            )
    except Exception as e:
        log.warning("Follow-up fix scan failed: %s", e)
    if state.followup_fixes:
        log.info(
            "Upstream has %d follow-up fixes to the ported commit",
            len(state.followup_fixes),
        )
        state.dossier.add(
            "Upstream follow-up fixes to the ported commit",
            "\n".join(state.followup_fixes),
            "Phase 0 — git log --grep 'Fixes:'",
        )
        if tracker:
            tracker.record_gate("followup_fixes", str(len(state.followup_fixes)))


def _diff_char_caps(config: BugFixConfig) -> tuple[int, int]:
    """Return (max_diff_chars, max_chunk_chars) scaled to the context budget.

    Floors at the legacy defaults (200K / 50K characters). With an estimate
    of 4 characters/token, full-diff growth starts above ~400K configured
    tokens and chunk growth above ~416.7K. Above those floors, the caps use
    ~12.5% / ~3% of the configured window. A 262,144-token window therefore
    retains both legacy caps. Unset context_length uses 128K here; the agent
    loop's model-window auto-detection does not change these diff limits.
    """
    ctx = config.context_length or 128_000
    chars_per_token = 4
    max_diff = max(200_000, int(ctx * 0.125 * chars_per_token))
    max_chunk = max(50_000, int(ctx * 0.03 * chars_per_token))
    return max_diff, max_chunk


def _compute_fix_diff(
    config: BugFixConfig, commit: str | None = None, for_files: list[str] | None = None
) -> str:
    """Compute the fix diff with truncation for large commits.

    When for_files is provided, only include diffs for those specific files
    (used during chunked resolution to keep prompt size manageable).

    Caps scale with ``config.context_length`` so large-context models get
    the full diff instead of falling back to --stat.
    """
    sha = commit or config.source_fix_commit
    max_diff_chars, max_chunk_chars = _diff_char_caps(config)

    if for_files:
        if is_merge_commit(config.repo_path, sha):
            stat = subprocess.run(
                ["git", "diff", "--stat", f"{sha}^1..{sha}"],
                cwd=config.repo_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            ).stdout
            partial_diff = subprocess.run(
                ["git", "diff", f"{sha}^1..{sha}", "--"] + for_files,
                cwd=config.repo_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            ).stdout
        else:
            stat = subprocess.run(
                ["git", "show", "--stat", sha],
                cwd=config.repo_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            ).stdout
            partial_diff = subprocess.run(
                ["git", "show", sha, "--"] + for_files,
                cwd=config.repo_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            ).stdout
        fix_diff = stat + "\n\n--- Diff for chunk files ---\n\n" + partial_diff
        if len(fix_diff) > max_chunk_chars:
            fix_diff = (
                stat
                + "\n\n[Chunk diffs too large — stat only. Agent must read files directly.]"
            )
        return fix_diff

    if is_merge_commit(config.repo_path, sha):
        fix_diff = subprocess.run(
            ["git", "diff", f"{sha}^1..{sha}"],
            cwd=config.repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).stdout
    else:
        fix_diff = subprocess.run(
            ["git", "show", sha],
            cwd=config.repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).stdout

    if len(fix_diff) > max_diff_chars:
        log.warning(
            "fix_diff too large (%d chars, cap %d), using --stat only",
            len(fix_diff),
            max_diff_chars,
        )
        if is_merge_commit(config.repo_path, sha):
            fix_diff = subprocess.run(
                ["git", "diff", "--stat", f"{sha}^1..{sha}"],
                cwd=config.repo_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            ).stdout
        else:
            fix_diff = subprocess.run(
                ["git", "show", "--stat", sha],
                cwd=config.repo_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            ).stdout

    return fix_diff


def _worktree_changed(config: BugFixConfig, base_head: str) -> bool:
    """True when the working tree differs from *base_head*."""
    result = subprocess.run(
        ["git", "diff", "--quiet", base_head],
        cwd=config.repo_path,
        capture_output=True,
    )
    return result.returncode == 1


def _compact_diff_overview(config: BugFixConfig, base_head: str) -> str:
    """Stat + one-file-per-line list for the applied diff, with fetch hints.

    Diffs the working tree (like the documented ``git diff <base> -- file``),
    not HEAD, so the overview and the bytes the reviewer fetches agree. The
    explicit list is kept: an ablation measured that dropping it as
    "duplicated" cost ~30 extra exploration turns per resolver session, far
    more than the list's own tokens. Neither is capped.
    """
    stat = _overview_stat(config.repo_path, base_head)
    files = _named_paths(config.repo_path, "diff", "--name-only", base_head)
    return (
        f"{stat}\n\n"
        "The full applied diff is omitted to save context. For exact bytes, run:\n"
        f"  git diff {base_head} -- <file>\n\n"
        f"Changed files:\n{files}"
    )


def _compact_fix_overview(config: BugFixConfig, commit: str) -> str:
    """Stat + one-file-per-line list instead of the full fix diff.

    Fused sessions used to resend the complete diff (hundreds of KB) on every
    tool iteration. The agent can fetch exact per-file bytes with `git show`,
    so the prompt carries only the overview. The explicit list stays (see
    ``_compact_diff_overview``); only the diff bytes are omitted.
    """
    stat = _overview_stat(config.repo_path, f"{commit}^1..{commit}")
    files = _named_paths(
        config.repo_path, "diff", "--name-only", f"{commit}^1..{commit}"
    )
    return (
        f"{stat}\n\n"
        "The full diff is omitted to save context. For exact bytes, run:\n"
        f"  git show {commit} -- <file>\n"
        "or, for the whole merge change:\n"
        f"  git diff {commit}^1 {commit} -- <file>\n\n"
        f"Changed files:\n{files}"
    )


def phase_3b_regeneration(
    config: BugFixConfig,
    state: PipelineState,
    regen_cmds: list[str],
) -> None:
    """Run project-specific regeneration commands to rebuild generated files.

    Captures HEAD SHA before running any command. On failure, resets to that
    exact commit so codegen scripts that delete files before crashing don't
    destroy the Phase 3a result.
    """
    safe_point = git_rev_parse(config.repo_path, "HEAD")
    log.info("Phase 3b: safe point is %s", safe_point[:12])
    any_succeeded = False

    for cmd in regen_cmds:
        log.info("Phase 3b: running regeneration command: %s", cmd)
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                cwd=config.repo_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=config.command_timeout,
            )
        except subprocess.TimeoutExpired:
            log.warning("Phase 3b: regeneration timed out (30min): %s", cmd)
            git_reset_hard(config.repo_path, safe_point)
            state.dossier.add(
                f"Regeneration timed out: {cmd}",
                "Timed out after 30 minutes",
                "Phase 3b",
            )
            continue

        if result.returncode == 0:
            log.info("Phase 3b: regeneration succeeded: %s", cmd)
            any_succeeded = True
        else:
            stderr_tail = result.stderr[-2000:] if result.stderr else ""
            log.warning("Phase 3b: regeneration exited %d: %s", result.returncode, cmd)
            try:
                build_check = subprocess.run(
                    config.build_command,
                    shell=True,
                    cwd=config.build_dir,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=config.command_timeout,
                )
            except subprocess.TimeoutExpired:
                log.warning("Phase 3b: build check timed out, rolling back")
                git_reset_hard(config.repo_path, safe_point)
                continue
            if build_check.returncode == 0:
                log.info(
                    "Phase 3b: codegen exited non-zero but build still passes — keeping partial regeneration"
                )
                any_succeeded = True
                state.dossier.add(
                    f"Regeneration partial (kept): {cmd}",
                    f"Codegen exited {result.returncode} but build passes.\n{stderr_tail}",
                    "Phase 3b",
                )
            else:
                log.warning(
                    "Phase 3b: build broken after codegen, rolling back to %s",
                    safe_point[:12],
                )
                git_reset_hard(config.repo_path, safe_point)
                state.dossier.add(
                    f"Regeneration failed (rolled back): {cmd}",
                    stderr_tail,
                    "Phase 3b",
                )

    changed = git_diff_name_only(config.repo_path)
    if changed and any_succeeded:
        log.info("Phase 3b: %d files regenerated, committing", len(changed))
        _stage_or_escalate(config, state, "Phase 3b (regenerated files)")
        git_commit(
            config.repo_path,
            f"Regenerate files for {config.issue_id}\n\nCommands: {', '.join(regen_cmds)}",
        )
        state.dossier.add(
            "Regenerated files",
            "\n".join(changed[:50])
            + (f"\n... and {len(changed)-50} more" if len(changed) > 50 else ""),
            "Phase 3b",
        )
    else:
        log.info(
            "Phase 3b: no successful regeneration — keeping auto-resolved versions"
        )


def phase_0_5_semantic_triage(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
) -> dict:
    """LLM-powered analysis of the commit before cherry-pick."""

    sha = config.source_fix_commit
    if is_merge_commit(config.repo_path, sha):
        fix_diff = subprocess.run(
            ["git", "diff", "--stat", f"{sha}^1..{sha}"],
            cwd=config.repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).stdout
    else:
        fix_diff = subprocess.run(
            ["git", "show", "--stat", sha],
            cwd=config.repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).stdout

    context = create_context_str(claude_config, config)
    prompt = SemanticTriagePrompt(
        context=context,
        fix_diff=fix_diff,
        source_branch=config.source_branch,
        target_branch=config.target_branch,
        seed_files=state.seed,
        external_context_section=_external_context_section(config, "triage"),
        series_section=_series_prompt_section(config),
        series_mode=bool(config.source_fix_commits),
        discover_lint=not config.lint_command,
        discover_verification=config.auto_discover_tests,
    )

    claude_config_triage = _triage_phase_config(claude_config, config)
    log.info(
        "Phase 0.5: triage effort %s",
        _describe_triage_effort(claude_config, config),
    )

    # The triage session can commit for itself like any other agent. Nothing
    # is learned yet — Phase 1's baseline build has not run — so the strip can
    # only recognize what git already ignores here, which is exactly a
    # force-added artifact from the session's own `git add -A -f` sweep.
    with _agent_commit_guard(config, state, "Phase 0.5 (semantic triage)"):
        asyncio.run(
            claude_run(claude_config_triage, [prompt.prompt()], tracker=tracker)
        )

    triage_candidates = [
        os.path.join(config.repo_path, SEMANTIC_TRIAGE_FILE),
        os.path.join(config.repo_path, "runs", SEMANTIC_TRIAGE_FILE),
    ]
    triage_path = next((p for p in triage_candidates if os.path.exists(p)), None)
    assessment = {}
    if triage_path:
        try:
            with open(triage_path) as f:
                assessment = json.load(f)
            log.info(
                "Semantic triage: difficulty=%s, recommendation=%s",
                assessment.get("estimated_difficulty", "?"),
                assessment.get("recommendation", "?"),
            )
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Failed to parse semantic triage output: %s", e)

    state.triage_assessment = assessment
    state.priority_files = assessment.get("priority_files", state.allowed_modules)

    return assessment


def _series_prompt_section(config: BugFixConfig) -> str:
    """The ordered commit list handed to triage in commit-series mode.

    Without it the model sees only the merged diffstat and cannot propose
    cluster boundaries. Empty for single-commit porting.
    """
    if not config.source_fix_commits:
        return ""
    lines = []
    for index, sha in enumerate(config.source_fix_commits, start=1):
        subject = _run_git(config.repo_path, ["log", "-1", "--format=%h %s", sha])
        stat = _run_git(
            config.repo_path,
            ["diff-tree", "--no-commit-id", "--shortstat", "-r", sha],
        )
        label = subject.stdout.strip() or sha[:12]
        size = stat.stdout.strip() or "empty"
        lines.append(f"  {index}. {label}  [{size}]")
    return (
        "\nThis fix is an **ordered commit series**, applied one commit at a time\n"
        "in exactly this order:\n"
        + "\n".join(lines)
        + "\n\nThe merged diff below is the sum of these commits; use it to analyse\n"
        "the fix, and the list above to cluster it.\n"
    )


def _cluster_journal(state: PipelineState) -> str:
    """Prior clusters' binding decisions, rendered for the next plan."""
    lines = []
    for cluster_id, plan in state.cluster_plans.items():
        for action in plan.get("actions") or []:
            detail = (
                action.get("use_instead")
                or action.get("where")
                or action.get("note")
                or ""
            )
            lines.append(
                f"- {cluster_id}: {action.get('symbol')} -> {action.get('action')}"
                + (f" ({detail})" if detail else "")
            )
    return "\n".join(lines)


def _generate_cluster_plan(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
    cluster,
) -> dict | None:
    """Plan one cluster against the current tree. Series mode only."""
    if not config.source_fix_commits:
        return None
    if cluster.mode == "mechanical":
        plan = {
            "cluster": cluster.id,
            "mode": "mechanical",
            "actions": [],
            "risks": [],
            "note": (
                "Mechanical cluster: apply the commits; adapt call sites to the "
                "target API when a signature differs."
            ),
        }
        state.cluster_plans[cluster.id] = plan
        return plan

    plan_name = f"cluster_plan_{cluster.id}.json"
    output_file = os.path.abspath(os.path.join(tracker.output_dir, plan_name))
    repo_copy = os.path.join(config.repo_path, plan_name)
    repo_copy_runs = os.path.join(config.repo_path, "runs", plan_name)
    commits = []
    for sha in cluster.commits:
        info = _run_git(
            config.repo_path, ["log", "-1", "--format=%h %s", sha]
        ).stdout.strip()
        commits.append(f"  - {info or sha}")
    stat = _run_git(
        config.repo_path,
        ["diff", "--stat", f"{cluster.commits[0]}^", cluster.commits[-1]],
    ).stdout.strip()
    triage_keys = (
        "commit_type",
        "prerequisite_details",
        "prerequisites",
        "files_to_skip",
        "public_interface_files",
        "priority_files",
        "reasoning",
    )
    triage = {
        key: value
        for key, value in (state.triage_assessment or {}).items()
        if key in triage_keys
    }

    for attempt in (1, 2):
        plan_base = git_rev_parse(config.repo_path, "HEAD")
        prompt = ClusterPlanPrompt(
            context=create_context_str(claude_config, config),
            cluster_id=cluster.id,
            intent=cluster.intent,
            commits="\n".join(commits),
            cluster_stat=stat or "(empty)",
            triage_json=json.dumps(triage, indent=2),
            journal=_cluster_journal(state),
            output_file=output_file,
        )
        try:
            asyncio.run(
                claude_run(
                    _phase_config(
                        claude_config,
                        config,
                        wall_minutes=config.aux_wall_minutes,
                        tool_extra_paths=[output_file],
                    ),
                    [prompt.prompt()],
                    tracker=tracker,
                )
            )
        except Exception as e:  # noqa: BLE001 - a failed plan is not fatal
            log.warning("Cluster %s: plan session failed: %s", cluster.id, e)
        for candidate in (repo_copy_runs, repo_copy):
            if os.path.exists(output_file):
                break
            if os.path.exists(candidate):
                os.makedirs(os.path.dirname(output_file), exist_ok=True)
                shutil.move(candidate, output_file)
                log.info(
                    "Cluster %s: plan was written inside the checkout — moved it out",
                    cluster.id,
                )
                break
        if git_status_porcelain(config.repo_path):
            log.warning(
                "Cluster %s: plan session left the tree dirty — discarding its edits",
                cluster.id,
            )
            _discard_fused_session(config.repo_path, plan_base)
        raw = None
        if os.path.exists(output_file):
            try:
                with open(output_file) as handle:
                    raw = json.load(handle)
            except (OSError, json.JSONDecodeError) as e:
                log.warning("Cluster %s: unreadable plan: %s", cluster.id, e)
        plan, errors = parse_cluster_plan(raw)
        if plan:
            unsafe = [
                action.symbol
                for action in plan.actions
                if not _validate_shell_command(action.verify)
            ]
            if unsafe:
                errors = [f"unsafe verify command for {symbol}" for symbol in unsafe]
        if plan and not errors:
            payload = {
                "cluster": plan.cluster,
                "mode": "semantic",
                "actions": [action.__dict__ for action in plan.actions],
                "risks": plan.risks,
            }
            state.cluster_plans[cluster.id] = payload
            if tracker:
                tracker.record_gate(f"cluster_plan_{cluster.id}", "ok")
            return payload
        log.warning(
            "Cluster %s: plan attempt %d rejected: %s",
            cluster.id,
            attempt,
            "; ".join(errors[:3]) or "no plan written",
        )

    if tracker:
        tracker.record_gate(f"cluster_plan_{cluster.id}", "failed")
    return None


def _repair_cluster_plan(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
    cluster,
    plan: dict,
    failures: list[str],
) -> list[str]:
    """One bounded session to execute plan actions the cluster missed.

    Plans can require edits outside the conflict set (an export added to every
    interface manifest), which a conflict resolver never sees. This pass exists
    for exactly that gap; it is bounded to one attempt and only the failing
    checks are in scope.
    """
    base_head = git_rev_parse(config.repo_path, "HEAD")
    prompt = ClusterPlanRepairPrompt(
        context=create_context_str(claude_config, config),
        cluster_id=cluster.id,
        plan_json=json.dumps(plan, indent=2),
        failures="\n".join(f"- {failure}" for failure in failures),
    )
    try:
        asyncio.run(
            claude_run(
                _phase_config(
                    claude_config,
                    config,
                    wall_minutes=config.aux_wall_minutes,
                ),
                [prompt.prompt()],
                tracker=tracker,
            )
        )
    except Exception as e:  # noqa: BLE001 - report the verify result instead
        log.warning("Cluster %s: repair session failed: %s", cluster.id, e)

    if git_status_porcelain(config.repo_path):
        _stage_or_escalate(config, state, f"cluster {cluster.id} repair")
        git_commit(config.repo_path, f"fixup: cluster {cluster.id} plan actions")
        _strip_or_escalate(config, state, base_head, f"cluster {cluster.id} repair")
        if state.dossier:
            state.dossier.add(
                f"Cluster {cluster.id}: plan repair committed",
                "\n".join(failures[:10]),
                "Phase 2.5 (cluster plan)",
            )
    return _verify_cluster_plan(config, plan)


_GREP_WITHOUT_MATCH = re.compile(r"\bgrep\b[^;|&]*\s(?:-L|--files-without-match)\b")


def _plan_check_passed(command: str, exit_code: int, output: str) -> bool:
    """Return True when a plan check's desired post-state holds.

    Plan checks are advisory predicates, not build/test commands. ``grep -L``
    is the common way to assert that a symbol is absent, but GNU grep exits 1
    when no line matches even though it prints the file name. For that form the
    printed path is the success signal, not the exit status.
    """
    if _GREP_WITHOUT_MATCH.search(command):
        # grep -L prints the file when the pattern is absent but exits 1; exit
        # 2 means grep itself failed (missing path, bad option) and its stderr
        # is merged into output. Only 0 and 1 actually ran the check.
        return exit_code in (0, 1) and bool(output.strip())
    return exit_code == 0


def _verify_cluster_plan(config: BugFixConfig, plan: dict) -> list[str]:
    """Run every plan verify command; return the failures."""
    failures: list[str] = []
    for action in plan.get("actions") or []:
        command = (action.get("verify") or "").strip()
        if not command or not _validate_shell_command(command):
            continue
        exit_code, output = capture_output(
            [command], config.repo_path, timeout=config.command_timeout
        )
        if not _plan_check_passed(command, exit_code, output):
            failures.append(
                f"{action.get('symbol')} ({action.get('action')}): "
                f"{command} -> {output[-300:]}"
            )
    return failures


def _commit_only_touches_skipped(
    repo_path: str, sha: str, skip_patterns: list[str]
) -> bool:
    """True when every path a commit touches is excluded by the skip policy."""
    if not skip_patterns:
        return False
    paths = _git_lines(
        repo_path, "diff-tree", "--no-commit-id", "--name-only", "-r", sha
    )
    return bool(paths) and all(_matches_any(path, skip_patterns) for path in paths)


def _ensure_series_clusters(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
) -> bool:
    """Series mode needs a partition; ask for one if triage omitted it.

    A triage session that stops early can return clusters=[] while still being
    valid JSON. Silently falling back to one cluster per commit disables
    batching for the whole run, so the partition is requested once on its own.
    """
    if not config.source_fix_commits:
        return True
    assessment = state.triage_assessment or {}
    if assessment.get("clusters"):
        return True

    output_file = os.path.abspath(
        os.path.join(tracker.output_dir, "series_clusters.json")
    )
    log.warning("Phase 0.5: triage returned no clusters - requesting the partition")
    prompt = SeriesClustersPrompt(
        context=create_context_str(claude_config, config),
        series_section=_series_prompt_section(config),
        output_file=output_file,
    )
    try:
        asyncio.run(
            claude_run(
                _triage_phase_config(
                    claude_config, config, tool_extra_paths=[output_file]
                ),
                [prompt.prompt()],
                tracker=tracker,
            )
        )
    except Exception as e:  # noqa: BLE001 - fallback is explicit below
        log.warning("Series partition session failed: %s", e)

    raw = None
    if os.path.exists(output_file):
        try:
            with open(output_file) as handle:
                raw = json.load(handle)
        except (OSError, json.JSONDecodeError) as e:
            log.warning("Unreadable series partition: %s", e)

    if isinstance(raw, dict) and raw.get("clusters"):
        assessment["clusters"] = raw["clusters"]
        if raw.get("dropped"):
            assessment["dropped"] = raw["dropped"]
        if raw.get("public_interface_files"):
            assessment["public_interface_files"] = raw["public_interface_files"]
        state.triage_assessment = assessment
        if tracker:
            tracker.record_gate("clusters", "recovered")
        log.info(
            "Phase 0.5: partition recovered (%d cluster(s))",
            len(raw["clusters"]),
        )
        return True

    if tracker:
        tracker.record_gate("clusters", "fallback")
    log.warning("Phase 0.5: no partition - falling back to one cluster per commit")
    return False


def _prepare_series_clusters(
    config: BugFixConfig, state: PipelineState, tracker=None
) -> list:
    """Build the cluster partition from the merged triage assessment.

    A dropped proposal is honoured only when the commit touches nothing but
    skipped paths; anything else is kept and becomes its own cluster. Any
    invariant violation falls back to one cluster per commit inside
    ``build_partition``.
    """
    series = config.source_fix_commits
    if not series:
        return []
    assessment = state.triage_assessment or {}
    skip_patterns = sorted(assessment.get("files_to_skip") or [])

    safe_dropped: list[dict] = []
    for item in assessment.get("dropped") or []:
        raw = str((item or {}).get("commit") or "")
        match = next(
            (
                sha
                for sha in series
                if sha == raw or sha.startswith(raw) or raw.startswith(sha)
            ),
            None,
        )
        if match and _commit_only_touches_skipped(
            config.repo_path, match, skip_patterns
        ):
            safe_dropped.append({**item, "commit": match})

    partition = build_partition(
        assessment.get("clusters") or [],
        series,
        config.repo_path,
        caps=ClusterCaps(
            max_net_lines=config.cluster_max_net_lines,
            max_files=config.cluster_max_files,
            max_commits=config.cluster_max_commits,
        ),
        public_interface_files=assessment.get("public_interface_files") or [],
        dropped=safe_dropped,
        base_ref=git_rev_parse(config.repo_path, "HEAD"),
    )
    state.clusters = partition.clusters
    state.dropped_commits = partition.dropped
    if partition.fell_back and tracker:
        tracker.record_gate("clusters", "fallback")
    for reason in partition.rejected:
        log.warning("Cluster partition rejected: %s", reason)
    for split in partition.splits:
        log.info("Cluster split: %s", split)
    return partition.clusters


def _merge_series_assessment(deterministic: dict, llm: dict) -> dict:
    """Merge the LLM triage on top of the deterministic series assessment.

    The deterministic keys are a floor: a failed or partial triage session must
    not leave the run without ``test_files``. ``files_to_skip`` is always empty
    in the deterministic assessment now, so the triage list is its only source.
    The union remains for callers/tests that pass a non-empty deterministic
    mapping; it cannot drop triage entries.
    """
    merged = dict(deterministic)
    for key, value in (llm or {}).items():
        if key == "files_to_skip":
            union = list(merged.get(key) or [])
            for item in value or []:
                if item not in union:
                    union.append(item)
            merged[key] = union
        elif value not in (None, "", [], {}):
            merged[key] = value
    return merged


def _series_triage_assessment(config: BugFixConfig, state: PipelineState) -> dict:
    """Deterministic floor for Phase 0.5 in commit-series mode.

    Each commit in a series is analyzed again at its own cherry-pick, so the
    per-commit semantic pass cannot pay for itself. The later phases still
    read a few triage keys, and every one of them is derivable from git:

    - ``files_to_skip`` — not derived here; the triage session decides skips
    - ``test_files`` — unioned with ``identify_test_files(seed)`` for the
      test port, which alone already covers the fix's test files
    - ``priority_files`` — the allowlist, used by Phase 3a resolution
    - ``prerequisites`` — never ported in series mode
    """
    test_files = identify_test_files(state.seed)
    log.info(
        "Phase 0.5: deterministic commit-series assessment "
        "(%d test file(s)) — merged under the triage result",
        len(test_files),
    )
    return {
        "mode": "commit_series_deterministic",
        "commit_type": "feature",
        "estimated_difficulty": "unknown",
        "recommendation": "series_mode",
        "files_to_skip": [],
        "test_files": test_files,
        "priority_files": list(state.allowed_modules),
        "prerequisites": [],
        "lint_commands": [],
        "verification_commands": [],
        "regeneration_commands": [],
        "reasoning": (
            "Commit-series mode ports upstream commits one by one and "
            "re-analyzes each one at its own cherry-pick, so the semantic "
            "triage session is replaced by a deterministic assessment."
        ),
    }


def phase_0_5c_test_port(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
    test_files: list[str] | None = None,
) -> list[str]:
    """Port the test files the triage and seed discovery identified."""
    test_files = test_files if test_files is not None else _planned_test_files(state)
    if not test_files:
        log.info("Phase 0.5c: no test files in the fix — skipping test port")
        return []

    log.info(
        "Phase 0.5c: found %d test files in fix commit: %s",
        len(test_files),
        ", ".join(test_files),
    )

    manifest_abs = os.path.join(config.repo_path, TEST_PORT_MANIFEST_FILE)
    context = create_context_str(claude_config, config)
    sha = config.source_fix_commit
    if is_merge_commit(config.repo_path, sha):
        diff_command = f"git diff {sha}^1..{sha} --"
    else:
        diff_command = f"git show {sha} --"
    prompt = TestPortAgentPrompt(
        context=context,
        source_fix_commit=config.source_fix_commit,
        target_branch=config.target_branch,
        test_files=test_files,
        output_manifest_file=manifest_abs,
        diff_command=diff_command,
        run_verification=not bool(config.source_fix_commits),
    )

    claude_config_test = _phase_config(
        claude_config, config, wall_minutes=config.aux_wall_minutes
    )

    asyncio.run(claude_run(claude_config_test, [prompt.prompt()], tracker=tracker))

    ported = []
    if os.path.exists(manifest_abs):
        with open(manifest_abs) as f:
            ported = [line.strip() for line in f if line.strip()]
        log.info("Phase 0.5c: ported %d test files: %s", len(ported), ", ".join(ported))
    else:
        log.warning("Phase 0.5c: no manifest file produced — test port may have failed")

    state.ported_test_files = ported
    return ported


def _fix_diff_for_prompt(config: BugFixConfig, commit: str) -> str:
    """The fix diff a fused prompt carries (an overview when compact)."""
    if config.fused_compact_prompts:
        return _compact_fix_overview(config, commit)
    return _compute_fix_diff(config, commit)


def _run_fused_session(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    prompt: str,
    tracker,
    *,
    max_iterations: int | None = None,
    wrapup_at: int | None = None,
    wrapup_message: str = "",
    idle_turns: int | None = None,
    wall_minutes: int | None = None,
    wall_optimizations: bool | None = None,
    effort: str | None = None,
    profile: ModelProfile | None = None,
    tool_extra_paths: list[str] | None = None,
) -> None:
    """Run one fused agent session; always restore refs it may have moved.

    *tool_extra_paths* declares the out-of-worktree artifact paths (result
    and report files) the session's file tools may write; with path
    confinement on, everything else is worktree-only.
    """
    session_config = _phase_config(
        claude_config,
        config,
        wall_minutes=wall_minutes,
        wall_optimizations=wall_optimizations,
        effort=effort,
        profile=profile,
        tool_extra_paths=tool_extra_paths,
    )
    if max_iterations is not None or wrapup_at is not None or idle_turns is not None:
        session_config = replace(
            session_config,
            max_iterations=max_iterations,
            wrapup_at=wrapup_at,
            wrapup_message=wrapup_message,
            idle_turns=idle_turns,
        )
    try:
        asyncio.run(claude_run(session_config, [prompt], tracker=tracker))
    finally:
        _restore_protected_refs(config, state)


def _fused_artifact_dir(tracker) -> str:
    """Directory for fused-session reports and result files (outside the repo)."""
    output_dir = getattr(tracker, "_output_dir", "") if tracker else ""
    if not output_dir:
        return tempfile.mkdtemp(prefix="fused-")
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def _read_fused_result(path: str) -> dict:
    """Read a fused session's JSON result; an unusable file yields ``{}``.

    Sessions occasionally append prose or a second JSON block after the
    documented object ("Extra data: line N"). The first object is still the
    result the pipeline asked for, so a strict parse failure falls back to
    decoding that object; rejecting it costs a full retry and the legacy
    fallback (measured on PHP 8.3: 8,641 s, 62.7 M tokens).
    """
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        log.warning("Fused session: cannot read %s: %s", path, e)
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            log.warning("Fused session: no JSON object in %s", path)
            return {}
        try:
            data, _end = json.JSONDecoder().raw_decode(text[start:])
            log.warning(
                "Fused session: %s has trailing content after the JSON object; "
                "using the first object",
                path,
            )
        except json.JSONDecodeError as e:
            log.warning("Fused session: cannot read %s: %s", path, e)
            return {}
    return data if isinstance(data, dict) else {}


def _strings(value: object) -> list[str]:
    """The string entries of a JSON value (a non-list yields ``[]``)."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _triage_commands(value: object) -> list[str]:
    """A triage command field; a bare string is one command, not characters."""
    return [value] if isinstance(value, str) else _strings(value)


def _dicts(value: object) -> list[dict]:
    """The object entries of a JSON value (a non-list yields ``[]``)."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


# Deterministic test-file floor. Triage may add paths these patterns miss
# (golden files, fixtures); it may never remove this guarantee.
_TEST_PATTERNS = (
    "_test.",
    "test_",
    "tests/",
    "/test/",
    "testing/",
    "spec/",
    "_spec.",
    "testdata/",
)


def identify_test_files(seed_files: list[str]) -> list[str]:
    """Return seed files that look like test files based on naming patterns."""
    test_files = []
    for f in seed_files:
        lower = f.lower()
        basename = lower.rsplit("/", 1)[-1]
        # glibc keeps tests beside the code: tst-*.c, tst-*.sh, bug-*.c.
        if any(p in lower for p in _TEST_PATTERNS) or basename.startswith(
            ("test_", "tst_", "tst-", "bug-")
        ):
            test_files.append(f)
    return test_files


_TEST_DIR_PARTS = frozenset(
    {"test", "tests", "testdata", "expected", "fixtures", "golden"}
)


def _is_test_only_path(path: str) -> bool:
    """Unambiguous test path; unlike ``_is_test_path``, ``testing/`` is not
    enough (``src/testing/helpers.go`` is a production package)."""
    parts = path.lower().split("/")
    name = parts[-1]
    return (
        any(part in _TEST_DIR_PARTS for part in parts[:-1])
        # A project's own test-suite directory and conventions: sessions adapt
        # the fix's tests into whatever harness the target actually runs
        # (rsync's testsuite/*.test, PHP's *.phpt, bats suites).
        or any(part in ("testsuite", "test-suite", "testdata") for part in parts[:-1])
        or name.endswith((".test", ".phpt", ".bats", ".t"))
        or name.startswith(
            (
                "test_",
                "tst_",
                "tst-",
                "bug-",
                "spec_",
                # Test-runner entry points are part of the test tree: a fix's
                # new tests can require runner changes (PHP's run-tests.php).
                "runtest",
                "run-test",
                "run_test",
                # Standalone test programs (rsync's t_stub.c, t_acl.c, ...).
                "t_",
            )
        )
        or "_test." in name
        or "_spec." in name
    )


def _is_declared_test(path: str) -> bool:
    """A test path we accept from a session's own ``test_files`` list."""
    return _is_test_path(path) or (path.endswith(".sql") and "/sql/" in path)


def _is_test_path(path: str) -> bool:
    """True when a changed path is a test file or test fixture/golden output."""
    lower = path.lower()
    return (
        bool(identify_test_files([path]))
        or lower.startswith(("test/", "tests/"))
        or any(
            part in lower
            for part in ("/test/", "/tests/", "/expected/", "/fixtures/", "/golden/")
        )
        or "testdata/" in lower
    )


def _matches_any(path: str, patterns: list[str]) -> bool:
    """Glob or directory-prefix match, for triage's ``files_to_skip``."""
    for pattern in patterns:
        if path == pattern or fnmatch(path, pattern):
            return True
        if pattern.endswith(("/", "**")) and path.startswith(pattern.rstrip("*")):
            return True
    return False


def _planned_test_files(state: PipelineState) -> list[str]:
    """Test files to port: triage's judgement unioned with the seed floor.

    Both inputs are filtered to files the fix actually touches — triage
    naming a path outside the fix must not widen the port — and triage's
    ``files_to_skip`` still wins.
    """
    seed = list(state.seed)
    seed_set = set(seed)
    files_to_skip = _strings(state.triage_assessment.get("files_to_skip"))
    triage_tests = _strings(state.triage_assessment.get("test_files"))
    unexpected = [f for f in triage_tests if f not in seed_set]
    if unexpected:
        log.warning(
            "Triage listed test files outside the fix: %s — ignoring",
            ", ".join(unexpected[:5]),
        )
    merged = dict.fromkeys(triage_tests + identify_test_files(seed))
    return [f for f in merged if f in seed_set and not _matches_any(f, files_to_skip)]


def _read_report(path: str, limit: int = 20_000) -> str:
    """A session report, truncated for the dossier; empty when unreadable."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError as e:
        log.warning("Cannot read session report %s: %s", path, e)
        return ""
    return text[:limit] + ("\n[TRUNCATED]" if len(text) > limit else "")


def _discard_fused_session(repo: str, base_head: str) -> bool:
    """Drop a session's commits and edits so the caller can fall back."""
    reset = git_reset_hard(repo, base_head)
    clean = _run_git(repo, ["clean", "-fd"])
    if not reset.success or not clean.success:
        log.warning(
            "Could not discard fused session cleanly: %s",
            (reset.stderr or clean.stderr).strip()[:300],
        )
        return False
    return True


def _clean_new_untracked_paths(
    config: BugFixConfig, before: set[str] | None
) -> list[str]:
    """Remove untracked paths created after *before*; preserve the rest."""

    if before is None:
        return []
    repo = config.repo_path
    current = set(_untracked_paths(repo))
    new_paths = sorted(current - before)
    if not new_paths:
        return []
    log.warning(
        "Removing %d untracked path(s) created by the failed turbo/4a session: %s",
        len(new_paths),
        ", ".join(new_paths[:10]),
    )
    if not _run_git_pathspec_batches(config, ["clean", "-fd", "--"], new_paths):
        log.warning(
            "Could not remove every untracked path created by the failed session"
        )
    return new_paths


def _clean_untracked_fix_paths(config: BugFixConfig, commit: str) -> list[str]:
    """Remove only untracked paths that would block re-applying *commit*.

    A failed resolver or a build/test repair can leave untracked files behind
    after ``git reset --hard``.  A blanket ``git clean -fd`` would also delete
    the caller's unrelated untracked work, so this is scoped to paths the fix
    itself writes.  Paths are literal pathspecs: a filename such as
    ``test[0-9].txt`` must not glob-delete a pre-existing ``test1.txt``.
    """

    repo = config.repo_path
    status = git_status_porcelain_all(repo)
    if not status.success:
        return []
    untracked: set[str] = set()
    for line in status.stdout.splitlines():
        if not line.startswith("?? "):
            continue
        path, _rename_source = _porcelain_line_paths(line)
        if path:
            untracked.add(path)
    if not untracked:
        return []

    fix_paths = set(_git_lines(repo, "diff", "--name-only", f"{commit}^1", commit))
    blockers = sorted(untracked & fix_paths)
    if not blockers:
        return []
    log.warning(
        "Removing %d untracked path(s) that would block the re-pick: %s",
        len(blockers),
        ", ".join(blockers[:10]),
    )
    if not _run_git_pathspec_batches(config, ["clean", "-fd", "--"], blockers):
        log.warning("Could not remove every untracked path that blocks the re-pick")
    return blockers


def _protected_refs(repo: str, refs: tuple[str, ...]) -> dict[str, str]:
    """Snapshot the full refname and SHA of branches sessions must not move."""
    protected: dict[str, str] = {}
    for ref in refs:
        full = _run_git(repo, ["rev-parse", "--symbolic-full-name", ref])
        sha = _run_git(repo, ["rev-parse", ref])
        if full.success and sha.success and full.stdout.strip():
            protected[full.stdout.strip()] = sha.stdout.strip()
    return protected


def _restore_protected_refs(config: BugFixConfig, state: PipelineState) -> None:
    """Undo a session that checked out and committed on a protected branch.

    Sessions work on the worktree's detached HEAD. Committing while attached
    to the source or target branch moves that branch, which makes the
    candidate patch (format-patch against the target) empty.
    """
    repo = config.repo_path
    moved = []
    for ref, sha in state.protected_refs.items():
        current = _run_git(repo, ["rev-parse", "--verify", ref])
        if not current.success or current.stdout.strip() != sha:
            moved.append((ref, sha))
    if not moved:
        return
    # Detach HEAD in place: keeps the worktree and the session's commit.
    head = _run_git(repo, ["rev-parse", "HEAD"])
    if head.success and head.stdout.strip():
        _run_git(repo, ["update-ref", "--no-deref", "HEAD", head.stdout.strip()])
    for ref, sha in moved:
        log.warning("Session moved %s — restoring %s", ref, sha[:12])
        _run_git(repo, ["update-ref", ref, sha])


# The prompt only asks for prereq:/test-port:; fused-pre-red: is the pipeline's
# own leftovers commit, kept in this list so it is not reported as stray.
_PRE_RED_COMMIT_PREFIXES = ("prereq:", "test-port:", "fused-pre-red:")


def _session_test_files(repo: str, base_head: str) -> list[str]:
    """Test paths the session's ``test-port:`` commits add or modify.

    Patch carriers are unwrapped: in a dist-git repo the test lives inside the
    patch payload, not at the patch's own path.  Deletions are excluded, and a
    rename counts at its destination.  An unparsed carrier contributes no
    test path, so the ported-test floor stays conservative even though
    relatedness treats an unknown carrier as advisory.
    """
    files: list[str] = []
    for line in _git_lines(repo, "log", "--format=%H%x09%s", f"{base_head}..HEAD"):
        sha, _, subject = line.partition("\t")
        if not subject.startswith("test-port:"):
            continue
        paths = [entry for entry in _changed_paths(repo, sha) if entry[0][0] in "AMCR"]
        view = _effective_paths(
            repo,
            sha,
            {base for _s, base, _p in paths} | {p for _s, _b, p in paths},
        )
        for path in view.source:
            if (_is_test_path(path) or _is_declared_test(path)) and path not in files:
                files.append(path)
    return files


def _fix_content_applied(repo: str, base_head: str, commit: str) -> bool:
    """True when HEAD already carries the fix's production changes.

    Ancestry alone misses a cherry-picked fix (a copy, not an ancestor) that
    the session re-committed under an allowed prefix; that state makes RED
    unable to reproduce the bug. Test-only paths are excluded because the test
    port legitimately matches the fix there. Exact blob equality catches the
    verbatim copy; a large overlap of the fix's changed lines catches one that
    was lightly adapted.
    """
    changed = [fix_path for _status, _base, fix_path in _changed_paths(repo, commit)]
    production = [p for p in changed if not _is_test_only_path(p)]
    if not production:
        return False
    head_oids = _blob_oids(repo, [f"HEAD:{p}" for p in production])
    fix_oids = _blob_oids(repo, [f"{commit}:{p}" for p in production])
    if head_oids == fix_oids:
        return True
    fix_range = (
        f"{commit}^1..{commit}"
        if is_merge_commit(repo, commit)
        else f"{commit}^..{commit}"
    )
    fix_lines = _changed_payload_lines(repo, [fix_range, "--", *production])
    if not fix_lines:
        return False
    head_lines = _changed_payload_lines(repo, [f"{base_head}..HEAD", "--", *production])
    overlap = len(fix_lines & head_lines) / len(fix_lines)
    return overlap >= 0.5


def _validate_fused_pre_red(
    config: BugFixConfig,
    base_head: str,
    declared_tests: set[str] | None = None,
    leftovers: list[str] | None = None,
) -> list[str]:
    """Objections that make a pre-RED session unusable (empty means accept).

    The prompt states these rules; checking them keeps a session that ignored
    them from poisoning the RED check or the later resolution.
    """
    repo = config.repo_path
    commit = config.source_fix_commit
    problems: list[str] = []
    if git_is_ancestor(repo, commit, "HEAD"):
        problems.append("the main fix is already applied")
    elif _fix_content_applied(repo, base_head, commit):
        problems.append("the fix's production changes are already applied")
    subjects = _git_lines(repo, "log", "--format=%s", f"{base_head}..HEAD")
    stray = [s for s in subjects if not s.startswith(_PRE_RED_COMMIT_PREFIXES)]
    if stray:
        problems.append("commits outside prereq:/test-port/: " + "; ".join(stray[:5]))
    # The committing SHA is the ground truth, not the result file's claim.
    # Only a commit reachable from the fix but NOT from its first parent is
    # carried by `git diff <fix>^1 <fix>`; commits already on the first
    # parent are mainline and can be genuine external prerequisites.
    for subject in subjects:
        parts = subject.split()
        if (
            len(parts) >= 2
            and parts[0] == "prereq:"
            and len(parts[1]) >= 7
            and all(c in "0123456789abcdef" for c in parts[1])
            and git_is_ancestor(repo, parts[1], commit)
            and not git_is_ancestor(repo, parts[1], f"{commit}^1")
        ):
            problems.append(f"ported fix ancestor {parts[1][:12]} ({subject[:60]})")
    # A prefix is a claim; check what each session commit actually changed.
    # Oldest first so the leftovers commit can be judged against the paths the
    # test-port and prerequisite commits already claimed.
    test_port: set[str] = set()
    prereq_paths: set[str] = set()
    tests = {
        p
        for p in (declared_tests or set())
        & {p for _s, _b, p in _changed_paths(repo, commit)}
        if _is_declared_test(p)
    }

    def ok(path: str) -> bool:
        return not _is_strippable(repo, base_head, path)

    def is_test(path: str) -> bool:
        return _is_test_only_path(path) or path in tests

    def prereq_sha(subject: str) -> str | None:
        parts = subject.split()
        if (
            len(parts) > 1
            and len(parts[1]) >= 7
            and set(parts[1]) <= set("0123456789abcdef")
        ):
            return parts[1]
        return None

    for line in _git_lines(
        repo, "log", "--reverse", "--format=%H%x09%s", f"{base_head}..HEAD"
    ):
        sha, _, subject = line.partition("\t")
        paths = _changed_paths(repo, sha)
        sides = {b for _s, b, _p in paths} | {p for _s, _b, p in paths}
        view = _effective_paths(repo, sha, sides)
        if view.unparsed:
            # A patch format we do not understand is advisory: keep the work
            # and let build/test/review judge it.  A parsed production path is
            # still a hard rejection.
            log.warning(
                "Fused pre-RED: unparsed packaging carrier(s): %s",
                ", ".join(sorted(view.unparsed)[:5]),
            )
        if subject.startswith("test-port:"):
            bad = sorted(p for p in view.source if ok(p) and not is_test(p))
            if bad:
                problems.append(
                    "test-port commit changed non-test paths: " + ", ".join(bad[:5])
                )
            test_port |= view.source | view.packaging
        elif subject.startswith("prereq:"):
            prereq = prereq_sha(subject)
            allowed: set[str] = set()
            if prereq:
                for _s, base, path in _changed_paths(repo, prereq):
                    allowed |= {base, path}
            # Added files are adaptations of the ported prereq; modified or
            # deleted files must belong to the prereq's own diff. Test paths
            # are exempt: a session may need to carry a test-runner change
            # (e.g. runtests.sh) with the prerequisite, and test code cannot
            # smuggle production changes.
            bad = sorted(
                p
                for s, _b, p in paths
                if s[0] in "MD" and ok(p) and p not in allowed and not is_test(p)
            )
            if prereq and bad:
                problems.append(
                    f"prereq {prereq[:12]} changed paths outside its diff: "
                    + ", ".join(bad[:5])
                )
            prereq_paths |= view.source | view.packaging
        elif subject.startswith("fused-pre-red:"):
            bad = sorted(
                p
                for p in view.source
                if ok(p)
                and not is_test(p)
                and p not in test_port
                and p not in prereq_paths
            )
            if bad:
                problems.append(
                    "leftovers commit changed unclaimed production paths: "
                    + ", ".join(bad[:5])
                )
                if leftovers is not None:
                    leftovers.extend(bad)
    return problems


@dataclass(frozen=True)
class _FixPath:
    """One path the fix touches, with the target branch's state for it."""

    status: str  # git name-status letter: A, M, D, R, C, ...
    state: str  # "absent", "same" or "diverged" on the target
    path: str  # the fix's path (for a rename, the new path)
    moves: tuple[str, ...] = ()  # same-basename files on the target


def _blob_oids(repo: str, names: list[str]) -> list[str | None]:
    """Object ids for ``<ref>:<path>`` names, ``None`` where the path is missing.

    One ``git cat-file --batch-check`` process answers every name; a missing
    object prints ``<name> missing`` instead of an object id.
    """
    if not names:
        return []
    out = _run_git(
        repo, ["cat-file", "--batch-check"], input="\n".join(names) + "\n"
    ).stdout
    oids: list[str | None] = []
    for line in out.splitlines():
        words = line.split()
        oids.append(None if not words or words[-1] == "missing" else words[0])
    return oids


def _changed_paths(repo: str, commit: str) -> list[tuple[str, str, str]]:
    """``(status, base path, fix path)`` for every path ``commit`` changes.

    ``-z`` separates fields with NUL, so spaces and quotes in paths are safe;
    a rename or copy reports the old and new path, every other status repeats
    the same path. ``"M\0a.go\0R100\0old.go\0new.go\0"`` becomes
    ``[("M", "a.go", "a.go"), ("R", "old.go", "new.go")]``.
    """
    out = _run_git(
        repo, ["diff", "--name-status", "-z", "-M", f"{commit}^1", commit]
    ).stdout
    fields = iter(out.split("\0"))
    paths: list[tuple[str, str, str]] = []
    while (status := next(fields, None)) is not None:
        if not status:
            continue
        base = next(fields, None)
        if base is None:
            break
        fix_path = next(fields, None) if status[0] in "RC" else base
        if fix_path is None:
            break
        paths.append((status[0], base, fix_path))
    return paths


def _repo_build_rel(repo: str, build_dir: str | None) -> str:
    """Repo-relative build dir ("" when not a strict subdir).

    ``build_dir`` is often relative ("build", "."), so resolve it against the
    repository, never the process CWD.
    """
    repo_real = os.path.realpath(repo)
    target = build_dir or repo_real
    if not os.path.isabs(target):
        target = os.path.join(repo_real, target)
    rel = os.path.relpath(os.path.realpath(target), repo_real)
    if rel in ("", ".") or rel.startswith(".."):
        return ""
    return rel.rstrip("/")


def _stage_session_leftovers(config: BugFixConfig) -> None:
    """Stage the session's leftovers, excluding its in-repo build tree.

    Build artifacts are not part of the port; staging them bloats the
    leftovers commit (glibc: 16,364 paths) and forces a later strip.
    """
    repo = config.repo_path
    rel = _repo_build_rel(repo, config.build_dir)
    if rel:
        _run_git(repo, ["add", "-A", "--", ".", f":(exclude){rel}"])
    else:
        _run_git(repo, ["add", "-A"])


def _salvage_pre_red_leftovers(
    config: BugFixConfig, base_head: str, leftovers: list[str]
) -> bool:
    """Drop unclaimed paths from the leftovers commit instead of the session.

    Build output committed by a session reads as an unclaimed production
    change and would discard the whole session to the legacy fallback (glibc:
    1,871 s / 5.8 M tokens). Rewinding only that commit and restoring the
    paths to *base_head* keeps the legitimate port. False when the leftovers
    commit is not HEAD, so earlier session commits still fall back.
    """
    repo = config.repo_path
    head_subject = _git_lines(repo, "log", "-1", "--format=%s")
    if not head_subject or not head_subject[0].startswith("fused-pre-red:"):
        return False
    if _run_git(repo, ["reset", "--soft", "HEAD^"]).exit_code != 0:
        return False
    # One git call per class: a build that ran in the session can leave
    # hundreds of artifacts, and a per-path `git rm` costs seconds each.
    restore = [p for p in leftovers if git_cat_file_exists(repo, base_head, p)]
    remove = [p for p in leftovers if p not in set(restore)]
    if restore:
        _run_git(repo, ["checkout", base_head, "--", *restore])
    if remove:
        _run_git(repo, ["rm", "-f", "--ignore-unmatch", "--", *remove])
    _stage_session_leftovers(config)
    if _run_git(repo, ["diff", "--cached", "--quiet"]).exit_code != 0:
        git_commit(
            repo,
            f"fused-pre-red: commit remaining pre-RED changes for {config.issue_id}",
        )
    return True


@dataclass(frozen=True)
class _EffectivePaths:
    """Changed paths after unwrapping packaging patch carriers."""

    source: frozenset[str]
    packaging: frozenset[str]
    unparsed: frozenset[str]


def _effective_paths(repo: str, ref: str, paths: Iterable[str]) -> _EffectivePaths:
    """Expand patch carriers in *paths* using their content at *ref*.

    A carrier's payload is the effective change; a spec file only packages it.
    An unparsable carrier is reported so callers can keep the work and warn,
    rather than treating an unfamiliar patch format as production code.
    """
    source: set[str] = set()
    packaging: set[str] = set()
    unparsed: set[str] = set()
    for path in paths:
        if is_patch_carrier(path):
            packaging.add(path)
            content = _git_blob(repo, ref, path) or ""
            touched = carrier_paths(content)
            if touched:
                source.update(touched)
            else:
                unparsed.add(path)
        elif is_packaging_path(path):
            packaging.add(path)
        else:
            source.add(path)
    return _EffectivePaths(frozenset(source), frozenset(packaging), frozenset(unparsed))


def _changed_packaging_paths(repo: str, diff_range: str) -> list[str]:
    """Packaging carriers changed by *diff_range* (for gates and dossier)."""
    return [
        path
        for path in _git_lines(repo, "diff", "--name-only", diff_range)
        if is_packaging_path(path)
    ]


def _packaging_only(changed_files: list[str]) -> bool:
    """True when every changed file packages source instead of being source."""
    return bool(changed_files) and all(
        is_packaging_path(path) for path in changed_files
    )


_TEST_TOP_DIRS = frozenset(
    {"test", "tests", "testdata", "expected", "fixtures", "golden"}
)


def _is_test_top_dir(name: str) -> bool:
    """Top-level directory names that hold tests, including derived names."""
    lower = name.lower()
    if lower in _TEST_TOP_DIRS:
        return True
    return any(
        part in {"test", "tests", "testing"} or part.endswith("tests")
        for part in re.split(r"[-_.]", lower)
        if part
    )


def _repo_has_packaging(repo: str, ref: str) -> bool:
    """True when the checked-in top level carries a spec or patch stack."""
    return any(
        is_packaging_marker(path)
        for path in _git_lines(repo, "ls-tree", "--name-only", ref)
    )


def _pre_red_packaging_mode(
    repo: str, base_head: str, untracked: Iterable[str]
) -> bool:
    """A real packaging checkout, not a source repo with a stray patch file."""
    if _repo_has_packaging(repo, base_head) or _repo_has_packaging(repo, "HEAD"):
        return True
    return any(is_packaging_marker(path.split("/", 1)[0]) for path in untracked)


def _untracked_paths(repo: str) -> list[str]:
    """Untracked, non-ignored files, one path per entry (spaces are safe)."""
    out = _run_git(repo, ["ls-files", "--others", "--exclude-standard", "-z"]).stdout
    return [path for path in out.split("\0") if path]


def _packaging_build_output_paths(
    repo: str, base_ref: str, paths: Iterable[str]
) -> set[str]:
    """Paths introduced by a packaging build: extracted trees, RPMs, logs.

    A source tarball unpacked by ``%prep`` and the RPM build tree are new
    top-level content in a dist-git checkout.  Test files inside that extracted
    tree are build input, not the session's test port; only a root-level test
    file or a test directory that itself is top-level is kept.
    """
    top = set(_git_lines(repo, "ls-tree", "--name-only", base_ref))
    if not any(is_packaging_marker(entry) for entry in top):
        return set()
    build_output: set[str] = set()
    for path in paths:
        top_dir = path.split("/", 1)[0]
        if top_dir in top:
            continue
        if path == top_dir and is_packaging_path(path):
            continue
        if is_packaging_marker(top_dir) or _is_test_top_dir(top_dir):
            continue
        if path == top_dir and _is_test_path(path):
            continue
        build_output.add(path)
    return build_output


def _path_states(repo: str, target_ref: str, commit: str) -> list[_FixPath]:
    """Classify every path the fix touches against the target branch.

    Compares the target's blob with the fix's base blob (``commit^1``, or the
    added blob for a path the fix creates) and records same-basename files on
    the target as move hints for paths the target lacks.
    """
    changed = _changed_paths(repo, commit)
    target_oids = _blob_oids(repo, [f"{target_ref}:{path}" for _, _, path in changed])
    base_oids = _blob_oids(
        repo,
        [
            f"{commit}:{path}" if status == "A" else f"{commit}^1:{base}"
            for status, base, path in changed
        ],
    )
    by_basename: dict[str, list[str]] = {}
    for path in _git_lines(repo, "ls-tree", "-r", "--name-only", target_ref):
        by_basename.setdefault(os.path.basename(path), []).append(path)

    states: list[_FixPath] = []
    for (status, _base, path), target_oid, base_oid in zip(
        changed, target_oids, base_oids, strict=False
    ):
        if target_oid is None:
            state = "absent"
        elif target_oid == base_oid:
            state = "same"
        else:
            state = "diverged"
        moves: tuple[str, ...] = ()
        if state == "absent" and status != "A":
            others = [
                candidate
                for candidate in by_basename.get(os.path.basename(path), [])
                if candidate != path
            ]
            moves = tuple(others[:3])
        states.append(_FixPath(status, state, path, moves))
    return states


def _dependency_root(path: str) -> str:
    """Prefix under which dependency-tree paths are collapsed in the facts.

    ``vendor/github.com/x/y/z.go`` -> ``vendor/github.com/x/``;
    ``internal/third_party/selinux/a.go`` -> ``internal/third_party/``;
    an ordinary source path -> ``""`` (listed individually).
    """
    if path.startswith("vendor/"):
        depth = 3
    elif path.startswith(("staging/", "third_party/", "internal/third_party/")):
        depth = 2
    else:
        return ""
    return "/".join(path.split("/")[:depth]) + "/"


def _render_facts_line(item: _FixPath) -> str:
    """One ``status state path`` facts line, with the move hint when there is one."""
    hint = ""
    if item.moves:
        hint = f"  [same name on target: {', '.join(item.moves)}]"
    return f"    {item.status} {item.state:8} {item.path}{hint}"


def _render_facts_section(lines: list[str], title: str, items: list[_FixPath]) -> None:
    """Append one facts section, collapsing dependency trees into a count."""
    lines.append(f"  {title}")
    if not items:
        lines.append("    (none)")
        return
    grouped: dict[tuple[str, str, str], list[_FixPath]] = {}
    for item in items:
        root = _dependency_root(item.path)
        if root:
            grouped.setdefault((item.status, item.state, root), []).append(item)
        else:
            lines.append(_render_facts_line(item))
    # Sorted so the block is stable regardless of the diff's path order.
    for (_status, _state, root), group in sorted(grouped.items()):
        if len(group) == 1:
            lines.append(_render_facts_line(group[0]))
        else:
            first = group[0]
            lines.append(
                f"    {first.status} {first.state:8} {root} ({len(group)} paths)"
            )


def _pre_red_facts(repo: str, target_ref: str, commit: str) -> tuple[str, bool]:
    """Render the deterministic facts block for the fused pre-RED prompt.

    The pre-RED agent must decide what to port, what to adapt and what the
    target already provides. This function answers the mechanical part from
    git alone: the commits the fix carries (already inside its diff, never
    port them), the patch size, and for every path the fix touches what the
    target has there — ``absent`` (no such path), ``same`` (bytes equal the
    fix's base, so its hunks apply as written) or ``diverged``.

    An absent path that existed in the base is either a missing package (port
    it as a prerequisite) or a file the target keeps under another name. When
    the target has a file with the same basename, it is printed as a
    ``[same name on target: ...]`` hint; the agent compares the API before
    treating it as a move.

    Example::

        `1a2b3c4d5e6f` is a merge; 2 commit(s) are carried inside the patch (reachable from the fix, not from `1a2b3c4d5e6f^1`). Never port them:
        Patch: 3 files changed, 42 insertions(+), 7 deletions(-).

        Target state per path (base = `1a2b3c4d5e6f^1`):
          supplied by the patch (the target lacks them; do not port):
            A absent   pkg/guard.go
          present in the base but missing on the target (same-name hints list possible moves; compare the API):
            M absent   lib/old/guard.go  [same name on target: lib/guard.go]
          identical on target and base (the fix's hunks apply cleanly; no inspection):
            M same     README.md
          diverged from the base (adaptation likely):
            M diverged pkg/server.go

    Returns the block and whether a pre-RED build is worth running: only a
    genuine missing package (absent, not added by the fix, no hint) can make
    the target stop compiling.
    """
    states = _path_states(repo, target_ref, commit)
    carried = _git_lines(repo, "rev-list", "--oneline", commit, f"^{commit}^1")
    shortstat = _git_lines(repo, "diff", "--shortstat", f"{commit}^1", commit)
    parents = _git_lines(repo, "rev-list", "--parents", "-n", "1", commit)
    kind = "merge" if parents and len(parents[0].split()) > 2 else "single commit"

    lines = [
        f"`{commit[:12]}` is a {kind}; {len(carried)} commit(s) are carried inside "
        f"the patch (reachable from the fix, not from `{commit}^1`). Never port them:",
    ]
    lines += [f"  - {entry}" for entry in carried[:40]]
    if len(carried) > 40:
        lines.append(f"  ... and {len(carried) - 40} more")
    lines.append(f"Patch: {shortstat[0].strip() if shortstat else 'no diff'}.")
    lines.append("")
    lines.append(f"Target state per path (base = `{commit}^1`):")
    _render_facts_section(
        lines,
        "supplied by the patch (the target lacks them; do not port):",
        [item for item in states if item.state == "absent" and item.status == "A"],
    )
    _render_facts_section(
        lines,
        "present in the base but missing on the target (same-name hints list "
        "possible moves; compare the API):",
        [
            item
            for item in states
            if item.state == "absent" and item.status not in ("A", "D")
        ],
    )
    _render_facts_section(
        lines,
        "identical on target and base (the fix's hunks apply cleanly; no inspection):",
        [item for item in states if item.state == "same"],
    )
    _render_facts_section(
        lines,
        "diverged from the base (adaptation likely):",
        [item for item in states if item.state == "diverged"],
    )
    needs_build = any(
        item.state == "absent" and item.status not in ("A", "D") and not item.moves
        for item in states
    )
    return "\n".join(lines), needs_build


_TRANSIENT_SESSION_MARKERS = (
    "timeout",
    "timed out",
    "connection",
    "rate limit",
    "overloaded",
    "temporarily",
    "unexpected eof",
    "reset by peer",
    "truncated",
)
# Status codes must stand alone: a context-overflow message reporting 500000
# tokens must not be mistaken for a retryable 5xx.
_TRANSIENT_STATUS_RE = re.compile(r"\b(?:429|5\d\d)\b")


def _transient_session_error(error: Exception) -> bool:
    """True for provider/transport failures a second attempt can survive."""
    text = str(error).lower()
    if any(marker in text for marker in _TRANSIENT_SESSION_MARKERS):
        return True
    return bool(_TRANSIENT_STATUS_RE.search(text))


def _deterministic_pre_red(
    config: BugFixConfig,
    state: PipelineState,
    tracker,
    base_head: str,
    result_path: str,
    report_path: str,
) -> dict | None:
    """Port the fix's test files verbatim, skipping the LLM pre-RED session.

    When every production path the fix changes is byte-identical on the target
    and the tests are identical or added by the fix, there is nothing to plan
    or adapt; Phase 1's RED check still validates the port. Returns the
    assessment, or None so the session runs.
    """
    repo = config.repo_path
    commit = config.source_fix_commit
    if not commit or config.source_fix_commits:
        return None
    # Without a test command Phase 1 cannot validate RED, so the lane's
    # "no session needed" claim would rest on nothing.
    if not (config.test_command or "").strip():
        return None
    if git_is_ancestor(repo, commit, "HEAD") or _fix_content_applied(
        repo, base_head, commit
    ):
        return None
    # Packaging carriers need the session's plumbing.
    if _repo_has_packaging(repo, "HEAD"):
        return None
    states = _path_states(repo, config.target_branch, commit)
    if not states:
        return None
    declared = set(identify_test_files(state.seed))
    tests = [
        item
        for item in states
        if _is_test_only_path(item.path)
        or _is_declared_test(item.path)
        or item.path in declared
    ]
    others = [item for item in states if item not in tests]
    if not tests:
        return None
    # Modified tests must apply as written; production paths are resolution's
    # job. Verbatim means all production paths are already identical.
    verbatim = all(item.state == "same" for item in others)
    if not verbatim and not config.pre_red_fast_tests:
        return None
    # From here the lane mutates the worktree and index; every decline must
    # leave the tree exactly as it found it, or the fused session starts on
    # a dirty tree. Snapshot what the touched paths and the staged set look
    # like and restore them on the way out.
    staged_patch = _run_git(repo, ["diff", "--cached", "--binary"]).stdout
    saved_worktree: dict[str, bytes | None] = {}
    for item in tests:
        p = os.path.join(repo, item.path)
        saved_worktree[item.path] = Path(p).read_bytes() if os.path.isfile(p) else None

    def rollback_lane() -> None:
        if git_rev_parse(repo, "HEAD") != base_head:
            _run_git(repo, ["reset", "-q", "--mixed", base_head])
        else:
            _run_git(repo, ["reset", "-q"])
        for path, blob in saved_worktree.items():
            fp = Path(os.path.join(repo, path))
            if blob is None:
                if fp.is_file():
                    fp.unlink()
                _run_git(repo, ["rm", "-q", "--cached", "--ignore-unmatch", "--", path])
            else:
                fp.write_bytes(blob)
        if staged_patch.strip():
            _run_git(repo, ["apply", "--cached", "--binary", "-"], input=staged_patch)

    ported_by_patch: list[str] = []
    for item in tests:
        if item.state == "absent" and item.status[0] in "RC":
            # A rename with target-side bytes is not a verbatim port; an
            # earlier iteration may already have applied a patch.
            rollback_lane()
            return None
        if item.state == "same" or (item.status == "A" and item.state == "absent"):
            continue
        if verbatim:
            return None
        patch = _run_git(repo, ["diff", f"{commit}^1", commit, "--", item.path]).stdout
        check = _run_git(repo, ["apply", "--check", "-"], input=patch)
        if not check.success:
            rollback_lane()
            return None
        applied = _run_git(repo, ["apply", "-"], input=patch)
        if not applied.success:
            rollback_lane()
            return None
        ported_by_patch.append(item.path)
    for item in tests:
        if item.path in set(ported_by_patch):
            continue
        if not _run_git(repo, ["checkout", commit, "--", item.path]).success:
            log.warning("Deterministic pre-RED: checkout of %s failed", item.path)
            rollback_lane()
            return None
    if not _run_git(repo, ["add", "--", *[item.path for item in tests]]).success:
        log.warning("Deterministic pre-RED: staging the test port failed")
        rollback_lane()
        return None
    staged = _git_lines(repo, "diff", "--name-only", "--cached")
    intended = {item.path for item in tests}
    # A pre-existing staged change must not ride along under test-port:.
    if not staged or not set(staged) <= intended:
        if staged:
            log.warning(
                "Deterministic pre-RED: staged paths outside the fix's tests "
                "(%s) — running the fused session",
                ", ".join(set(staged) - intended),
            )
        rollback_lane()
        return None
    if not _run_git(
        repo, ["commit", "--no-verify", "-m", f"test-port: {config.issue_id}"]
    ).success:
        log.warning("Deterministic pre-RED: test-port commit failed")
        rollback_lane()
        return None
    changed = set(_git_lines(repo, "diff", "--name-only", base_head, "HEAD"))
    tests_ported = [item.path for item in tests if item.path in changed]
    if not tests_ported:
        log.warning(
            "Deterministic pre-RED: test checkout produced no committed change "
            "— running the fused session"
        )
        rollback_lane()
        return None
    assessment = {
        # The lane exists to port a fix's regression tests, so bug-fix is the
        # correct classification for Phase 1's RED logic: a ported test that
        # passes on the unmodified target must reach Phase 1.5 triage, not be
        # waved through as "feature/refactor, RED not applicable". The
        # completeness check is unaffected either way: files_to_skip is empty.
        "commit_type": "bug-fix",
        "files_to_skip": [],
        "regeneration_commands": [],
        "lint_commands": [],
        "verification_commands": [config.test_command] if config.test_command else [],
        "estimated_difficulty": "EASY",
        "recommendation": "PROCEED",
        "priority_files": [item.path for item in states],
        "reasoning": (
            "Deterministic pre-RED lane, "
            + (
                "verbatim: every production path the fix changes is "
                "byte-identical on the target"
                if verbatim
                else "test port: the fix's test patch applied cleanly onto "
                "diverged production paths (their adaptation is "
                "resolution's job)"
            )
            + "; the test files were ported without a session. Commit type "
            "and prerequisites were not assessed by this lane — the build "
            "and verification gates remain the backstop."
        ),
        "prerequisites": [],
        "test_files": tests_ported,
        "tests_ported": tests_ported,
    }
    with open(result_path, "w") as fh:
        json.dump(assessment, fh, indent=2)
    with open(report_path, "w") as fh:
        fh.write(
            "# Deterministic pre-RED\n\n"
            + assessment["reasoning"]
            + "\n\nTests ported:\n"
            + "".join(f"- {path}\n" for path in tests_ported)
        )
    state.triage_assessment = assessment
    state.ported_test_files = tests_ported
    state.priority_files = assessment["priority_files"] or state.allowed_modules
    if state.dossier:
        state.dossier.add(
            "Semantic triage (deterministic pre-RED)",
            json.dumps(assessment, indent=2),
            "Phase 0.5 deterministic fast path",
        )
    if tracker:
        tracker.record_gate(
            "pre_red_mode",
            "deterministic_verbatim" if verbatim else "deterministic_test_port",
        )
        tracker.record_gate("test_files_ported", str(len(tests_ported)))
        tracker.record_gate("prerequisites_ported", "0")
    log.info(
        "Phase 0.5: deterministic pre-RED (%s) — ported %d test file(s), "
        "no session needed",
        "verbatim" if verbatim else "test patch applied",
        len(tests_ported),
    )
    return assessment


def _run_fused_pre_red(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
) -> dict | None:
    """One session for triage, prerequisite discovery and the test port.

    Returns the triage assessment on success, or None so the caller runs the
    separate Phase 0.5/0.5b/0.5c functions.
    """
    repo = config.repo_path
    commit = config.source_fix_commit
    base_head = git_rev_parse(repo, "HEAD")
    dossier_mark = len(state.dossier.items) if state.dossier else None

    def reject_attempt() -> None:
        if dossier_mark is not None and state.dossier is not None:
            del state.dossier.items[dossier_mark:]

    output_dir = _fused_artifact_dir(tracker)
    result_path = os.path.join(output_dir, FUSED_PRE_RED_RESULT_FILE)
    report_path = os.path.join(output_dir, FUSED_PRE_RED_REPORT_FILE)

    fast = _deterministic_pre_red(
        config, state, tracker, base_head, result_path, report_path
    )
    if fast is not None:
        return fast

    facts, needs_build = _pre_red_facts(repo, config.target_branch, commit)
    prompt = FusedPreRedPrompt(
        context=create_context_str(claude_config, config),
        fix_diff=_fix_diff_for_prompt(config, commit),
        source_branch=config.source_branch,
        target_branch=config.target_branch,
        fix_commit=commit,
        base_head=base_head,
        build_command=config.build_command,
        test_command=config.test_command,
        seed_files=state.seed,
        result_path=result_path,
        report_path=report_path,
        facts=facts,
        skip_build=not needs_build,
        external_context_section=_external_context_section(config, "triage"),
    )
    log.info(
        "Phase 0.5+0.5b+0.5c — fused pre-RED session (%d seed files)", len(state.seed)
    )

    def usable_result() -> dict:
        result = _read_fused_result(result_path)
        triage = result.get("triage")
        if not isinstance(triage, dict) or not triage:
            # A session may write the result into the worktree despite the path.
            result = _read_fused_result(os.path.join(repo, FUSED_PRE_RED_RESULT_FILE))
            triage = result.get("triage")
        return result if isinstance(triage, dict) and triage else {}

    attempts = max(1, config.pre_red_attempts or 1)

    def record_retry(reason: str) -> None:
        if tracker:
            tracker.record_gate("pre_red_retry", reason)
        if state.dossier:
            state.dossier.add("Fused pre-RED retry", reason, "Phase 0.5 fused pre-RED")

    result: dict = {}
    # A session that dies or forgets its result file is a model flake; the
    # legacy fallback it triggers can cost an hour, so retry it first.
    for attempt in range(attempts):
        Path(result_path).unlink(missing_ok=True)
        Path(repo, FUSED_PRE_RED_RESULT_FILE).unlink(missing_ok=True)
        try:
            _run_fused_session(
                config,
                claude_config,
                state,
                prompt.prompt(),
                tracker,
                wall_minutes=config.pre_red_wall_minutes,
                wall_optimizations=False,
                tool_extra_paths=[result_path, report_path],
            )
        except Exception as e:
            _discard_fused_session(repo, base_head)
            reject_attempt()
            retry = attempt + 1 < attempts and _transient_session_error(e)
            if retry:
                log.warning(
                    "Fused pre-RED session failed transiently (%s); retrying "
                    "(attempt %d/%d)",
                    e,
                    attempt + 2,
                    attempts,
                )
                record_retry(f"session error: {e}")
                continue
            # Deterministic failures would fail again; go straight to fallback.
            log.warning("Fused pre-RED session failed (%s)", e)
            return None
        result = usable_result()
        if result:
            break
        _discard_fused_session(repo, base_head)
        reject_attempt()
        if attempt + 1 < attempts:
            log.warning(
                "Fused pre-RED: no usable triage result at %s; retrying "
                "(attempt %d/%d)",
                result_path,
                attempt + 2,
                attempts,
            )
            record_retry("no usable triage result")
            continue
        log.warning(
            "Fused pre-RED: no usable triage result after %d attempt(s) — "
            "falling back",
            attempts,
        )
        return None
    triage = result["triage"]
    if tracker:
        tracker.record_gate("pre_red_mode", "fused")

    # Session artifacts must not be committed; leftover edits are the session's
    # own changes and must reach the RED check as a commit.
    for name in (
        FUSED_PRE_RED_RESULT_FILE,
        FUSED_PRE_RED_REPORT_FILE,
        SEMANTIC_TRIAGE_FILE,
    ):
        Path(repo, name).unlink(missing_ok=True)
    if git_status_porcelain(repo):
        untracked = _untracked_paths(repo)
        packaging = _pre_red_packaging_mode(repo, base_head, untracked)
        if packaging:
            # A dist-git build unpacks the source tarball into the repo.  That
            # tree is build input, not session work: stage only tracked edits
            # and top-level test/packaging carriers, so the leftovers commit
            # does not turn the extracted tree into "production paths".
            build_output = _packaging_build_output_paths(repo, base_head, untracked)
            declared = set(_strings(result.get("test_files"))) | set(
                identify_test_files(state.seed)
            )
            stage = [
                path
                for path in untracked
                if path not in build_output
                and (
                    is_packaging_path(path)
                    or _is_test_path(path)
                    or _is_declared_test(path)
                    or path in declared
                )
            ]
            _run_git(repo, ["add", "-u"])
            if stage and not _run_git_pathspec_batches(config, ["add", "--"], stage):
                log.warning(
                    "Fused pre-RED: could not stage leftover test/packaging files"
                )
        else:
            _stage_session_leftovers(config)
        if _run_git(repo, ["diff", "--cached", "--quiet"]).exit_code != 0:
            git_commit(
                repo,
                f"fused-pre-red: commit remaining pre-RED changes for {config.issue_id}",
            )
    # Validate after the leftovers commit: uncommitted production edits must
    # not slip past the "fix already applied" checks. The session's declared
    # tests count as test paths even when naming patterns do not (SQL pairs).
    declared_tests = set(_strings(result.get("test_files"))) | set(
        identify_test_files(state.seed)
    )
    leftovers: list[str] = []
    problems = _validate_fused_pre_red(
        config, base_head, declared_tests, leftovers=leftovers
    )
    if (
        problems
        and leftovers
        and all(
            p.startswith("leftovers commit changed unclaimed production paths:")
            for p in problems
        )
        and _salvage_pre_red_leftovers(config, base_head, leftovers)
    ):
        log.warning(
            "Fused pre-RED: dropped %d unclaimed path(s) from the leftovers "
            "commit instead of discarding the session: %s",
            len(leftovers),
            ", ".join(leftovers[:5]),
        )
        if state.dossier:
            state.dossier.add(
                "Fused pre-RED leftovers dropped",
                "\n".join(leftovers[:20]),
                "Phase 0.5 fused pre-RED salvage",
            )
        leftovers: list[str] = []
    problems = _validate_fused_pre_red(
        config, base_head, declared_tests, leftovers=leftovers
    )
    if problems:
        if tracker:
            tracker.record_gate("pre_red_reject", "; ".join(problems)[:300])
        log.warning(
            "Fused pre-RED session rejected (%s) — falling back", "; ".join(problems)
        )
        _discard_fused_session(repo, base_head)
        reject_attempt()
        return None
    carriers = _changed_packaging_paths(repo, f"{base_head}..HEAD")
    if carriers:
        log.info(
            "Fused pre-RED: change delivered via %d packaging carrier(s)",
            len(carriers),
        )
        if tracker:
            tracker.record_gate("pre_red_carrier", "packaging")
        if state.dossier:
            state.dossier.add(
                "Packaging-carried pre-RED change",
                "\n".join(carriers[:20]),
                "Phase 0.5+0.5b+0.5c fused session",
            )

    _strip_or_escalate(config, state, base_head, "Phase 0.5 fused pre-RED")

    # Attribute tests before the strip: squashing the session's commits would
    # otherwise lose the test-port subjects and silently fall back to the
    # session's self-reported list.
    session_tests = _session_test_files(repo, base_head)
    tests_ported = session_tests or _strings(result.get("tests_ported"))
    # The leftovers commit can still carry force-added scratch; apply the same
    # strip the resolver path uses.
    stripped = _strip_session_scratch(
        repo, base_head, keep=set(state.seed), build_dir=config.build_dir
    )
    if stripped is None:
        log.warning("Fused pre-RED: could not strip session scratch — falling back")
        _discard_fused_session(repo, base_head)
        reject_attempt()
        return None
    if stripped:
        dropped = set(stripped)
        tests_ported = [f for f in tests_ported if f not in dropped]
        if state.dossier:
            state.dossier.add(
                "Build scratch stripped from fused pre-RED commit",
                "\n".join(stripped[:50]),
                "Phase 0.5+0.5b+0.5c fused session",
            )

    triage = dict(triage)
    triage["test_files"] = _strings(result.get("test_files"))
    triage["prerequisites"] = _dicts(result.get("prerequisites"))
    state.triage_assessment = triage
    planned = _planned_test_files(state)
    # Even if triage skips every planned path, the seed's test files still
    # require a ported test: skipping cannot remove the floor entirely.
    expected = planned or identify_test_files(state.seed)
    # A planned path only counts when it still exists at HEAD: deleting the
    # regression test must not satisfy the floor.  Effective test paths from a
    # carrier payload live inside the patch, not at a worktree path.
    changed = set(
        _git_lines(repo, "diff", "--name-only", "--diff-filter=d", base_head, "HEAD")
    )
    reported = _strings(result.get("tests_ported"))
    ported = list(
        dict.fromkeys(
            tests_ported
            + [p for p in reported if p in changed]
            + [p for p in planned if p in changed]
        )
    )
    if expected and not any(
        _is_test_path(f) or _is_declared_test(f) or _is_test_only_path(f)
        for f in ported
    ):
        log.warning(
            "Fused pre-RED: no regression test was ported (planned %s) — falling back",
            ", ".join(expected[:5]),
        )
        _discard_fused_session(repo, base_head)
        reject_attempt()
        return None
    uncovered = [p for p in planned if p not in set(ported)]
    if uncovered:
        # Adapted/renamed tests are legitimate; removal of the port is not.
        # In a packaging repo the payload paths differ from the fix's paths.
        (log.info if carriers else log.warning)(
            "Fused pre-RED: planned tests %s: %s",
            "carried inside packaging patch" if carriers else "adapted or renamed",
            ", ".join(uncovered[:5]),
        )
    tests_ported = ported
    failed = [
        str(p.get("symbol", "?"))
        for p in triage["prerequisites"]
        if p.get("decision") == "failed"
    ]
    unexpected = [t for t in tests_ported if t not in state.seed]
    if unexpected:
        (log.info if carriers else log.warning)(
            "Fused pre-RED: ported tests outside the fix's file set: %s",
            ", ".join(unexpected[:5]),
        )

    state.ported_test_files = tests_ported
    priority = triage.get("priority_files")
    state.priority_files = (
        priority if isinstance(priority, list) else state.allowed_modules
    )
    state.failed_prerequisites.extend(failed)

    if state.dossier:
        state.dossier.add(
            "Semantic triage (fused pre-RED)",
            json.dumps(triage, indent=2),
            "Phase 0.5+0.5b+0.5c fused session",
        )
        state.dossier.add(
            "Prerequisites (fused pre-RED)",
            json.dumps(triage["prerequisites"], indent=2),
            "Phase 0.5+0.5b+0.5c fused session",
        )
        state.dossier.add(
            "Test port (fused pre-RED)",
            "\n".join(tests_ported) if tests_ported else "no tests ported",
            "Phase 0.5+0.5b+0.5c fused session",
        )
        report = _read_report(report_path)
        state.dossier.add(
            "Fused pre-RED session report",
            report if report.strip() else f"No report produced at {report_path}",
            "Phase 0.5+0.5b+0.5c fused session",
        )

    if tracker:
        ported_count = sum(
            1 for p in triage["prerequisites"] if p.get("decision") == "ported"
        )
        tracker.record_gate("prerequisites_ported", str(ported_count))
        tracker.record_gate("test_files_ported", str(len(tests_ported)))
        if failed:
            tracker.record_gate("prerequisites_failed", str(len(failed)))
        build = result.get("build")
        if isinstance(build, dict):
            tracker.record_gate("pre_red_build_exit", str(build.get("exit_code", "?")))
    return triage


def phase_1_baseline_and_red(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    skip_tests: bool = False,
) -> None:
    """Capture comprehensive baseline on the clean target branch before any changes.

    Runs build, test, and all lint/verification commands discovered by triage.
    Stores results so Phase 4+ can distinguish regressions from pre-existing failures.

    The commands run here are verification commands like any other: whatever
    they leave in the tree is discarded afterwards (see ``_discard_verification_dirt``)
    so the pre-cherry-pick cleanup commit — and with it the candidate patch —
    never carries baseline build/test output.
    """
    baseline = _worktree_snapshot(config)
    with _discarding_verification_dirt(config, baseline, state, "Phase 1 baseline"):
        # Step 1: Build baseline
        if config.build_command:
            build_exit, build_output = capture_output(
                [config.build_command],
                config.build_dir,
                timeout=config.command_timeout,
            )
            state.baseline_build_exit = build_exit
            state.baseline_build_output = build_output
            if build_exit == 0:
                log.info("Baseline build: PASSED")
            else:
                log.warning(
                    "Baseline build: FAILED (exit %d) — target branch has "
                    "pre-existing build issues",
                    build_exit,
                )
        else:
            log.info("Baseline build: skipped (no build command)")

        # Step 2: Test baseline (existing logic)
        if config.test_command and skip_tests:
            log.info(
                "Baseline test: skipped (commit-series mode; tests run after "
                "the final commit is ported)"
            )
        elif config.test_command:
            red_exit, red_output = capture_output(
                [config.test_command],
                config.build_dir,
                timeout=config.command_timeout,
            )

            state.baseline_test_exit = red_exit
            state.baseline = parse_test_failures(red_output, "")
            is_bugfix = (
                state.triage_assessment.get("commit_type", "").lower() in _BUGFIX_TYPES
            )
            if red_exit == 0:
                if state.ported_test_files and is_bugfix:
                    log.warning("RED check passed — deferring to Phase 1.5 triage")
                    state.red_passed_output = red_output
                else:
                    log.info(
                        "Baseline tests pass — %s",
                        (
                            "feature/refactor commit, RED check not applicable"
                            if not is_bugfix
                            else "no ported vulnerability test available — proceeding"
                        ),
                    )
        else:
            log.info("Baseline test: skipped (no test command)")

        # Step 3: Extended verification baseline (lint + triage-discovered tests)
        lint_cmds = [
            c
            for c in _triage_commands(state.triage_assessment.get("lint_commands"))
            if _validate_shell_command(c)
        ]
        if config.lint_command and config.lint_command not in lint_cmds:
            lint_cmds.insert(0, config.lint_command)
        verification_cmds = [] if skip_tests else list(lint_cmds)
        if config.auto_discover_tests and not skip_tests:
            for c in _triage_commands(
                state.triage_assessment.get("verification_commands")
            ):
                if _validate_shell_command(c):
                    verification_cmds.append(c)
        state.baseline_verification = []
        for vcmd in verification_cmds:
            try:
                vresult = subprocess.run(
                    vcmd,
                    shell=True,
                    cwd=config.build_dir,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=config.command_timeout,
                )
                entry = {
                    "cmd": vcmd,
                    "exit_code": vresult.returncode,
                    "output": (vresult.stdout + "\n" + vresult.stderr)[-3000:],
                }
            except subprocess.TimeoutExpired:
                entry = {
                    "cmd": vcmd,
                    "exit_code": TIMEOUT_EXIT_CODE,
                    "output": f"Timed out after {config.command_timeout}s",
                }
            state.baseline_verification.append(entry)
            if entry["exit_code"] == 0:
                log.info("Baseline verification passed: %s", vcmd)
            else:
                log.info(
                    "Baseline verification failed (exit %d, pre-existing): %s",
                    entry["exit_code"],
                    vcmd,
                )


def phase_1_5_red_triage(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
) -> dict:
    """LLM triage when RED check passes — determine if vulnerability exists via a different vector."""
    context = create_context_str(claude_config, config)
    triage_json = (
        json.dumps(state.triage_assessment, indent=2)
        if state.triage_assessment
        else "{}"
    )

    prompt = RedTriagePrompt(
        context=context,
        bug_description=config.bug_description,
        test_output=state.red_passed_output,
        ported_test_files=state.ported_test_files,
        triage_assessment=triage_json,
    )

    claude_config_triage = _triage_phase_config(claude_config, config)

    # The triage session is a full agent with a shell and can commit for
    # itself, like Phase 0.5's. Unlike that one, Phase 1's baseline build
    # has already run, so paths a build was seen to create are known and a
    # commit it leaves behind is stripped of them.
    with _agent_commit_guard(config, state, "Phase 1.5 (RED triage)"):
        asyncio.run(
            claude_run(claude_config_triage, [prompt.prompt()], tracker=tracker)
        )

    triage_candidates = [
        os.path.join(config.repo_path, RED_TRIAGE_FILE),
        os.path.join(config.repo_path, "runs", RED_TRIAGE_FILE),
    ]
    triage_path = next((p for p in triage_candidates if os.path.exists(p)), None)
    result = {}
    if triage_path:
        try:
            with open(triage_path) as f:
                result = json.load(f)
            log.info("RED triage verdict=%s", result.get("verdict", "?"))
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Failed to parse RED triage output: %s", e)

    return result


MAX_ERROR_CHARS = 50_000
MAX_DIFF_PROMPT_CHARS = 200_000


def _safe_git_diff(repo_path: str, *refs: str) -> str:
    """Run ``git diff`` with size cap and decode safety.

    Returns at most MAX_DIFF_PROMPT_CHARS of output; appends a stat
    summary when truncated.  Binary/encoding noise is replaced rather
    than raising.
    """
    result = subprocess.run(
        ["git", "diff", *refs],
        cwd=repo_path,
        capture_output=True,
    )
    try:
        text = result.stdout.decode("utf-8")
    except UnicodeDecodeError:
        text = result.stdout.decode("utf-8", errors="replace")

    if len(text) <= MAX_DIFF_PROMPT_CHARS:
        return text

    log.warning("git diff output too large (%d chars), truncating", len(text))
    stat = subprocess.run(
        ["git", "diff", "--stat", *refs],
        cwd=repo_path,
        capture_output=True,
    )
    try:
        stat_text = stat.stdout.decode("utf-8")
    except UnicodeDecodeError:
        stat_text = stat.stdout.decode("utf-8", errors="replace")
    return (
        text[:MAX_DIFF_PROMPT_CHARS] + f"\n\n[TRUNCATED — full stat below]\n{stat_text}"
    )


def _resolve_lint_command(config: BugFixConfig, state: PipelineState) -> str:
    """Return the lint command: YAML field takes priority, then triage-discovered.

    Returns empty string if the lint command is identical to the test command
    (already runs as part of the test step).
    """
    if config.lint_command:
        cmd = config.lint_command
    else:
        triage_lints = [
            c
            for c in _triage_commands(state.triage_assessment.get("lint_commands"))
            if _validate_shell_command(c)
        ]
        cmd = triage_lints[0] if triage_lints else ""
    if cmd and cmd == config.test_command:
        return ""
    return cmd


def _record_lint_advisory(state: PipelineState, command: str, output: str) -> None:
    """Record a lint result without turning it into a build/test failure."""
    if state.dossier:
        state.dossier.add(
            "Lint advisory (not a build/test failure)",
            f"{command}\n\n{output[-2000:]}",
            "Phase 4 verify",
        )


def _run_build_and_test(
    config: BugFixConfig, state: PipelineState
) -> tuple[bool, str, str, str, str, str]:
    """Run build, test, and lint commands.

    Return ``(passed, build_out, build_err, test_out, test_err, lint_out)``.
    The lint slot keeps a lint failure out of the test slots, where Phase 4b
    would otherwise read it as a broken test.


    Empty build/test commands are skipped (for interpreted languages).
    """
    build_stdout = build_stderr = ""
    if config.build_command:
        build_exit, build_stdout, build_stderr = run_test_suite(
            config.build_command, config.build_dir, timeout=config.command_timeout
        )
        if build_exit != 0:
            return False, build_stdout, build_stderr, "", "", ""

    test_stdout = test_stderr = ""
    if config.test_command:
        test_exit, test_stdout, test_stderr = run_test_suite(
            config.test_command, config.build_dir, timeout=config.command_timeout
        )
        if test_exit == TIMEOUT_EXIT_CODE:
            log.warning(
                "Test command timed out — treating as verification failure: %s",
                config.test_command,
            )
            _record_test_timeout_policy(state)
            return False, build_stdout, build_stderr, test_stdout, test_stderr, ""
        passed = _test_exit_counts_as_pass(test_exit, test_stdout, test_stderr, state)
        if passed and test_exit != 0:
            log.info(
                "Test command failed (exit %d) with no parseable failures, "
                "but the baseline failed the same way — treating as "
                "pre-existing: %s",
                test_exit,
                config.test_command,
            )
        elif not passed:
            log.warning(
                "Test command failed (exit %d) — treating as a verification "
                "failure: %s",
                test_exit,
                config.test_command,
            )
    else:
        passed = True

    if not passed:
        return False, build_stdout, build_stderr, test_stdout, test_stderr, ""

    lint_cmd = _resolve_lint_command(config, state)
    if lint_cmd:
        lint_exit, lint_stdout, lint_stderr = run_test_suite(
            lint_cmd, config.build_dir, timeout=config.command_timeout
        )
        lint_output = lint_stdout + lint_stderr
        unavailable = lint_exit == 127 or "command not found" in lint_output
        if unavailable:
            # Triage-discovered lint commands are advisory. A tool that is not
            # installed says nothing about the port, and must not send the run
            # into Phase 4b to "fix" a build that is fine.
            log.warning("Lint tool unavailable — skipping: %s", lint_cmd)
            if state.dossier:
                state.dossier.add(
                    "Lint tool unavailable",
                    lint_cmd,
                    "Phase 4 verify",
                )
        elif lint_exit == TIMEOUT_EXIT_CODE:
            log.warning(
                "Lint command timed out — recording as advisory, not failing "
                "the run: %s",
                lint_cmd,
            )
            _record_lint_advisory(state, lint_cmd, lint_output)
        elif lint_exit != 0:
            baseline_lint_failed = any(
                e["cmd"] == lint_cmd and e["exit_code"] != 0
                for e in state.baseline_verification
            )
            if baseline_lint_failed:
                log.info("Lint failed but pre-existing on baseline: %s", lint_cmd)
            else:
                log.warning(
                    "Lint failed (NEW) — recording as advisory, not failing "
                    "the run: %s",
                    lint_cmd,
                )
            _record_lint_advisory(state, lint_cmd, lint_output)

    _record_allowlist_advisories(config, state)
    return True, build_stdout, build_stderr, test_stdout, test_stderr, ""


def _record_allowlist_advisories(config: BugFixConfig, state: PipelineState) -> None:
    """Log the advisory allowlist and test-file-veto checks.

    Called at the end of ``_run_build_and_test``; Phase 4 reuse relies on
    that earlier call and must not repeat it.
    """

    repo = config.repo_path
    ok, extra_files = enforce_allowlist(
        repo, state.allowed_modules, config.disallowed_modules
    )
    if not ok:
        log.info("Files modified outside priority list (advisory): %s", extra_files)
    test_ok, vetoed = enforce_test_file_veto(repo, state.seed)
    if not test_ok:
        log.info("Test files modified outside seed (advisory): %s", vetoed)


def _record_verify_failure(
    state: PipelineState,
    phase: str,
    build_output: str,
    test_output: str,
    config: BugFixConfig,
    lint_output: str = "",
) -> None:
    """Keep one failed verification so Phase 4b can start from the real error."""
    state.verify_failures.append(
        {
            "phase": phase,
            "build_output": build_output[-4000:],
            "test_output": test_output[-4000:],
            "lint_output": lint_output[-4000:],
            "build_command": config.build_command,
            "test_command": config.test_command,
        }
    )


def phase_4_verify(
    config: BugFixConfig,
    state: PipelineState,
) -> bool:
    """Build, test, and check allowlist conformance (single attempt).

    Verification commands dirty the tree (centpkg prep re-unpacks and
    re-patches; compilers write output). Whatever they leave behind is
    discarded when the check finishes, pass or fail: the invariant is that
    agent work is always committed *before* a verification runs, so at this
    point everything uncommitted is, by construction, a side effect — and
    side effects must never reach the agent-commit boundary of a later
    phase, a prompt's diff, or a deliverable.
    """
    baseline = _worktree_snapshot(config)
    with _discarding_verification_dirt(config, baseline, state, "Phase 4 verify"):
        passed, build_out, build_err, test_out, test_err, lint_out = (
            _run_build_and_test(config, state)
        )
    if passed:
        return True
    # Phase 4b is the next step and has no other way to learn what failed:
    # keep the commands and their output so its prompt can start from the
    # real error instead of rediscovering it.
    _record_verify_failure(
        state,
        "Phase 4 verify",
        build_out + build_err,
        test_out + test_err,
        config,
        lint_output=lint_out,
    )
    raise PipelineEscalation("Phase 4 verify failed")


# ---------- Build output vs. agent work at commit boundaries ----------

# git takes pathspecs on the command line; one argv entry per path would hit
# ARG_MAX on kernel-scale build trees, so a boundary works in batches.
_PATHSPEC_BATCH = 200


class StageResult(NamedTuple):
    """Build output a commit boundary deliberately left unstaged.

    ``ok`` reports whether every staging step succeeded. Leaving build output
    unstaged is expected; failing to *stage* is not, and a caller that can
    still succeed must not treat the two alike (see ``_stage_or_escalate``).

    ``restaged`` names paths that fell inside ``fenced_build_dir`` but which
    the pipeline could not account for as build output, so they were staged
    again rather than dropped (see ``_restage_unaccounted_fenced``).
    """

    fenced_build_dir: str | None
    generated: set[str]
    ok: bool = True
    restaged: frozenset[str] = frozenset()


def _is_under(path: str, rel: str) -> bool:
    """True when repo-relative *path* is *rel* itself or inside it."""
    return path == rel or path.startswith(rel + "/")


def _fence_build_dir(
    config: BugFixConfig, ref: str = "HEAD", fail_closed: bool = False
) -> str | None:
    """Directory to exclude from a commit boundary, or None when unsafe.

    *ref* is the tree the question is asked of. The staging boundary asks
    about HEAD; the post-agent strip asks about the tree as it was *before*
    the session, because an agent that committed its own build output makes
    that output tracked at HEAD and would otherwise switch the fence off
    exactly when the guard needs it.

    *fail_closed* decides what an unreadable tree means. Callers that remove
    output from an existing commit keep the default and leave the directory
    alone: there the fence only ever removes more, and committing build
    output is recoverable while removing a fix is not. The staging boundary
    passes ``True`` because it re-stages every fenced path it cannot account
    for (``_restage_unaccounted_fenced``), so fencing an unknown directory
    keeps build output out without risking source.

    Build output must not reach the candidate patch, but a build directory
    is not necessarily generated: ``repository.build_subdir`` means "the
    directory to run build/test commands in", and the checked-in example
    uses ``src``. Excluding such a directory would silently drop whatever
    the agent added there — including a ported fix or test, the exact work
    the commit exists to carry.

    The fence therefore applies only when the committed tree knows nothing
    about the directory: no file tracked at HEAD. The index is deliberately
    not consulted — an agent that stages a build artifact itself must not
    switch the fence off, or the next ``git add -A`` would sweep the entire
    build tree into the fix.

    "No file tracked at HEAD" is still only a proxy: a brand-new *source*
    directory used as ``build_subdir`` looks exactly the same. The subtree
    exclusion is therefore not the last word — ``_restage_unaccounted_fenced``
    puts back everything under it that the pipeline cannot positively
    account for as build output. Everything outside it is handled per path
    by ``state.generated_output``.
    """
    rel = _build_dir_relpath(config)
    if rel is None or rel == ".git" or rel.startswith(".git/"):
        return None
    tracked = _run_git(
        config.repo_path,
        ["ls-tree", "-r", "--name-only", "-z", ref, "--", _literal_pathspec(rel)],
    )
    if not tracked.success:
        if fail_closed:
            # The caller re-stages everything under the fence it cannot
            # account for, so fencing an unknown directory keeps build
            # output out of the commit without dropping source.
            log.warning(
                "Could not list files tracked at %s under build_dir %s "
                "(exit %d): %s — fencing it; paths that cannot be accounted "
                "for as build output are staged again",
                ref,
                rel,
                tracked.exit_code,
                tracked.stderr.strip(),
            )
            return rel
        # Fail open: committing build output is recoverable (the patch is
        # noisier, nothing is lost); silently dropping a fix is not.
        log.warning(
            "Could not list files tracked at %s under build_dir %s "
            "(exit %d): %s — not fencing it",
            ref,
            rel,
            tracked.exit_code,
            tracked.stderr.strip(),
        )
        return None
    if tracked.stdout.strip("\0"):
        log.debug(
            "build_dir %s holds tracked files at %s — not fenced (anything "
            "ported there must reach the candidate patch)",
            rel,
            ref,
        )
        return None
    return rel


def _dirty_paths(config: BugFixConfig) -> tuple[set[str], set[str]] | None:
    """(tracked-modified, untracked) worktree paths from one status call.

    ``-uall`` throughout: a collapsed ``?? dir/`` line names a directory, so
    a file inside a pre-existing untracked directory would be invisible.
    A rename contributes both paths: the destination is on disk, and the
    source is gone from the worktree but still in HEAD. Dropping either
    leaves a discard unable to undo the rename.
    Returns None when ``git status`` fails — callers must fail closed.
    """
    result = git_status_porcelain_all(config.repo_path)
    if not result.success:
        log.warning(
            "git status failed (exit %d): %s",
            result.exit_code,
            result.stderr.strip(),
        )
        return None
    modified: set[str] = set()
    untracked: set[str] = set()
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        path, rename_source = _porcelain_line_paths(line)
        if not path:
            continue
        if line.startswith("??"):
            untracked.add(path.rstrip("/"))
            continue
        modified.add(path.rstrip("/"))
        if rename_source:
            # A rename (``R  old -> new``) removes ``old`` from the worktree
            # while ``new`` appears, so both are part of the change. Dropping
            # the source lets a verification's rename survive as a *staged
            # deletion* of a file the discard never restores.
            modified.add(rename_source.rstrip("/"))
    return modified, untracked


def _run_git_pathspec_batches(
    config: BugFixConfig, args: list[str], paths: list[str]
) -> bool:
    """Run one git command over *paths* in batches of literal pathspecs.

    ``args`` must end where the pathspecs belong (e.g.
    ``["clean", "-fd", "--"]``). Returns False when any batch fails.
    """
    ordered = sorted(set(paths))
    ok = True
    for start in range(0, len(ordered), _PATHSPEC_BATCH):
        batch = ordered[start : start + _PATHSPEC_BATCH]
        result = subprocess.run(
            ["git", *args, *(_literal_pathspec(p) for p in batch)],
            cwd=config.repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            log.warning(
                "git %s failed (exit %d): %s",
                " ".join(args[:2]),
                result.returncode,
                result.stderr.strip(),
            )
            ok = False
    return ok


def _hash_worktree_paths(config: BugFixConfig, paths: list[str]) -> dict[str, str]:
    """Blob hash of each path's current content on disk, best effort.

    Paths that are missing, unreadable or not regular files are simply
    absent from the result: every caller treats "no hash" as "cannot prove
    this is build output", which is the safe direction.
    """
    regular = [
        path
        for path in sorted(set(paths))
        if os.path.isfile(os.path.join(config.repo_path, path))
        and not os.path.islink(os.path.join(config.repo_path, path))
    ]
    digests: dict[str, str] = {}
    for start in range(0, len(regular), _PATHSPEC_BATCH):
        batch = regular[start : start + _PATHSPEC_BATCH]
        result = _run_git(config.repo_path, ["hash-object", "--", *batch])
        if not result.success:
            log.warning(
                "Could not hash %d worktree path(s) (exit %d): %s",
                len(batch),
                result.exit_code,
                result.stderr.strip(),
            )
            continue
        lines = result.stdout.split()
        if len(lines) != len(batch):
            log.warning(
                "git hash-object returned %d hashes for %d paths — skipping "
                "the batch rather than pairing them up wrongly",
                len(lines),
                len(batch),
            )
            continue
        digests.update(zip(batch, lines, strict=True))
    return digests


def _record_generated_digests(
    config: BugFixConfig, state: PipelineState, paths: set[str]
) -> None:
    """Remember what the build just wrote at each path it touched."""
    for path, digest in _hash_worktree_paths(config, sorted(paths)).items():
        state.generated_digests.setdefault(path, set()).add(digest)


def _recognized_build_output(
    config: BugFixConfig,
    state: PipelineState,
    paths: set[str],
) -> set[str]:
    """Of *paths*, the ones holding content a build was seen to produce there.

    ``state.generated_output`` records paths, and a path is not an identity:
    a verification that creates ``pkg/generated.go`` teaches the pipeline
    that name, and if the agent later authors the ported fix at that same
    name, unstaging it by name drops the deliverable with nothing but a log
    line to show for it.

    So a path with recorded content must also still hold content the
    orchestrator watched a build write there. Anything else is treated as
    work and stays staged —
    build output that drifted between runs makes the patch noisier, which
    the run can recover from; a dropped fix it cannot. Unrecognized content
    is named in the log so the noise is traceable.

    The rule is the same inside a fenced build directory: a fence says the
    *tree* is generated wholesale and spares the pipeline from deciding
    file-by-file for output it never recorded, but a path ``generated_output``
    names is decided on content like any other. ``_discard_verification_dirt``
    therefore records digests for fenced paths too, and a path with no digest
    (hashing failed, or it was learned by a caller that supplied none) cannot
    be proven to be build output — it is kept as work rather than dropped on
    the strength of its name.
    """
    if not paths:
        return set()
    known = {path: state.generated_digests.get(path) for path in paths}
    current = _hash_worktree_paths(config, [p for p, d in known.items() if d])
    recognized: set[str] = set()
    unrecognized: list[str] = []
    unproven: list[str] = []
    for path in sorted(paths):
        digests = known[path]
        if not digests:
            # Nothing was ever recorded for this path — hashing failed, or a
            # caller learned the name without content. A name is not proof.
            unproven.append(path)
        elif current.get(path) in digests:
            recognized.add(path)
        else:
            unrecognized.append(path)
    if unproven:
        log.warning(
            "Commit boundary: %d learned path(s) have no recorded content to "
            "match against — keeping them as work rather than dropping them "
            "on the strength of the name (e.g. %s)",
            len(unproven),
            ", ".join(unproven[:5]),
        )
    if unrecognized:
        log.warning(
            "Commit boundary: %d learned build-output path(s) no longer hold "
            "content this run saw a build write — staging them as work rather "
            "than dropping them (e.g. %s)",
            len(unrecognized),
            ", ".join(unrecognized[:5]),
        )
    return recognized


def _blobs_in_ref(
    config: BugFixConfig, ref: str, paths: list[str]
) -> dict[str, str] | None:
    """Blob hash of each of *paths* as committed at *ref* (batched, literal).

    Paths absent from the tree are simply missing from the result. Returns
    None when ``git ls-tree`` failed, so callers can fail closed.
    """
    ordered = sorted(set(paths))
    blobs: dict[str, str] = {}
    for start in range(0, len(ordered), _PATHSPEC_BATCH):
        batch = ordered[start : start + _PATHSPEC_BATCH]
        ls = _run_git(
            config.repo_path,
            ["ls-tree", "-z", ref, "--", *(_literal_pathspec(x) for x in batch)],
        )
        if not ls.success:
            log.warning(
                "git ls-tree %s failed (exit %d): %s",
                ref,
                ls.exit_code,
                ls.stderr.strip(),
            )
            return None
        for entry in ls.stdout.split("\0"):
            meta, _, path = entry.partition("\t")
            fields = meta.split()
            if path and len(fields) >= 3 and fields[1] == "blob":
                blobs[path] = fields[2]
    return blobs


def _ignored_paths(config: BugFixConfig, paths: list[str]) -> set[str]:
    """Which of *paths* git is configured to ignore (best effort, batched).

    ``git check-ignore`` answers from the ignore rules alone — ``--no-index``
    keeps it answering for paths that are already tracked — so it still
    recognizes a build artifact an agent force-added to a commit. Paths go
    in on stdin: ``-z`` is only accepted with ``--stdin``, and NUL framing
    is what keeps a filename containing a newline from being read as two.
    A failed call yields nothing: "cannot prove it is ignored" must never
    read as "proved it is ignored".
    """
    ordered = sorted(set(paths))
    ignored: set[str] = set()
    for start in range(0, len(ordered), _PATHSPEC_BATCH):
        batch = ordered[start : start + _PATHSPEC_BATCH]
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "--stdin", "-z"],
            cwd=config.repo_path,
            input="\0".join(batch),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        # Exit 1 simply means "none of these are ignored"; 128 is an error.
        if result.returncode not in (0, 1):
            log.warning(
                "git check-ignore failed (exit %d): %s",
                result.returncode,
                result.stderr.strip(),
            )
            continue
        ignored.update(x for x in result.stdout.split("\0") if x)
    return ignored


def _stash_worktree_ref(config: BugFixConfig) -> str | None:
    """A commit holding the tracked worktree as it is right now, or None.

    ``git stash create`` writes the WIP commit without touching the worktree
    or the index. A later commit boundary can restore a path from it, which
    is the only way to recover a *pre-session dirty* tracked file: checking
    out ``base_ref`` would restore the base commit instead and silently drop
    the uncommitted edit the session found.
    """
    result = _run_git(config.repo_path, ["stash", "create", "amalgamator-dirty"])
    if not result.success:
        # Best effort: a conflicted index cannot be stashed, and the fallback
        # (restore from base_ref) is the old behaviour.
        log.debug(
            "Could not capture pre-session dirty content (exit %d): %s",
            result.exit_code,
            result.stderr.strip(),
        )
        return None
    ref = result.stdout.strip()
    return ref or None


def _rename_pairs(stdout: str) -> list[tuple[str, str]]:
    """(source, destination) pairs from ``git diff --name-status -z`` output.

    Rename records are ``R100\\0old\\0new\\0``; other records are interleaved
    in the same stream, so this walks the tokens in triples rather than
    assuming the output holds renames only.
    """
    fields = stdout.split("\0")
    pairs: list[tuple[str, str]] = []
    i = 0
    while i + 2 < len(fields):
        status, old, new = fields[i], fields[i + 1], fields[i + 2]
        if status.startswith("R") and old and new:
            pairs.append((old, new))
        i += 3
    return pairs


def _strip_committed_build_output(
    config: BugFixConfig,
    state: PipelineState | None,
    base_ref: str,
    phase_label: str,
    dirty_ref: str | None = None,
) -> bool:
    """Take build output back out of commits an agent made for itself.

    Every *pipeline* commit boundary goes through ``_stage_agent_work``, but
    an agent is free to run ``git commit`` on its own — the Phase 3a
    resolution agent is explicitly instructed to, and the Phase 0.5 agents
    may. A ``git add -A`` in that session sweeps the session's own build
    output into the commit, and from that moment HEAD tracks it. Both guards
    then switch themselves off by design: ``_fence_build_dir`` reads HEAD,
    finds the build directory tracked and stops fencing it, while
    ``_stage_agent_work`` keeps anything HEAD tracks, because at a learned
    path "HEAD tracks it" is the signal that it is source. One agent commit
    was therefore enough to disable the whole mechanism and put the output
    in ``candidate.patch`` — the failure this module exists to prevent.

    So the guard runs after the agent as well. Paths *added* between
    *base_ref* and HEAD that the pipeline can account for as build output —
    content a verification was seen to write there, or a path git ignores
    *and* the fence covers — are removed from the tree with ``git rm
    --cached`` and one follow-up commit.
    The files stay on disk, because the agent and the verifications after it
    run builds that expect them, and they go back to being untracked, which
    re-arms the fence. They were added *inside* the range, so the net
    ``base_ref..HEAD`` diff no longer mentions them at all and the deliverable
    is clean.

    An ignored path is not evidence by itself: a downstream ``.patch`` fix or
    a fixture added with ``git add -f`` is ignored too, and removing it would
    delete the work. Outside the fence an ignored path is therefore kept and
    named as a possible output; inside one the tree is designated generated
    and the path is removed.

    A build can also overwrite a *tracked* file (a generated header, a
    stamped version file). That commit is a modification, not an addition,
    and is restored — to *dirty_ref* when the guard captured the pre-session
    worktree (the file may have been dirty when the session started), else
    to ``base_ref`` — but only when it still holds content this run saw a
    build write there, because the path alone would also match the agent's
    own edit to a file the build happens to regenerate.

    The same build can delete or rename a tracked generated file, which the
    addition and modification passes never see. Both are judged on content
    like every other pass: a deletion is restored only when the blob the agent
    removed was one this run watched a build write, and a rename is undone only
    when the source held that content and the destination still holds the same
    bytes. An agent that deleted a source file at a once-generated path, or
    renamed one and carried edits into the destination, keeps that work — a
    name is not an identity, and a deleted fix is not recoverable.

    Accounting is the same everywhere in this module, and deliberately
    conservative: output nothing recorded as build output stays committed.
    A noisier patch is recoverable; removing a fix from the tree is not.

    Returns False when a step failed. Never raises.
    """
    try:
        head = git_rev_parse(config.repo_path, "HEAD")
        if head == base_ref:
            return True
        added = _run_git(
            config.repo_path,
            ["diff", "--name-only", "--diff-filter=A", "-z", base_ref, head],
        )
        if not added.success:
            log.warning(
                "%s: could not list files added since %s (exit %d): %s — "
                "build output an agent committed may reach the patch",
                phase_label,
                base_ref[:12],
                added.exit_code,
                added.stderr.strip(),
            )
            return False
        paths = [x for x in added.stdout.split("\0") if x]
        modified = _run_git(
            config.repo_path,
            ["diff", "--name-only", "--diff-filter=M", "-z", base_ref, head],
        )
        if not modified.success:
            log.warning(
                "%s: could not list files modified since %s (exit %d): %s — "
                "build output an agent committed may reach the patch",
                phase_label,
                base_ref[:12],
                modified.exit_code,
                modified.stderr.strip(),
            )
            return False
        modified_paths = [x for x in modified.stdout.split("\0") if x]
        deleted = _run_git(
            config.repo_path,
            ["diff", "--name-only", "--diff-filter=D", "-z", base_ref, head],
        )
        if not deleted.success:
            log.warning(
                "%s: could not list files deleted since %s (exit %d): %s — "
                "a deleted generated file stays deleted in the patch",
                phase_label,
                base_ref[:12],
                deleted.exit_code,
                deleted.stderr.strip(),
            )
            return False
        deleted_paths = [x for x in deleted.stdout.split("\0") if x]
        renamed = _run_git(
            config.repo_path,
            [
                "diff",
                "--name-status",
                "--diff-filter=R",
                "--find-renames",
                "-z",
                base_ref,
                head,
            ],
        )
        if not renamed.success:
            log.warning(
                "%s: could not list renames since %s (exit %d): %s — a "
                "renamed generated file stays renamed in the patch",
                phase_label,
                base_ref[:12],
                renamed.exit_code,
                renamed.stderr.strip(),
            )
            return False
        rename_pairs = _rename_pairs(renamed.stdout)
        # Rename handling owns both sides of a pair. With rename detection
        # disabled in the caller's git config the raw D/A lists would name
        # them too, and the deletion/addition passes would independently
        # restore the source and drop the destination of a rename that must
        # stay.
        rename_sources = {old for old, _new in rename_pairs}
        rename_dests = {new for _old, new in rename_pairs}
        learned = state.generated_output if state is not None else set()
        digests = state.generated_digests if state is not None else {}
        # The fence of the *pre-session* tree: an agent that committed its
        # own build output made it tracked at HEAD, which is exactly what
        # would switch the HEAD-based fence off here.
        fence = _fence_build_dir(config, base_ref)
        restore_ref = dirty_ref or base_ref

        candidates = sorted((set(paths) & learned) - rename_dests)
        committed = _blobs_in_ref(config, head, candidates) if candidates else {}
        if committed is None:
            return False
        # A learned path with recorded content must still hold content a
        # build was seen to write, inside or outside the fence: a name is not
        # proof, and a verification that once created ``build/generated.c``
        # must not cost the agent the source it later authored there.
        removed = {
            path
            for path in candidates
            if digests.get(path) and committed.get(path) in digests[path]
        }
        # A packaging build unpacks the source tarball and writes RPMs/logs
        # into new top-level paths.  They are build output even though no
        # learned/digest record exists for a session that ran the build itself.
        removed |= _packaging_build_output_paths(config.repo_path, base_ref, paths)
        # An ignored path is only removed where the fence designates the
        # whole tree generated. Elsewhere the ignore rules cannot tell a
        # force-added source or fixture from an artifact.
        ignored = _ignored_paths(config, paths)
        ignored_accounted = {
            path for path in ignored if fence is not None and _is_under(path, fence)
        }
        removed |= ignored_accounted
        ignored_kept = ignored - ignored_accounted - removed
        if ignored_kept:
            log.warning(
                "%s: %d ignored path(s) were committed but are outside the "
                "fenced build directory and have no content evidence — keeping "
                "them as possible work (e.g. %s)",
                phase_label,
                len(ignored_kept),
                ", ".join(sorted(ignored_kept)[:5]),
            )

        # A build that rewrites a *tracked* file (a generated header, a
        # stamped version file) leaves a modification, not an addition, so
        # the addition pass above never sees it. The path rule alone is not
        # evidence here: restoring a file the agent edited as part of the
        # fix would delete the fix. A modification is only reverted when it
        # still holds content this run watched a build write there.
        modified_candidates = sorted(set(modified_paths) & learned)
        modified_committed = (
            _blobs_in_ref(config, head, modified_candidates)
            if modified_candidates
            else {}
        )
        if modified_committed is None:
            return False
        restored = {
            path
            for path in modified_candidates
            if digests.get(path) and modified_committed.get(path) in digests[path]
        }

        # A deletion or rename of a tracked generated file is the same build
        # side effect as a rewrite, and gets the same content test. The file
        # is gone from HEAD but its pre-session blob is still available at
        # ``base_ref``; membership in ``generated_output`` alone would restore
        # source an agent deliberately deleted, silently altering the fix.
        deleted_candidates = sorted((set(deleted_paths) & learned) - rename_sources)
        deleted_base = (
            _blobs_in_ref(config, base_ref, deleted_candidates)
            if deleted_candidates
            else {}
        )
        if deleted_base is None:
            return False
        deleted_build = {
            path
            for path in deleted_candidates
            if digests.get(path) and deleted_base.get(path) in digests[path]
        }

        # A rename is two paths. Undo it only when the source held build
        # output before the session and the destination still holds those
        # same bytes: an agent that renamed and edited the file left different
        # content at the destination, and that work must survive.
        rename_candidates = [(old, new) for old, new in rename_pairs if old in learned]
        rename_base = (
            _blobs_in_ref(config, base_ref, [old for old, _ in rename_candidates])
            if rename_candidates
            else {}
        )
        if rename_base is None:
            return False
        rename_head = (
            _blobs_in_ref(config, head, [new for _, new in rename_candidates])
            if rename_candidates
            else {}
        )
        if rename_head is None:
            return False
        renamed_pairs = [
            (old, new)
            for old, new in rename_candidates
            if digests.get(old)
            and rename_base.get(old) in digests[old]
            and rename_head.get(new) in digests[old]
        ]
        renamed_out = {old for old, _ in renamed_pairs}
        renamed_new = {new for _, new in renamed_pairs}

        restore_paths = restored | deleted_build | renamed_out
        untrack_paths = removed | renamed_new

        if not restore_paths and not untrack_paths:
            return True
        if untrack_paths:
            log.warning(
                "%s: %d path(s) of build output were committed by the agent — "
                "removing them from the tree so they stay out of the candidate "
                "patch (e.g. %s)",
                phase_label,
                len(untrack_paths),
                ", ".join(sorted(untrack_paths)[:5]),
            )
            if not _run_git_pathspec_batches(
                config, ["rm", "--cached", "-q", "--"], sorted(untrack_paths)
            ):
                log.warning(
                    "%s: could not untrack agent-committed build output — the "
                    "build-directory fence stays disabled for the rest of the run",
                    phase_label,
                )
                return False
        if restore_paths:
            log.warning(
                "%s: %d tracked file(s) hold build output the agent committed — "
                "restoring their pre-session content (e.g. %s)",
                phase_label,
                len(restore_paths),
                ", ".join(sorted(restore_paths)[:5]),
            )
            if not _run_git_pathspec_batches(
                config, ["checkout", restore_ref, "--"], sorted(restore_paths)
            ):
                log.warning(
                    "%s: could not restore tracked files overwritten or deleted "
                    "by build output — the build's version stays in the patch",
                    phase_label,
                )
                return False
        summary = []
        if untrack_paths:
            summary.append(
                f"{len(untrack_paths)} generated path(s) kept on disk, out of the tree"
            )
        if restore_paths:
            summary.append(
                f"{len(restore_paths)} tracked file(s) restored to their "
                "pre-session content"
            )
        git_commit(
            config.repo_path,
            f"chore: untrack build output committed during {phase_label}\n\n"
            f"[ {'; '.join(summary)} ]",
        )
        if git_rev_parse(config.repo_path, "HEAD") == head:
            log.warning(
                "%s: the untracking commit did not land — build output is "
                "still tracked",
                phase_label,
            )
            return False
        if state is not None:
            state.generated_output |= untrack_paths | restore_paths
            # Keep the content key too, so the paths that just went back to
            # being untracked are still judged on content at the next
            # boundary rather than on their name alone.
            for path in removed:
                blob = committed.get(path)
                if blob:
                    state.generated_digests.setdefault(path, set()).add(blob)
        return True
    except Exception as e:
        log.warning(
            "%s: untracking agent-committed build output failed: %s", phase_label, e
        )
        return False


@contextlib.contextmanager
def _agent_commit_guard(
    config: BugFixConfig,
    state: PipelineState | None,
    phase_label: str,
    base_ref: str | None = None,
) -> Iterator[None]:
    """Strip build output an agent session committed, even when it raises.

    The strip has to run in ``finally``, not after the await: a session can
    commit and then error, and the failure-path export formats
    ``frozen_target_sha..HEAD`` — so the commit it left behind would ship
    its build output precisely when the run gives up on the phase.

    *base_ref* is HEAD read before the session where the caller needs it
    for something else too; otherwise it is read here. An unreadable HEAD
    means nothing can be said about what the session committed, which the
    guard reports rather than passing silently.

    The tracked worktree is captured before the session (``_stash_worktree_ref``)
    so a pre-session dirty file the agent commits can be restored to the
    content the session found, not to the base commit.

    A strip that fails leaves build output in the candidate patch, which is
    a contract violation, not a warning: when nothing is already propagating
    the guard escalates, like every other failed commit boundary. When an
    exception is in flight it is left to that exception — raising here would
    replace the real failure.
    """
    base = base_ref
    if base is None:
        head = _run_git(config.repo_path, ["rev-parse", "HEAD"])
        base = head.stdout.strip() if head.success else ""
    dirty_ref = _stash_worktree_ref(config)
    in_flight = False
    try:
        yield
    except BaseException:
        in_flight = True
        raise
    finally:
        if base:
            stripped = _strip_committed_build_output(
                config, state, base, phase_label, dirty_ref=dirty_ref
            )
            if not stripped:
                if in_flight:
                    log.warning(
                        "%s: build output an agent committed could not be "
                        "stripped, but an exception is already propagating — "
                        "leaving the abort path to report it",
                        phase_label,
                    )
                else:
                    raise PipelineEscalation(
                        f"{phase_label}: build output an agent committed "
                        "could not be stripped from the tree — it may reach "
                        "candidate.patch"
                    )
        else:
            log.warning(
                "%s: could not read HEAD before the session — a commit it "
                "made is not checked for build output",
                phase_label,
            )


def _strip_or_escalate(
    config: BugFixConfig,
    state: PipelineState | None,
    base_ref: str,
    phase_label: str,
) -> None:
    """Strip committed build output, escalating when it cannot be done.

    Every call site here commits work that feeds ``candidate.patch`` and the
    preserved branch, so a strip that failed leaves build output in the
    deliverable — the exact failure these guards exist to prevent. Only
    ``_agent_commit_guard`` may downgrade that to a warning, because it
    already owns an abort path.
    """
    if not _strip_committed_build_output(config, state, base_ref, phase_label):
        raise PipelineEscalation(
            f"{phase_label}: build output an agent committed could not be "
            "stripped from the tree — it may reach candidate.patch"
        )


def _restage_unaccounted_fenced(
    config: BugFixConfig,
    fence: str,
    dirty: tuple[set[str], set[str]] | None,
    state: PipelineState | None,
) -> tuple[frozenset[str], bool]:
    """Put back the fenced paths the pipeline cannot call build output.

    ``_fence_build_dir`` excludes a whole subtree on the strength of one
    proxy: nothing under it is tracked at HEAD. A *new source* directory
    used as ``build_subdir`` satisfies that proxy exactly — the checked-in
    example uses ``build_subdir: src`` — so the exclusion on its own would
    silently drop a fix ported there, which is the one outcome this module
    exists to prevent.

    The fence therefore withholds only what the pipeline can account for:
    paths a verification was seen to create (``state.generated_output``)
    *and* whose current content is still one of the contents that build was
    seen to write (``_recognized_build_output``), plus paths git ignores.
    Ignored files never reach here at all — ``git status`` does not report
    them — so a gitignored build tree keeps the full subtree exclusion,
    which is what real build directories look like. Everything else under
    the fence is staged again and named in the log, the same trade the fence
    itself documents: committing build output is recoverable, silently
    dropping a fix is not.

    Content matters inside the fence for the same reason it matters outside:
    a verification that once created ``build/generated.c`` teaches the
    pipeline the name, and an agent that later authors real source there
    must not lose it to the name collision.

    Returns the re-staged paths and whether every step succeeded.
    """
    if dirty is None:
        # Fail closed: an unreadable status cannot show that the fence is
        # dropping build output and nothing else.
        log.warning(
            "Could not read the worktree before staging — the fenced build "
            "directory %s may be hiding agent work from this commit",
            fence,
        )
        return frozenset(), False
    # Both sets: a file the agent authored *and staged* under the fence is
    # reported as a staged addition, not as untracked.
    under_fence = {path for path in dirty[0] | dirty[1] if _is_under(path, fence)}
    learned = state.generated_output if state is not None else set()
    recognized = (
        _recognized_build_output(config, state, under_fence & learned)
        if state is not None
        else set()
    )
    unaccounted = under_fence - recognized
    if not unaccounted:
        return frozenset(), True
    log.warning(
        "Commit boundary: %d path(s) under the fenced build directory %s are "
        "not known build output — staging them rather than dropping work "
        "(e.g. %s)",
        len(unaccounted),
        fence,
        ", ".join(sorted(unaccounted)[:5]),
    )
    if not _run_git_pathspec_batches(config, ["add", "--"], sorted(unaccounted)):
        log.warning(
            "Could not stage unaccounted paths under the fenced build "
            "directory %s — this commit may omit agent work",
            fence,
        )
        return frozenset(), False
    return frozenset(unaccounted), True


def _stage_agent_work(
    config: BugFixConfig, state: PipelineState | None = None
) -> StageResult:
    """Stage the working tree for a commit boundary, minus build output.

    Every agent-commit boundary stages the whole tree. The agent runs the
    configured build and test commands itself, so its output lands in the
    checkout too and would otherwise be committed as part of the fix. Two
    guards keep it out, and neither can drop source:

    * a build directory the committed tree knows nothing about is excluded
      as a subtree, and anything already staged inside it is unstaged too
      (``_fence_build_dir``): the pipeline owns every commit, and a stray
      ``git add -A`` by the agent must not sweep the build tree in;
    * paths the orchestrator saw a build create — recorded in
      ``state.generated_output`` while discarding verification dirt — are
      unstaged again, whether they are still untracked or the agent staged
      them itself (a session that runs ``git add -A`` turns its output into
      staged additions, which the untracked set would no longer name). The
      agent runs the same build command from the same directory, so its
      output reappears at the same paths after the orchestrator's copy was
      cleaned away.

    Anything HEAD tracks is always committed, even at a learned path: a
    learned path was untracked when it was recorded, so if the committed
    tree now holds it, it is source and a modification there must reach the
    patch. Anything under a *tracked* build directory is committed for the
    same reason: that directory is source, and a fix ported there must reach
    the patch. And a learned path is only ever left out while it still holds
    content a build was seen to write there (``_recognized_build_output``):
    the agent authoring a fix at a name some verification once generated
    must not lose it to a name collision.

    Known limitation: output is recognized only after a verification has
    been seen to create it. A session that builds before any verification
    has run (Phase 0.5c's test port) can commit output nothing has learned
    yet, as can output inside a *tracked* build directory or at the repo
    root used as ``build_subdir``. That output reaches the commit — the
    recoverable direction — because without prior evidence an untracked
    file a session wrote is indistinguishable from source or tests the
    same session authored.
    """
    fence = _fence_build_dir(config, fail_closed=True)
    ok = True
    learned = state.generated_output if state is not None else set()
    # Read the dirty set *before* staging: after `git add` the same files are
    # reported as staged additions, not as untracked, so the intersection
    # with the learned generated-output set would be empty.
    dirty = _dirty_paths(config) if fence is not None or learned else None
    args = ["git", "add", "-A", "--", "."]
    if fence is not None:
        args.append(f":(exclude,literal){fence}")
    staged = subprocess.run(args, cwd=config.repo_path, capture_output=True)
    if staged.returncode != 0:
        ok = False
        log.warning(
            "git add at a commit boundary failed (exit %d): %s",
            staged.returncode,
            staged.stderr.decode("utf-8", "replace").strip(),
        )
    restaged: frozenset[str] = frozenset()
    if fence is not None:
        if not _run_git_pathspec_batches(
            config, ["reset", "-q", "HEAD", "--"], [fence]
        ):
            ok = False
            log.warning(
                "Could not unstage the fenced build directory %s — staged "
                "build output may reach this commit",
                fence,
            )
        restaged, fence_ok = _restage_unaccounted_fenced(config, fence, dirty, state)
        ok = ok and fence_ok
    generated: set[str] = set()
    if state is not None and state.generated_output:
        if dirty is None:
            ok = False
            log.warning(
                "Could not read the worktree before staging — build output "
                "learned from earlier verifications may reach this commit"
            )
        else:
            # A learned path the agent staged is reported as a staged
            # addition, not as untracked — include both sets, then keep only
            # paths HEAD does not track. A learned path was untracked when it
            # was recorded, so a path HEAD now tracks is source: unstaging it
            # would drop a real modification from the commit.
            candidates = (dirty[0] | dirty[1]) & state.generated_output
            in_head = (
                _paths_in_ref(config, "HEAD", sorted(candidates))
                if candidates
                else set()
            )
            if in_head is None:
                # Cannot prove which candidates are source: fall back to the
                # untracked-only rule rather than risk dropping an edit.
                generated = _recognized_build_output(
                    config, state, dirty[1] & state.generated_output
                )
                ok = False
                log.warning(
                    "Could not check learned paths against HEAD — only "
                    "untracked generated output is left unstaged"
                )
            else:
                generated = _recognized_build_output(
                    config, state, candidates - in_head
                )
            if generated and not _run_git_pathspec_batches(
                config, ["reset", "-q", "HEAD", "--"], list(generated)
            ):
                ok = False
                log.warning(
                    "Could not unstage generated output — it may reach this "
                    "commit: %s",
                    ", ".join(sorted(generated)[:5]),
                )
            elif generated:
                log.info(
                    "Commit boundary: %d generated path(s) left unstaged (e.g. %s)",
                    len(generated),
                    ", ".join(sorted(generated)[:3]),
                )
    return StageResult(fence, generated, ok, restaged)


def _require_complete_stage(staged: StageResult, phase_label: str) -> None:
    """Escalate when a commit boundary could not stage the whole worktree.

    Leaving recognized build output unstaged is normal; failing to *stage*
    is not. An incomplete stage means the commit — and therefore
    ``candidate.patch`` and the preserved branch — may omit the work the
    phase produced, so no boundary may discard ``StageResult.ok``.
    """
    if staged.ok:
        return
    raise PipelineEscalation(
        f"{phase_label}: could not stage the worktree for its commit "
        "boundary — the commit, candidate patch and preserved branch "
        "may omit this phase's work"
    )


def _stage_or_escalate(
    config: BugFixConfig, state: PipelineState | None, phase_label: str
) -> StageResult:
    """``_stage_agent_work`` for a boundary that stages before it commits.

    Where the commit has to happen *first* — the failure-path export never
    commits (``_emit_candidate_patch_on_failure``), so raising ahead of
    ``git_commit`` would drop the very work the boundary just rescued —
    stage with ``_stage_agent_work`` and call ``_require_complete_stage``
    after the commit instead.
    """
    staged = _stage_agent_work(config, state)
    _require_complete_stage(staged, phase_label)
    return staged


def _non_artifact_dirt(
    config: BugFixConfig, staged: StageResult | None = None
) -> list[str] | None:
    """Working-tree changes a commit boundary did not carry, or None if unknown.

    ``git_commit`` unstages everything in ``_PIPELINE_ARTIFACTS`` before
    committing, and ``_stage_agent_work`` leaves recognized build output
    unstaged on purpose, so those files legitimately stay dirty afterwards.
    Anything else left over is real work that did not make it into a
    commit.

    Returns ``None`` when ``git status`` fails: an unreadable status is not
    an empty one, and reporting "nothing left over" would let the caller
    claim the boundary was clean while work may have been dropped
    (fail closed — the invariant the rest of this module is built around).
    """
    fence = staged.fenced_build_dir if staged is not None else None
    generated = staged.generated if staged is not None else set()
    restaged = staged.restaged if staged is not None else frozenset()
    status = git_status_porcelain_all(config.repo_path)
    if not status.success:
        log.warning(
            "Could not read the worktree after a commit boundary (exit %d): %s",
            status.exit_code,
            status.stderr.strip(),
        )
        return None
    dirt = []
    skipped_generated: list[str] = []
    # -uall: a collapsed '?? runs/' line would never match the file paths in
    # _PIPELINE_ARTIFACTS, and artifact-only dirt would look like real work.
    for line in status.stdout.splitlines():
        path = _porcelain_line_path(line)
        if not path or path in _PIPELINE_ARTIFACTS:
            continue
        if path in generated:
            # Left unstaged on purpose as learned build output, but worth
            # naming: if the agent authored a file at a path a verification
            # once created, it is dropped here and nowhere else.
            skipped_generated.append(path)
            continue
        if fence is not None and _is_under(path, fence) and path not in restaged:
            # Re-staged fenced paths are *not* excused: the fence was told to
            # keep them, so one still dirty afterwards is work that did not
            # make it into the commit.
            continue
        dirt.append(line)
    if skipped_generated:
        log.info(
            "Commit boundary: %d path(s) left uncommitted as learned build "
            "output (not part of the fix): %s",
            len(skipped_generated),
            ", ".join(sorted(skipped_generated)[:5]),
        )
    return dirt


def _extra_verification_section(commands: list[str]) -> str:
    """Render the commands that must pass on top of build and test."""
    if not commands:
        return ""
    listed = "\n".join(commands)
    return f"""
<extra_verification_commands>
{listed}
</extra_verification_commands>

IMPORTANT: the commands in <extra_verification_commands> are what caused this
escalation. They run from <build_dir>. They are NOT optional: do not write the
success file until every one of them passes in addition to the build and the
tests. They are re-run automatically afterwards, so reporting success while one
still fails will simply fail the run.
"""


def _rerun_verification(
    config: BugFixConfig, commands: list[str], state: PipelineState | None = None
) -> list[str]:
    """Re-run verification commands, returning those that still fail.

    Like ``phase_4_verify``, discards whatever the commands left in the
    tree (pass or fail) — see the invariant documented there.
    """
    still_failing = []
    baseline = _worktree_snapshot(config)
    with _discarding_verification_dirt(config, baseline, state, "verification re-run"):
        for vcmd in commands:
            try:
                result = subprocess.run(
                    vcmd,
                    shell=True,
                    cwd=config.build_dir,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=config.command_timeout,
                )
            except subprocess.TimeoutExpired:
                still_failing.append(vcmd)
                continue
            if result.returncode != 0:
                still_failing.append(vcmd)
    return still_failing


def _commit_recovery_edits(
    config: BugFixConfig,
    phase_label: str,
    state: PipelineState | None = None,
) -> bool:
    """Commit agent recovery edits so they reach the deliverables.

    The candidate patch (git format-patch), the preserved branch, and the
    Phase 4.5 range-diff are all commit-based — recovery edits left in the
    working tree by the 4a/4b agents would silently vanish from every one
    of them. Returns True if a commit was created, False if there was
    nothing to commit.

    Raises PipelineEscalation if edits exist but could not be committed. A
    verified working tree whose deliverables omit those edits is precisely
    the failure this helper exists to prevent, so it must never be reported
    as a success.

    Build output is kept out of the commit by ``_stage_agent_work``: a
    build directory git knows nothing about is fenced, and paths the
    orchestrator saw a build create are left unstaged. That cannot separate
    agent-run modification of a *tracked* file (e.g. centpkg prep
    re-patching a spec): it is indistinguishable from an edit, and dropping
    it would risk dropping the fix. Only an isolated build tree could.
    """
    for marker in (RUN_AND_FIX_FAILURE_FILE, RUN_AND_FIX_SUCCESS_FILE):
        path = os.path.join(config.repo_path, marker)
        if os.path.exists(path):
            os.remove(path)
    # Fail closed: an unreadable status is not a clean tree. Reading a failed
    # ``git status`` as "nothing to commit" returns False here, and the caller
    # (a phase that can still succeed) takes that as "nothing to commit" and
    # reports success with the agent's edits missing from candidate.patch.
    status = git_status_porcelain_all(config.repo_path)
    if not status.success:
        raise PipelineEscalation(
            f"{phase_label}: could not read the worktree before committing "
            "recovery edits (git status failed) — the candidate patch, "
            "preserved branch and range-diff may omit them"
        )
    if not status.stdout.strip():
        return False
    head_before = git_rev_parse(config.repo_path, "HEAD")
    staged = _stage_agent_work(config, state)
    git_commit(
        config.repo_path,
        f"fixup: build/test recovery for {config.issue_id} ({phase_label})",
        trailers=_COAUTHOR_TRAILERS,
    )
    if git_rev_parse(config.repo_path, "HEAD") != head_before:
        log.info("%s: recovery edits committed", phase_label)
        if not staged.ok:
            # The commit landed, so the failure-path export still carries
            # whatever was staged — but a staging step failed, so this is not
            # the complete boundary the phase above is allowed to treat as
            # success. Same doctrine as _stage_or_escalate.
            raise PipelineEscalation(
                f"{phase_label}: recovery edits committed, but staging "
                "reported a failure — the commit may omit work or include "
                "build output"
            )
        return True

    # Nothing landed on HEAD. That is expected when the only dirt was pipeline
    # artifacts, which git_commit unstages by design. Anything else still dirty
    # is real work the deliverables would silently drop, so it must not be
    # allowed to pass as a success.
    remaining = _non_artifact_dirt(config, staged)
    if remaining is None:
        raise PipelineEscalation(
            f"{phase_label}: could not verify that the recovery edits were "
            "committed (git status failed) — the candidate patch, preserved "
            "branch and range-diff may omit them"
        )
    if remaining:
        raise PipelineEscalation(
            f"{phase_label}: recovery edits could not be committed — the "
            f"candidate patch, preserved branch and range-diff would omit "
            f"them. Still uncommitted:\n" + "\n".join(remaining)
        )
    if not staged.ok:
        raise PipelineEscalation(
            f"{phase_label}: staging failed at this commit boundary even "
            "though the tree looks clean — the commit may be incomplete"
        )
    log.info("%s: only pipeline artifacts were dirty, no commit needed", phase_label)
    return False


def _fused_check_commands(state: PipelineState) -> list[str]:
    """Lint and verification commands the fused session must run itself."""
    assessment = state.triage_assessment or {}
    commands: dict[str, None] = {}
    for key in ("lint_commands", "verification_commands"):
        for cmd in _triage_commands(assessment.get(key)):
            if cmd.strip():
                commands.setdefault(cmd)
    return list(commands)[:10]


# Formatting checks that fail only on whitespace, with their in-place fixer.
# Data only: add one line per ecosystem.
_FORMATTER_FIXES = (
    (r"\bgofmt\s+-l\b", "gofmt -w"),
    (r"\bgofumpt\s+-l\b", "gofumpt -w"),
    (r"\b(shfmt)\s+-d\b", r"\1 -w"),
    (r"\bblack\s+(--check|--diff)\b", "black"),
    (r"\bruff\s+format\s+--check\b", "ruff format"),
    (r"\b(isort)\s+--check-only\b", r"\1"),
    (r"\b(rustfmt)\s+--check\b", r"\1"),
    (r"\b(prettier)\s+(--check|-c)\b", r"\1 --write"),
    (r"\b(clang-format)\s+--dry-run\b", r"\1 -i"),
    (r"\bterraform\s+fmt\s+-check\b", "terraform fmt"),
)
# `hack/verify-<name>.sh` -> `hack/update-<name>.sh` is only safe when <name>
# is a formatter; verify-vendor.sh and friends update far more than whitespace.
_VERIFY_SCRIPT_RE = re.compile(r"((?:\./)?hack/)verify-([\w.-]+)\.sh\b")
_FORMATTER_SCRIPT_NAMES = frozenset(
    {
        "gofmt",
        "goimports",
        "gofumpt",
        "clang-format",
        "black",
        "isort",
        "rustfmt",
        "shfmt",
        "prettier",
        "terraform-fmt",
    }
)


def _formatter_repair_command(cmd: str) -> str | None:
    """In-place fixer for a known formatting check, if the command matches one."""
    match = _VERIFY_SCRIPT_RE.search(cmd)
    if match and match.group(2) in _FORMATTER_SCRIPT_NAMES:
        return (
            cmd[: match.start()]
            + f"{match.group(1)}update-{match.group(2)}.sh"
            + cmd[match.end() :]
        )
    for pattern, replacement in _FORMATTER_FIXES:
        repaired = re.sub(pattern, replacement, cmd)
        if repaired != cmd:
            return repaired
    return None


def _run_shell_ok(cmd: str, config: BugFixConfig) -> bool:
    try:
        exit_code, _, _ = run_test_suite(
            cmd, config.build_dir, timeout=config.command_timeout
        )
    except OSError as e:
        log.warning("Phase 4.1: formatter command failed to run: %s", e)
        return False
    return exit_code == 0


def _revert_formatter_collateral(
    config: BugFixConfig, dirty_before: set[str]
) -> list[str]:
    """Undo formatter edits to files this backport does not touch.

    Repo-wide fixers reformat pre-existing unformatted files; those lines must
    keep the target branch's bytes. Files the fix touches are kept.
    """
    repo = config.repo_path
    try:
        backport_files = set(
            _git_lines(repo, "diff", "--name-only", f"{config.target_branch}..HEAD")
        )
        dirty_now = set(git_diff_name_only(repo))
    except Exception as e:
        log.warning("Formatter repair scope check failed: %s", e)
        return []
    collateral = sorted(dirty_now - dirty_before - backport_files)
    for path in collateral:
        _run_git(repo, ["checkout", "--", path])
    return collateral


def _repair_known_formatter_failures(
    config: BugFixConfig,
    failures: list[dict],
    state: PipelineState,
) -> list[dict]:
    """Repair formatting-only verification failures without an agent session.

    A formatter check that fails because of whitespace should not cost a
    Phase 4b agent call: run the in-place fixer and re-check. Returns the
    failures that remain.
    """
    remaining: list[dict] = []
    repaired_any = False
    for failure in failures:
        cmd = str(failure.get("cmd", ""))
        repair = _formatter_repair_command(cmd)
        dirty_before: set[str] = set()
        if repair is not None:
            try:
                dirty_before = set(git_diff_name_only(config.repo_path))
            except Exception:
                dirty_before = set()
        if repair is None or not _run_shell_ok(repair, config):
            if repair is not None:
                log.warning("Phase 4.1: formatter repair failed: %s", repair)
            remaining.append(failure)
            continue
        collateral = _revert_formatter_collateral(config, dirty_before)
        if collateral:
            log.info(
                "Phase 4.1: reverted formatter edits to %d unrelated files: %s",
                len(collateral),
                ", ".join(collateral[:5]),
            )
            state.dossier.add(
                "Formatter repair scope",
                "Reverted formatter edits outside the backport: "
                + ", ".join(collateral[:20]),
                "Phase 4.1",
            )
        if not _run_shell_ok(cmd, config):
            log.warning("Phase 4.1: formatter repair did not satisfy: %s", cmd)
            remaining.append(failure)
            continue
        log.info("Phase 4.1: deterministic formatter repair fixed: %s", cmd)
        repaired_any = True
        state.dossier.add(
            "Deterministic formatter repair",
            f"Ran `{repair}`; `{cmd}` now passes.",
            "Phase 4.1",
        )
    if repaired_any:
        # Recovery edits must be commit-based or the candidate patch, preserved
        # branch, and range-diff would omit them.
        try:
            _commit_recovery_edits(config, "Phase 4.1 formatter repair")
        except PipelineEscalation as e:
            log.warning("Phase 4.1: cannot commit formatter repair: %s", e)
            return failures
    return remaining


def _record_test_timeout_policy(state: PipelineState) -> None:
    """Record the deliberate timeout rule once in the dossier."""

    dossier = getattr(state, "dossier", None)
    if dossier is None:
        return
    if any(item.label == "Test timeout policy" for item in dossier.items):
        return
    dossier.add(
        "Test timeout policy",
        "Test command timed out. Timeouts are never excused, even when the "
        "baseline timed out the same way: a timeout means verification did "
        "not complete.",
        "Phase 4 / Phase 4a verification",
    )


def _test_exit_counts_as_pass(
    test_exit: int,
    test_stdout: str,
    test_stderr: str,
    state: PipelineState,
) -> bool:
    """Shared build/test pass rule, including opaque non-zero exits.

    A test command that exits non-zero with no parseable failures is a failure
    unless the baseline failed the same opaque way.  The old Phase 4a loop used
    this rule but the after-loop final check did not, so a final-attempt opaque
    failure could be reported as a pass and reused by Phase 4.

    Timeouts are never excused, even by a matching baseline timeout: the
    verification did not complete, so there is no result to compare.
    """

    if test_exit == TIMEOUT_EXIT_CODE:
        _record_test_timeout_policy(state)
        return False
    failures = parse_test_failures(test_stdout, test_stderr)
    if failures:
        passed, _ = check_regression(failures, state.baseline)
        return passed
    if test_exit != 0:
        return state.baseline_test_exit != 0
    return True


def phase_4a_build_recovery(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
    fix_diff: str,
) -> None:
    """Agent-assisted build/test error recovery. Adapts code to the target branch API."""
    context = create_context_str(claude_config, config)

    claude_config_4a = _phase_config(
        claude_config, config, wall_minutes=config.aux_wall_minutes
    )
    # Dirt that predates Phase 4a (pipeline evidence, agent-session build
    # output) is not ours to discard; only what the build/test commands in
    # this phase add on top of this baseline.
    baseline = _worktree_snapshot(config)

    for attempt in range(1, config.max_build_test_retries + 1):
        build_exit, build_stdout, build_stderr = run_test_suite(
            config.build_command, config.build_dir, timeout=config.command_timeout
        )
        if build_exit == 0:
            test_exit, test_stdout, test_stderr = run_test_suite(
                config.test_command, config.build_dir, timeout=config.command_timeout
            )

            passed = _test_exit_counts_as_pass(
                test_exit, test_stdout, test_stderr, state
            )
            if passed:
                log.info("Phase 4a: build+test passed on attempt %d", attempt)
                # A passing attempt supersedes the ones before it: leaving
                # their errors in <previous_failures> would tell 4b to start
                # from failures that no longer exist.
                state.verify_failures = [
                    entry
                    for entry in state.verify_failures
                    if not str(entry.get("phase", "")).startswith("Phase 4a attempt ")
                ]
                # Any agent edits were already committed at the end of the
                # previous iteration; anything still dirty here is build/test
                # side effects, which must not reach the deliverables.
                _discard_or_escalate(
                    config, baseline, state, f"Phase 4a attempt {attempt}"
                )
                return
        else:
            test_stdout, test_stderr = "", ""

        # Same for the failed attempt: discard the side effects before the
        # agent session, so the commit boundary below and the prompt's diff
        # see only the agent's own work.
        _discard_or_escalate(config, baseline, state, f"Phase 4a attempt {attempt}")

        build_errors = (build_stdout + "\n" + build_stderr).strip()
        test_errors = (test_stdout + "\n" + test_stderr).strip()

        if len(build_errors) > MAX_ERROR_CHARS:
            build_errors = build_errors[:MAX_ERROR_CHARS] + "\n\n[TRUNCATED]"
        if len(test_errors) > MAX_ERROR_CHARS:
            test_errors = test_errors[:MAX_ERROR_CHARS] + "\n\n[TRUNCATED]"

        # Recovery attempts fail differently from the verification that
        # escalated the run; 4b needs their evidence too, under its own label.
        _record_verify_failure(
            state,
            f"Phase 4a attempt {attempt}",
            build_errors,
            test_errors,
            config,
        )

        # Against the frozen baseline, not HEAD: every attempt now commits
        # the agent's edits at its own boundary and discards the rest, so a
        # worktree-vs-HEAD diff is empty from attempt 2 on and the prompt's
        # "what was actually applied" section would go blank exactly when
        # the agent most needs to see its previous attempts.
        current_diff = _safe_git_diff(
            config.repo_path, config.frozen_target_sha or config.target_branch
        )

        # The whole worktree, untracked files included: a fix authored as new
        # files is a common recovery for an API mismatch, and ``git diff``
        # does not report an untracked path — comparing only its output would
        # read that fix as "no changes" and abort before it is committed.
        pre_fix_dirt = _dirty_paths(config)
        pre_fix_hashes = (
            _hash_worktree_paths(config, sorted(pre_fix_dirt[0] | pre_fix_dirt[1]))
            if pre_fix_dirt is not None
            else None
        )

        prompt = BuildErrorRecoveryPrompt(
            context=context,
            fix_diff=fix_diff,
            current_diff=current_diff,
            build_errors=build_errors,
            test_errors=test_errors,
            allowed_modules=state.allowed_modules,
            allowed_seed=state.seed,
            target_branch=config.target_branch,
            build_command=config.build_command,
            test_command=config.test_command,
            iteration=attempt,
            max_retries=config.max_build_test_retries,
        )

        log.info(
            "Phase 4a attempt %d/%d — agent diagnosing build/test errors",
            attempt,
            config.max_build_test_retries,
        )
        head_before_agent = git_rev_parse(config.repo_path, "HEAD")
        # The agent can commit for itself, and a `git add -A` there sweeps
        # its own build output into the tree — which also switches the fence
        # off for everything that follows. The guard takes it back out before
        # the boundary below and before the baseline is re-taken, so the
        # files stay on disk as untracked dirt rather than being recorded as
        # pre-existing work the next discard must spare.
        with _agent_commit_guard(
            config, state, f"Phase 4a attempt {attempt}", head_before_agent
        ):
            asyncio.run(
                claude_run(claude_config_4a, [prompt.prompt()], tracker=tracker)
            )

        post_fix_dirt = _dirty_paths(config)
        post_fix_hashes = (
            _hash_worktree_paths(config, sorted(post_fix_dirt[0] | post_fix_dirt[1]))
            if post_fix_dirt is not None
            else None
        )
        if (
            pre_fix_dirt is not None
            and post_fix_dirt is not None
            and post_fix_dirt == pre_fix_dirt
            and post_fix_hashes == pre_fix_hashes
            and git_rev_parse(config.repo_path, "HEAD") == head_before_agent
        ):
            # Both readings are needed: an agent that committed for itself
            # leaves the same clean worktree as one that did nothing, and
            # treating that as CANNOT_FIX aborts a run that has work.  The
            # path set alone is not enough: a recovery edit often changes a
            # file that was already dirty (for example a prior resolver's
            # candidate), so compare content hashes too.
            raise PipelineEscalation(
                "Phase 4a: agent made no changes — likely CANNOT_FIX"
            )

        # Strict pre-verification boundary: the agent's edits are committed
        # now, before the next build/test attempt runs. This is what keeps
        # verification side effects out of the deliverables, and a commit
        # failure here escalates rather than silently dropping verified work
        # from candidate.patch and the preserved branch.
        _commit_recovery_edits(config, f"Phase 4a attempt {attempt}", state)
        # HEAD moved, so the pre-agent baseline no longer describes the
        # committed tree: re-baseline or the next attempt's discard would
        # treat the just-committed files as pre-existing and spare any dirt
        # a later verification puts on them.
        baseline = _worktree_snapshot(config)

    build_exit, _, _ = run_test_suite(
        config.build_command, config.build_dir, timeout=config.command_timeout
    )
    if build_exit == 0:
        test_exit, test_stdout, test_stderr = run_test_suite(
            config.test_command, config.build_dir, timeout=config.command_timeout
        )

        if _test_exit_counts_as_pass(test_exit, test_stdout, test_stderr, state):
            log.info("Phase 4a: build+test passed after final attempt")
            _discard_or_escalate(config, baseline, state, "Phase 4a final attempt")
            return

    _discard_or_escalate(config, baseline, state, "Phase 4a final attempt")

    raise PipelineEscalation(
        f"Phase 4a: build/test still failing after {config.max_build_test_retries} recovery attempts"
    )


def _previous_failures_section(state: PipelineState) -> str:
    """Render the build/test failures that escalated the run to Phase 4b."""
    failures = list(getattr(state, "verify_failures", None) or [])
    if not failures:
        return ""
    # The same verification runs again after 4a. Repeating its output verbatim
    # would spend the three-entry window on evidence 4b already has, so keep
    # the latest copy of each distinct phase+output and drop the earlier ones.
    deduped: list[dict] = []
    seen: set[tuple[object, object, object, object]] = set()
    for item in reversed(failures):
        key = (
            item.get("phase"),
            item.get("build_output"),
            item.get("test_output"),
            item.get("lint_output"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    failures = list(reversed(deduped))
    lines = [
        "",
        "<previous_failures>",
        "These verification runs already failed. Start from this output; do not",
        "rediscover the error, and do not repeat a fix that is already in the tree.",
    ]
    for item in failures[-3:]:
        lines.append(f"\n## {item.get('phase', 'verification')}")
        if item.get("build_command"):
            lines.append(f"build command: {item['build_command']}")
        if item.get("test_command"):
            lines.append(f"test command: {item['test_command']}")
        if item.get("build_output"):
            lines.append(f"<build_output>\n{item['build_output']}\n</build_output>")
        if item.get("test_output"):
            lines.append(f"<test_output>\n{item['test_output']}\n</test_output>")
        if item.get("lint_output"):
            lines.append(f"<lint_output>\n{item['lint_output']}\n</lint_output>")
    lines.append("</previous_failures>")
    return "\n".join(lines)


def _named_paths(repo_path: str, *args: str) -> str:
    """One-file-per-line path list for the prompt, uncapped."""
    paths = [p for p in _git_lines(repo_path, *args) if p.strip()]
    return "\n".join(f"  - {p}" for p in paths) or "  (none)"


def _overview_stat(repo_path: str, *rev: str) -> str:
    """``git diff --stat`` for the prompt, uncapped on purpose.

    Capping it (and the path list) made agents re-fetch the removed names,
    costing more turns than the saved lines (measured).
    """
    lines = [
        line.strip()
        for line in _git_lines(repo_path, "diff", "--stat", *rev)
        if line.strip()
    ]
    return "\n".join(lines) if lines else "(no diff)"


# 4b is a long build/fix loop; the full dossier belongs on disk, not in every
# turn. Keep the prompt bounded to the state and evidence a fixer needs.
_PHASE_4B_BRIEF_MAX_CHARS = 12_000
_PHASE_4B_ITEM_CHARS = 1_200


def _cap_evidence(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... {len(text) - limit} chars omitted]"


def _compact_triage_brief(triage: dict) -> str:
    """Operational triage fields only, not the full assessment document."""
    if not isinstance(triage, dict) or not triage:
        return "(none recorded)"
    lines: list[str] = []
    for key in (
        "estimated_difficulty",
        "recommendation",
        "priority_files",
        "files_to_skip",
        "verification_commands",
        "lint_commands",
        "regeneration_commands",
    ):
        value = triage.get(key)
        if value in (None, "", [], {}):
            continue
        rendered = value if isinstance(value, str) else json.dumps(value)
        lines.append(f"- {key}: {_cap_evidence(rendered, 600)}")
    reasoning = triage.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        lines.append(f"- reasoning: {_cap_evidence(reasoning, 600)}")
    return "\n".join(lines) or "(none recorded)"


def _recent_dossier_brief(state: PipelineState) -> str:
    """The last few dossier entries and strategy outcomes, capped."""
    dossier = state.dossier
    items = getattr(dossier, "items", []) if dossier else []
    parts = [
        f"### {item.label}\n{_cap_evidence(item.content, _PHASE_4B_ITEM_CHARS)}"
        for item in items[-3:]
    ]
    strategies = getattr(dossier, "strategies", []) if dossier else []
    if strategies:
        lines = ["### Strategies attempted"]
        for strategy in strategies[-6:]:
            line = f"- {strategy.strategy}: {strategy.outcome}"
            if strategy.commentary:
                line += f" — {_cap_evidence(strategy.commentary, 300)}"
            lines.append(line)
        parts.append("\n".join(lines))
    return "\n\n".join(parts) or "(no dossier items recorded)"


def _phase_4b_state_facts(config: BugFixConfig, state: PipelineState) -> str:
    """Deterministic repository and failure state for the 4b prompt."""
    lines: list[str] = []
    try:
        head = git_rev_parse(config.repo_path, "HEAD")
    except Exception:
        head = ""
    if head:
        lines.append(f"- HEAD: {head[:12]}")
    conflicts = _git_lines(config.repo_path, "diff", "--name-only", "--diff-filter=U")
    lines.append(
        "- unresolved conflicts: " + (", ".join(conflicts) if conflicts else "none")
    )
    if state.force_resolved:
        reason = state.force_resolved_reason or "no reason recorded"
        lines.append(f"- force-resolved tree: yes ({reason})")
    stat = _git_lines(config.repo_path, "show", "--stat", "--oneline", "HEAD")
    if stat:
        lines.append("- current commit:\n" + "\n".join(stat[:40]))
    for label, value in (
        ("last baseline build exit", state.baseline_build_exit),
        ("last baseline test exit", state.baseline_test_exit),
    ):
        if value:
            lines.append(f"- {label}: {value}")
    for label, value in (
        ("last baseline build output", state.baseline_build_output),
        ("RED check output", state.red_passed_output),
    ):
        if isinstance(value, str) and value.strip():
            lines.append(f"- {label}:\n{_cap_evidence(value, 1200)}")
    return "\n".join(lines) or "(no state recorded)"


def phase_4b_run_and_fix(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
    extra_verification: list[str] | None = None,
) -> None:
    """Escalate to the autonomous build-test-fix loop (last resort).

    Assembles a rich context with ALL pipeline data (dossier, triage, config)
    and runs the RunAndFixPrompt as a single long agent session that iterates
    build → test → targeted fix until clean or retries are exhausted.

    A success marker is the agent's own report, so it never clears the gate by
    itself: build and test are re-run here, and so is anything in
    extra_verification.

    extra_verification: commands beyond build/test whose failure caused this
    escalation (lint, extended verification). The loop's own success criteria
    only cover build and test, so an agent can honestly report success while
    the command that got it here still fails. They are named in the context so
    the agent fixes them, and re-run afterwards alongside the build/test gate.
    """
    extra_verification = list(extra_verification or [])
    dossier_text = format_dossier(state.dossier) if state.dossier else ""

    # The full dossier belongs on disk; the prompt carries a bounded brief
    # plus a pointer to it.
    dossier_path = None
    if tracker and dossier_text:
        dossier_path = os.path.join(tracker.output_dir, "phase_4b_dossier.md")
        try:
            with open(dossier_path, "w") as f:
                f.write(dossier_text)
        except OSError:
            dossier_path = None

    brief_body = (
        "Phase 4b last-resort recovery: earlier phases did not produce a clean "
        "build/test.\n\n"
        f"{_phase_4b_state_facts(config, state)}\n\n"
        "Most recent pipeline evidence:\n"
        f"{_recent_dossier_brief(state)}\n\n"
        "Semantic triage essentials:\n"
        f"{_compact_triage_brief(state.triage_assessment)}"
    )
    brief_body = _cap_evidence(brief_body, _PHASE_4B_BRIEF_MAX_CHARS - 200)
    if dossier_path:
        brief_body += f"\nFull dossier (older phases): {dossier_path}"
    state_brief = f"<state_brief>\n{brief_body}\n</state_brief>"

    # Failures collected by Phase 4 and the post-4a verify are the run's only
    # description of what is broken; pass them in rather than making 4b rediscover.
    previous_failures = _previous_failures_section(state)

    enriched_context = f"""
<context>
<output_dir>{config.repo_path}</output_dir>
<repo_path>{config.repo_path}</repo_path>
<build_dir>{config.build_dir}</build_dir>
<source_branch>{config.source_branch}</source_branch>
<target_branch>{config.target_branch}</target_branch>
<source_fix_commit>{config.source_fix_commit}</source_fix_commit>
<bug_description>{config.bug_description}</bug_description>
<issue_id>{config.issue_id}</issue_id>
<build_command>{config.build_command}</build_command>
<test_command>{config.test_command}</test_command>
<max_build_test_retries>{config.max_build_test_retries}</max_build_test_retries>
</context>
{_extra_verification_section(extra_verification)}
{previous_failures}

{state_brief}
"""

    phase_4b_profile = config.phase_4b_profile
    phase_4b_model = config.phase_4b_model or claude_config.model
    if phase_4b_profile is None:
        if phase_4b_model == claude_config.model:
            phase_4b_profile = claude_config.profile
        elif claude_config.profile is not None:
            # A bare override must not inherit an unrelated profile's credentials.
            from common.model_registry import build_legacy_profile

            phase_4b_profile = build_legacy_profile(phase_4b_model)
        # Truly unprofiled programmatic callers retain legacy transport lookup.
    if phase_4b_profile is not None:
        phase_4b_model = phase_4b_profile.model
    ext_claude_config = _phase_config(
        claude_config,
        config,
        model=phase_4b_model,
        thinking={"type": "adaptive"},
        effort="max",
        profile=phase_4b_profile,
        wall_minutes=config.phase_4b_wall_minutes,
        max_iterations=config.phase_4b_max_iterations,
        wall_optimizations=config.wall_optimizations,
    )
    ext_claude_config.max_thinking_tokens = 1048576
    if config.phase_4b_wrapup_at is not None:
        ext_claude_config.wrapup_at = config.phase_4b_wrapup_at
        ext_claude_config.wrapup_message = (
            "You are near the turn budget. Stop exploring: write the required "
            "result file now (the success file only if build and test really "
            "pass, otherwise the failure file with the blocking errors), then "
            "finish."
        )
    log.info(
        "Phase 4b: recovery with %s (pipeline model is %s)",
        phase_4b_model,
        claude_config.model,
    )

    prompt = gen_RunAndFixPrompt(
        context=enriched_context,
        build_command=config.build_command,
        test_command=config.test_command,
        build_dir=config.build_dir,
        max_build_test_retries=config.max_build_test_retries,
        output_dir=config.repo_path,
        wall_optimizations=config.wall_optimizations,
    )

    steps = [
        PipelineStep(
            name="phase_4b_external_fix",
            prompt=prompt.prompt(),
        ),
    ]

    # Bound unconditionally: the finalizers below close over both, and 4b is
    # called without a tracker in tests and from the standalone paths.
    phase_4b_json_path = None
    phase_4b_data: dict = {}
    if tracker:
        phase_4b_data.update(
            {
                "output_dir": tracker.output_dir,
                "repo_path": config.repo_path,
                "build_dir": config.build_dir,
                "source_branch": config.source_branch,
                "target_branch": config.target_branch,
                "source_fix_commit": config.source_fix_commit,
                "issue_id": config.issue_id,
                "build_command": config.build_command,
                "test_command": config.test_command,
                "max_build_test_retries": config.max_build_test_retries,
                "model": ext_claude_config.model,
                "dossier": dossier_text,
                "semantic_triage": (
                    state.triage_assessment if state.triage_assessment else {}
                ),
            }
        )
        phase_4b_json_path = os.path.join(tracker.output_dir, "phase_4b_input.json")
        with open(phase_4b_json_path, "w") as f:
            json.dump(phase_4b_data, f, indent=2)
        log.info("Phase 4b input written to %s", phase_4b_json_path)

    def _write_phase_4b_json() -> None:
        if phase_4b_json_path:
            with open(phase_4b_json_path, "w") as f:
                json.dump(phase_4b_data, f, indent=2)

    def _finalize(outcome: str) -> None:
        """Record the verified outcome before leaving the phase."""
        phase_4b_data["outcome"] = outcome
        _write_phase_4b_json()

    failure_file = os.path.join(config.repo_path, RUN_AND_FIX_FAILURE_FILE)
    success_file = os.path.join(config.repo_path, RUN_AND_FIX_SUCCESS_FILE)
    # 4b can run more than once per target (cherry-pick failure path, then
    # verify failure). Remove markers from any earlier invocation so whatever
    # exists after the session is provably this session's verdict.
    for stale in (failure_file, success_file):
        if os.path.exists(stale):
            os.remove(stale)

    log.info("Phase 4b: starting run-and-fix loop (build-test-fix)")

    _4b_start = time.time()

    phase_4b_log_path = (
        os.path.join(tracker.output_dir, "phase_4b_log.txt") if tracker else None
    )
    _4b_log_file: TextIO | None = None
    _prev_stdout = sys.stdout
    if phase_4b_log_path:
        _4b_log_file = open(  # noqa: SIM115 (tee target, closed in finally)
            phase_4b_log_path, "w", encoding="utf-8"
        )
        sys.stdout = Tee(_prev_stdout, _4b_log_file)

    head_before_agent = git_rev_parse(config.repo_path, "HEAD")
    # The session is a full agent with a shell and can commit for itself.
    # Guard that range in `finally`, before any exit path commits, verifies
    # or exports it — including the one where the session itself fails.
    with _agent_commit_guard(config, state, "Phase 4b", head_before_agent):
        try:
            timings = asyncio.run(_agent_run(ext_claude_config, steps))
        finally:
            if _4b_log_file is not None:
                sys.stdout = _prev_stdout
                _4b_log_file.close()
                log.info("Phase 4b log written to %s", phase_4b_log_path)

    _4b_end = time.time()

    query_records = []
    if tracker and timings:
        for st in timings:
            # A recorded duration of 0 is a valid measurement; only a missing
            # entry falls back to the whole-phase span.
            raw_dur = st.get("duration")
            dur = float(raw_dur) if raw_dur is not None else (_4b_end - _4b_start)
            sdk_cost = st.get("cost_usd")
            query_records.append(
                tracker.record_query(
                    prompt_name=st.get("name", "phase_4b"),
                    start_time=_4b_start,
                    end_time=_4b_start + dur,
                    input_tokens=st.get("input_tokens", 0),
                    output_tokens=st.get("output_tokens", 0),
                    sdk_cost_usd=sdk_cost,
                    model=ext_claude_config.model,
                    profile=ext_claude_config.profile,
                )
            )

    if tracker and phase_4b_json_path:
        phase_4b_data["duration_seconds"] = _4b_end - _4b_start
        if timings:
            phase_4b_data["cost_usd"] = sum(record.cost_usd for record in query_records)
            phase_4b_data["input_tokens"] = sum(
                int(cast(Any, st.get("input_tokens", 0))) for st in timings
            )
            phase_4b_data["output_tokens"] = sum(
                int(cast(Any, st.get("output_tokens", 0))) for st in timings
            )

        # Failure first — must match the decision precedence below, so a
        # session that somehow writes both files is recorded as a failure.
        for result_file in (failure_file, success_file):
            if os.path.exists(result_file):
                dest = os.path.join(tracker.output_dir, os.path.basename(result_file))
                shutil.copy2(result_file, dest)
                log.info("Phase 4b result copied to %s", dest)
                with open(result_file) as f:
                    phase_4b_data["agent_reported"] = (
                        "success" if result_file == success_file else "failure"
                    )
                    phase_4b_data["result_summary"] = f.read()
                break
        # The agent's marker is a claim, not the verdict — build/test and the
        # escalating commands are re-run below. Record the claim now (so the
        # artifact survives a crash) but leave the outcome pending until the
        # deterministic checks have actually run.
        phase_4b_data["outcome"] = "pending_verification"
        _write_phase_4b_json()

    if os.path.exists(failure_file):
        with open(failure_file) as f:
            failure_text = f.read()
        state.dossier.add("Run-and-fix failure", failure_text, "Phase 4b")
        # Commit the agent-session work now, at the abort boundary: the
        # deliverable must contain what the agent produced, and nothing that
        # ran after this point (there is nothing left to run) can contaminate it.
        _commit_worktree_edits(config, "Phase 4b (agent-reported failure)", state)
        _finalize("failure")
        raise PipelineEscalation("Phase 4b: run-and-fix loop exhausted retries")
    elif os.path.exists(success_file):
        state.dossier.add(
            "Run-and-fix loop", "Build-test-fix loop succeeded", "Phase 4b"
        )
        log.info("Phase 4b: run-and-fix loop reported success — verifying")

        # Commit the agent's edits *before* verification runs, strictly: the
        # checks below re-run the build/test commands, which dirty the tree
        # themselves (centpkg prep re-unpacks, Maven writes target/), and the
        # verification dirt is discarded afterwards — so only this commit
        # carries the agent's work into candidate.patch. If the work cannot
        # be committed, escalating (with the failure-path patch export) is
        # safer than reporting success without it.
        if _commit_recovery_edits(config, "Phase 4b (pre-verification)", state):
            state.dossier.add(
                "Run-and-fix loop",
                "Recovery edits committed (fixup, pre-verification)",
                "Phase 4b",
            )

        # The marker says the agent believes it is done. Prove it: on the
        # cherry-pick-failure and verify-failure paths extra_verification is
        # empty, so without this the basic build/test gate would rest entirely
        # on the agent's self-report.
        try:
            phase_4_verify(config, state)
        except PipelineEscalation as e:
            state.dossier.add(
                "Run-and-fix loop",
                f"Reported success, but build/test still fails: {e}",
                "Phase 4b",
            )
            _finalize("verification_failed")
            raise PipelineEscalation(
                f"Phase 4b: reported success while build/test still fails ({e})"
            ) from None

        still_failing = _rerun_verification(config, extra_verification, state)
        if still_failing:
            state.dossier.add(
                "Run-and-fix loop",
                "Reported success, but the commands that triggered the "
                "escalation still fail:\n" + "\n".join(still_failing),
                "Phase 4b",
            )
            _finalize("verification_failed")
            raise PipelineEscalation(
                "Phase 4b: reported success while extended verification still "
                f"fails: {', '.join(still_failing)}"
            )
        # No post-verification commit: the agent's work is already in the
        # pre-verification commit above, and everything the checks left in
        # the tree is side-effect dirt, now discarded by the verifiers
        # themselves (see _discard_verification_dirt).
        _finalize("success")
    else:
        # The agent session ended without writing either marker (crash, early
        # exit, ignored instructions) — success may not be assumed.
        state.dossier.add(
            "Run-and-fix loop",
            "Agent ended without writing a success or failure file",
            "Phase 4b",
        )
        _finalize("no_result_file")
        _commit_worktree_edits(config, "Phase 4b (no result file)", state)
        raise PipelineEscalation(
            "Phase 4b: run-and-fix loop ended without writing a result file"
        )


MAX_PREREQUISITE_DEPTH = 5


_SCRATCH_PREFIXES = (
    ".gocache/",
    ".gotmp/",
    ".tmp/",
    ".agent-tmp/",
    ".agent-home/",
    ".pytest_cache/",
    "__pycache__/",
    # Conventional in-repo build trees. The strip only drops a path here when
    # it did not exist at the base commit, so a repository that deliberately
    # tracks files under one of these names keeps them.
    "build/",
    "_build/",
    ".build/",
    "cmake-build",
    "bazel-out/",
)

# Files test runs commonly leave behind. They belong in a backport only when the
# fix itself adds them (the caller passes those paths as `keep`).
_TEST_OUTPUT_PATTERNS = (
    "*.diffs",
    "regression.out",
    "*.tap",
    "junit.xml",
    "coverage.out",
    ".coverage",
)
_TEST_OUTPUT_DIRS = ("htmlcov/", ".nyc_output/", "test-results/")


def _in_dir(path: str, dirs: tuple[str, ...]) -> bool:
    """True when a directory component of *path* is one of *dirs*.

    Build caches land at the worktree root, but Python and JS tools also nest
    them (``pkg/__pycache__``, ``web/.pytest_cache``), so match components
    rather than only the leading path.
    """
    names = {d.rstrip("/") for d in dirs}
    return any(part in names for part in path.split("/")[:-1])


def _is_test_output(repo: str, ref: str, path: str) -> bool:
    """True for test-run output absent from *ref* (never part of a backport)."""
    name = os.path.basename(path)
    if not _in_dir(path, _TEST_OUTPUT_DIRS) and not any(
        fnmatch(name, pattern) for pattern in _TEST_OUTPUT_PATTERNS
    ):
        return False
    return not git_cat_file_exists(repo, ref, path)


def _is_strippable(repo: str, ref: str, path: str) -> bool:
    """Build scratch or test output the session strip removes."""
    if _in_dir(path, _SCRATCH_PREFIXES) or path in _PIPELINE_ARTIFACTS:
        # Build scratch is untracked by definition; a tracked path that happens
        # to use a scratch-looking directory is real content.
        return not git_cat_file_exists(repo, ref, path)
    return _is_test_output(repo, ref, path)


def _strip_session_scratch(
    repo: str,
    base_head: str,
    keep: set[str] | None = None,
    build_dir: str | None = None,
) -> list[str] | None:
    """Drop force-added build scratch and test-run output from the commit.

    The worktree excludes prevent `git add -A` from staging the scratch paths,
    but an agent can still force-add them or commit test output. Squash the
    session's commits onto ``base_head`` and re-commit without those files, and
    delete them from the working tree so a later recovery ``git add -A`` cannot
    bring them back.

    Returns the dropped paths, or ``None`` when the strip could not complete —
    a half-stripped branch must not be reported as a success.
    """
    keep = keep or set()
    changed = git_diff_name_only_range(repo, base_head, "HEAD")
    # An in-repo build tree is output, never part of the port. Naming it here
    # catches artifacts whose names do not match the generic scratch patterns
    # (glibc's build/Makefile, build/Versions.*, ...), which a `git add -A`
    # inside a resolved session otherwise commits (measured: 16,497 files in
    # one candidate patch).
    rel_build = _repo_build_rel(repo, build_dir)

    def in_build_tree(path: str) -> bool:
        return bool(rel_build) and (
            path == rel_build or path.startswith(rel_build + "/")
        )

    def is_droppable(path: str) -> bool:
        if path in keep:
            return False
        if _is_strippable(repo, base_head, path):
            return True
        # Inside the build tree, drop only paths the base does not track: a
        # tracked file there can be real content the session changed.
        return in_build_tree(path) and not git_cat_file_exists(repo, base_head, path)

    dropped = [f for f in changed if is_droppable(f)]
    if not dropped:
        return []

    log.warning(
        "Fused session committed %d scratch/test-output files — stripping them",
        len(dropped),
    )
    messages = _run_git(
        repo, ["log", "--reverse", "--format=%B", f"{base_head}..HEAD"]
    ).stdout.strip()
    reset = _run_git(repo, ["reset", "--soft", base_head])
    if not reset.success:
        log.warning("Could not squash fused commit: %s", reset.stderr[:300])
        return None
    removed = _run_git(
        repo, ["rm", "-r", "--cached", "--ignore-unmatch", "-q", *dropped]
    )
    if not removed.success:
        log.warning("Could not unstage stripped files: %s", removed.stderr[:300])
        return None
    commit = _run_git(
        repo,
        ["commit", "--no-verify", "-m", messages or "Fused backport"],
    )
    if not commit.success:
        log.warning("Could not re-commit without scratch: %s", commit.stderr[:300])
        return None
    for path in dropped:
        # Only remove files that do not exist on the target; a tracked file
        # under a scratch-looking name must keep its working-tree copy.
        if git_cat_file_exists(repo, base_head, path):
            continue
        try:
            os.remove(os.path.join(repo, path))
        except OSError:
            continue
        parent = os.path.dirname(os.path.join(repo, path))
        while parent.startswith(repo + os.sep):
            try:
                os.rmdir(parent)
            except OSError:
                break
            parent = os.path.dirname(parent)
    return dropped


def _add_fused_report_to_dossier(state: PipelineState, report_path: str) -> None:
    """Surface the fused session's own report in the pipeline dossier."""
    report = _read_report(report_path)
    if not report.strip():
        state.dossier.add(
            "Fused resolution session",
            f"No session report produced at {report_path}; Phase 4 remains the "
            "authority on build/test.",
            "Phase 2+3a fused session",
        )
        return
    state.dossier.add(
        "Fused resolution session report", report, "Phase 2+3a fused session"
    )


class _CherryPickStrategy(TypedDict):
    strategy: str | None
    strategy_option: str | None
    name: str


def _matching_skip_files(paths: list[str], skip_patterns: list[str]) -> list[str]:
    """Paths matched by the skip patterns (glob or directory prefix)."""
    return [path for path in paths if _matches_any(path, skip_patterns)]


def _prune_skipped_from_commit(
    repo_path: str,
    base_ref: str,
    skip_patterns: list[str],
) -> tuple[list[str], bool]:
    """Rewrite the commit at HEAD without the skip-listed files it touched.

    Series mode only — the caller gates on ``config.source_fix_commits``. A
    skipped path that exists at ``base_ref`` is restored to the target version;
    a path the commit introduced is deleted, because reverting cannot remove
    something the target never had.

    Returns ``(pruned_paths, emptied)``. ``emptied`` means nothing but skipped
    files moved, so the commit was dropped and HEAD returned to ``base_ref``.
    """
    if not skip_patterns:
        return [], False
    changed = git_diff_name_only_range(repo_path, base_ref, "HEAD")
    matched = _matching_skip_files(changed, skip_patterns)
    if not matched:
        return [], False

    for path in matched:
        if git_cat_file_exists(repo_path, base_ref, path):
            _run_git(repo_path, ["checkout", base_ref, "--", path])
        else:
            _run_git(repo_path, ["rm", "-f", "--ignore-unmatch", "--", path])

    untouched = _run_git(repo_path, ["diff", "--cached", "--quiet", base_ref])
    if untouched.success:
        _run_git(repo_path, ["reset", "--hard", base_ref])
        return matched, True

    amended = _run_git(repo_path, ["commit", "--amend", "--no-edit", "--no-verify"])
    if not amended.success:
        log.warning(
            "Could not rewrite the commit without skipped files: %s",
            amended.stderr[:300],
        )
    return matched, False


def _prune_skipped_after_pick(
    config: BugFixConfig,
    state: PipelineState,
    label: str,
    base_ref: str,
) -> bool:
    """Apply the skip set to a clean cherry-pick in commit-series mode.

    Returns True when the commit was dropped because only skipped files moved.
    """
    if not config.source_fix_commits:
        return False
    patterns = sorted(state.triage_assessment.get("files_to_skip") or [])
    if not patterns:
        return False
    pruned, emptied = _prune_skipped_from_commit(config.repo_path, base_ref, patterns)
    if not pruned:
        return False
    log.info(
        "%s: %d skip-listed file(s) never enter the series commit", label, len(pruned)
    )
    if state.dossier:
        state.dossier.add(
            f"{label}: skipped files pruned from the commit",
            "\n".join(pruned[:50]),
            "Phase 2+3a (commit series)",
        )
    if emptied:
        log.info("%s: commit became empty after pruning — dropped", label)
    return emptied


def _apply_cherry_pick(
    config: BugFixConfig,
    state: PipelineState,
    commit: str,
    label: str,
    files_to_skip: set[str],
    drop_empty: bool = False,
) -> tuple[str, list[str], list[str]]:
    """Apply a cherry-pick with strategy fallback and revert skip-only files.

    Returns ``(outcome, conflicted_files, summary_parts)``. The outcome is
    ``"clean"`` (applied with no conflicts), ``"resolved"`` (conflicts were
    only in skip files, which were reverted and committed), or ``"conflicts"``
    (the tree is left mid-cherry-pick for resolution).
    """
    entry_head = git_rev_parse(config.repo_path, "HEAD")
    strategies: list[_CherryPickStrategy] = [
        {"strategy": None, "strategy_option": None, "name": "default"},
        {"strategy": None, "strategy_option": "patience", "name": "patience"},
        {"strategy": "ort", "strategy_option": None, "name": "ort"},
    ]

    best_strategy: tuple[_CherryPickStrategy, int] | None = None
    empty_pick_seen = False
    for strat in strategies:
        result = git_cherry_pick(
            config.repo_path,
            commit,
            strategy=strat["strategy"],
            strategy_option=strat["strategy_option"],
            drop_empty=drop_empty,
        )
        status = git_status_porcelain(config.repo_path)
        uu_files = _conflicted_files(status)
        if (
            not result.success
            and not uu_files
            and _pick_left_nothing_to_apply(config.repo_path, commit)
        ):
            # State-based, not English prose: git's "now empty" advice is
            # translated on RHEL/Fedora.
            empty_pick_seen = True

        log.info(
            "%s: strategy %s: exit=%d, conflicts=%d, success=%s",
            label,
            strat["name"],
            result.exit_code,
            len(uu_files),
            result.success,
        )

        if result.success and not uu_files:
            if result.dropped_empty:
                # Emulated --empty=drop on git < 2.45: the commit had nothing
                # left to apply. Saying "clean cherry-pick" here would report a
                # series as cleaner than it was.
                log.info(
                    "%s: commit dropped, nothing left to apply (strategy: %s)",
                    label,
                    strat["name"],
                )
                if state.dossier:
                    state.dossier.add_strategy(strat["name"], "dropped (empty)")
            else:
                log.info("%s: clean cherry-pick (strategy: %s)", label, strat["name"])
                if state.dossier:
                    state.dossier.add_strategy(strat["name"], "clean")
            _prune_skipped_after_pick(config, state, label, entry_head)
            return "clean", [], []

        if uu_files:
            if best_strategy is None or len(uu_files) < best_strategy[1]:
                best_strategy = (strat, len(uu_files))
            if state.dossier:
                state.dossier.add_strategy(
                    strat["name"], f"conflict ({len(uu_files)} files)"
                )
        else:
            log.warning(
                "%s: strategy %s: no conflicts but exit=%d, stderr=%s",
                label,
                strat["name"],
                result.exit_code,
                result.stderr[:500],
            )

        git_cherry_pick_abort(config.repo_path)

    if best_strategy is None:
        # An empty pick is the cheap "nothing to do" case.  Without this,
        # turbo (which skips Phase 0's forward patch-id check) would fall
        # into force-resolve and a Phase 4b agent loop for an already-applied
        # fix.  The ancestry check also covers a fix that is already in HEAD's
        # history but whose pick is empty for another reason.
        if empty_pick_seen or git_is_ancestor(config.repo_path, commit, "HEAD"):
            raise PipelineStop(
                f"{label}: fix is already present on the target (empty cherry-pick)"
            )
        raise PipelineEscalation(
            f"{label}: unmappable cherry-pick (all strategies failed)"
        )

    log.info(
        "%s: using strategy %s (%d conflicts, fewest)",
        label,
        best_strategy[0]["name"],
        best_strategy[1],
    )
    strat = best_strategy[0]
    retry_result = git_cherry_pick(
        config.repo_path,
        commit,
        strategy=strat["strategy"],
        strategy_option=strat["strategy_option"],
        drop_empty=drop_empty,
    )
    uu_files = _conflicted_files(git_status_porcelain(config.repo_path))
    if not uu_files:
        if retry_result.dropped_empty:
            log.info(
                "%s: commit dropped on retry, nothing left to apply (strategy: %s)",
                label,
                strat["name"],
            )
            if state.dossier:
                state.dossier.add_strategy(strat["name"], "dropped (empty)")
        else:
            log.info(
                "%s: clean cherry-pick on retry (strategy: %s)", label, strat["name"]
            )
        _prune_skipped_after_pick(config, state, label, entry_head)
        return "clean", [], []

    conflict_summary_parts = []
    if files_to_skip and config.source_fix_commits:
        # Series mode: match skip patterns as globs and delete files the target
        # never had. Reverting alone leaves upstream-only files (fuzzers, CI
        # config) in the series commit.
        patterns = sorted(files_to_skip)
        changed = _git_lines(config.repo_path, "diff", "--name-only", "HEAD")
        skipped = _matching_skip_files(changed, patterns)
        if skipped:
            log.info("%s: reverting %d files_to_skip files", label, len(skipped))
            for f in skipped:
                if git_cat_file_exists(config.repo_path, entry_head, f):
                    _run_git(config.repo_path, ["checkout", entry_head, "--", f])
                    if f in uu_files:
                        _run_git(config.repo_path, ["add", "--", f])
                else:
                    _run_git(
                        config.repo_path, ["rm", "-f", "--ignore-unmatch", "--", f]
                    )
            conflict_summary_parts.append(
                f"Reverted {len(skipped)} files to target version (files_to_skip)"
            )
            uu_files = [f for f in uu_files if not _matches_any(f, patterns)]
    elif files_to_skip:
        # Reset ALL skip files to the target version, conflicting or not.
        changed = _git_lines(config.repo_path, "diff", "--name-only", "HEAD")
        skipped = [f for f in changed if f in files_to_skip]
        if skipped:
            log.info("%s: reverting %d files_to_skip files", label, len(skipped))
            for f in skipped:
                _run_git(config.repo_path, ["checkout", "HEAD", "--", f])
                if f in uu_files:
                    _run_git(config.repo_path, ["add", "--", f])
            conflict_summary_parts.append(
                f"Reverted {len(skipped)} files to target version (files_to_skip)"
            )
            uu_files = [f for f in uu_files if f not in files_to_skip]

    if not uu_files:
        msg = (
            f"Port {label}\n\n[ Conflict summary: {'; '.join(conflict_summary_parts)} ]"
        )
        git_commit(config.repo_path, msg)
        # This path skips _finalize_resolution, so its strip never ran over
        # the commit just made; that commit feeds candidate.patch.
        _strip_or_escalate(config, state, entry_head, f"Phase 2+3a ({label})")
        return "resolved", [], conflict_summary_parts
    return "conflicts", uu_files, conflict_summary_parts


def _resolve_conflicts_mechanically(
    config: BugFixConfig,
    state: PipelineState,
    tracker,
    commit: str,
    label: str,
    uu_files: list[str],
    conflict_summary_parts: list[str],
) -> list[str]:
    """Re-apply source bytes deterministically before any LLM sees the conflicts.

    Runs before the fused session so a conflict the mechanical rungs can settle
    never reaches the model, and again after a fused fallback's fresh
    cherry-pick.
    """
    if not config.mechanical_resolution or not uu_files:
        return uu_files
    original = list(uu_files)
    try:
        mech = resolve_mechanically(config.repo_path, commit, uu_files)
    except Exception as e:
        log.warning(
            "%s: mechanical resolution failed (continuing to LLM): %s", label, e
        )
        mech = {}
    if not mech:
        return uu_files
    log.info(
        "%s: mechanically re-applied %d/%d conflicted files",
        label,
        len(mech),
        len(uu_files),
    )
    if state.dossier:
        for f, rung in sorted(mech.items()):
            state.dossier.add_strategy(f"mechanical:{rung}", f"resolved {f}")
    conflict_summary_parts.append(
        f"Mechanically re-applied {len(mech)} files (git apply, relaxed context)"
    )
    remaining = [f for f in uu_files if f not in mech]
    if tracker:
        tracker.record_gate("mechanical_resolution", f"{len(mech)}/{len(original)}")
    return remaining


def cherry_pick_batch_and_resolve(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
    commits: list[str],
    label: str,
    files_to_skip: list[str] | None = None,
) -> str:
    """Apply a run of commits as one diff and resolve its conflicts once.

    Batching is justified only for commits whose predicted conflict set is
    identical (see ``series_clusters.batch_groups``), so the combined conflict
    is one shape repeated rather than several unrelated ones.
    """
    repo = config.repo_path
    base_head = git_rev_parse(repo, "HEAD")
    patch = _run_git(repo, ["diff", "--binary", f"{commits[0]}^", commits[-1]]).stdout
    if not patch.strip():
        log.info("%s: batch has no net change — dropped", label)
        return "clean"

    patch_file = os.path.abspath(
        os.path.join(tracker.output_dir, f"batch_{commits[0][:8]}.patch")
    )
    with open(patch_file, "w") as handle:
        handle.write(patch)
    applied = _run_git(repo, ["apply", "--3way", "--whitespace=nowarn", patch_file])
    uu_files = _conflicted_files(git_status_porcelain(repo))

    if not uu_files and not applied.success:
        # A target that does not carry the batch's paths — a dist-git repo
        # whose source tree appears only at prep time — rejects the combined
        # diff before any 3-way merge can run. The single-commit path turns
        # that into a modify/delete conflict the resolver can handle, so retry
        # the batch commit by commit instead of ending the run here.
        detail = applied.stderr.strip().splitlines()
        log.warning(
            "%s: batched apply failed without conflicts (%s) — retrying "
            "commit by commit",
            label,
            detail[0][:200] if detail else "no detail",
        )
        _run_git(repo, ["reset", "--hard", base_head])
        outcomes = [
            cherry_pick_and_resolve(
                config,
                claude_config,
                state,
                tracker,
                commit=commit,
                label=f"{label} — single {index}/{len(commits)}",
                files_to_skip=files_to_skip,
                drop_empty=True,
            )
            for index, commit in enumerate(commits, start=1)
        ]
        return outcomes[-1] if outcomes else "clean"

    if uu_files:
        log.info(
            "%s: batched apply conflicts in %d file(s) — one resolution pass",
            label,
            len(uu_files),
        )
        context = create_context_str(claude_config, config)
        remaining = list(uu_files)
        for attempt in range(1, config.max_resolution_retries + 1):
            note = ""
            if attempt > 1:
                note = (
                    "Conflict markers are still present in: "
                    + ", ".join(remaining[:10])
                    + ". Resolve those markers only; do not redo the rest of the port."
                )
                log.warning(
                    "%s: attempt %d/%d — %d file(s) still carry conflict markers",
                    label,
                    attempt,
                    config.max_resolution_retries,
                    len(remaining),
                )
            prompt = NarrowResolutionAgentPrompt(
                fix_diff=patch,
                conflicted_files=remaining,
                context=context,
                allowed_modules=state.priority_files or state.allowed_modules,
                triage_assessment=(
                    json.dumps(state.triage_assessment, indent=2)
                    if state.triage_assessment
                    else ""
                ),
                target_branch=config.target_branch,
                baseline_ref=base_head,
                followup_fixes=note,
            )
            asyncio.run(
                claude_run(
                    _phase_config(
                        claude_config,
                        config,
                        wall_minutes=config.aux_wall_minutes,
                    ),
                    [prompt.prompt()],
                    tracker=tracker,
                )
            )
            remaining = _batch_unresolved_paths(config, base_head)
            if not remaining:
                break
        else:
            raise PipelineEscalation(
                f"{label}: conflict markers remain after "
                f"{config.max_resolution_retries} attempts: " + ", ".join(remaining[:5])
            )

    _refuse_unresolved_batch(config, base_head, label)
    _prune_batch_skipped(config, base_head, sorted(files_to_skip or []))
    if not _git_lines(repo, "diff", "--name-only", base_head):
        log.info("%s: batch became empty after pruning — dropped", label)
        _run_git(repo, ["reset", "--hard", base_head])
        return "clean"

    if git_rev_parse(repo, "HEAD") == base_head:
        _stage_or_escalate(config, state, f"batch ({label})")
        body = "\n".join(f"  - {sha}" for sha in commits)
        git_commit(
            repo,
            f"Port {label}\n\n[ batched upstream commits ]\n{body}",
            trailers=_COAUTHOR_TRAILERS,
        )
    _strip_or_escalate(config, state, base_head, f"batch ({label})")
    return "resolved" if uu_files else "clean"


def _has_conflict_markers(path: str) -> bool:
    """True when a file still carries merge markers (unreadable counts)."""
    try:
        with open(path, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if line.startswith("<<<<<<<") or line.startswith(">>>>>>>"):
                    return True
    except OSError:
        return True
    return False


def _batch_unresolved_paths(config: BugFixConfig, base_head: str) -> list[str]:
    """Paths in the batch that still carry conflict markers.

    Clean paths left unmerged by a session that forgot to stage them are staged
    here, because they are resolved work, not a failure.
    """
    repo = config.repo_path
    unresolved = _conflicted_files(git_status_porcelain(repo))
    stuck = [
        path for path in unresolved if _has_conflict_markers(os.path.join(repo, path))
    ]
    clean = [path for path in unresolved if path not in stuck]
    if clean:
        staged = _run_git(repo, ["add", "--", *clean])
        if staged.success:
            log.info("staged %d resolved path(s) the session left unmerged", len(clean))
        else:
            stuck.extend(clean)

    changed = _git_lines(repo, "diff", "--name-only", base_head)
    for path in changed:
        if path not in stuck and _has_conflict_markers(os.path.join(repo, path)):
            stuck.append(path)
    return sorted(set(stuck))


def _refuse_unresolved_batch(config: BugFixConfig, base_head: str, label: str) -> None:
    """Raise when the batch still carries conflict markers."""
    remaining = _batch_unresolved_paths(config, base_head)
    if remaining:
        raise PipelineEscalation(
            f"{label}: conflict markers remain in {', '.join(remaining[:5])}"
        )


def _prune_batch_skipped(
    config: BugFixConfig, base_head: str, patterns: list[str]
) -> None:
    """Revert or delete skip-listed paths in an uncommitted batch."""
    if not patterns:
        return
    repo = config.repo_path
    changed = set(_git_lines(repo, "diff", "--name-only", base_head))
    changed |= set(_git_lines(repo, "diff", "--name-only", "--cached", base_head))
    changed |= set(_git_lines(repo, "ls-files", "--others", "--exclude-standard"))
    for path in _matching_skip_files(sorted(changed), patterns):
        if git_cat_file_exists(repo, base_head, path):
            _run_git(repo, ["checkout", base_head, "--", path])
            continue
        _run_git(repo, ["rm", "-f", "--ignore-unmatch", "--", path])
        target = os.path.join(repo, path)
        if os.path.exists(target):
            os.remove(target)


def _turbo_complete(claude_config: ClaudeConfig, tracker=None) -> Callable[[str], str]:
    """One direct completion call for a small conflict replacement.

    The per-hunk calls are part of the cherry-pick phase, so their token usage
    belongs in the tracker.  Without this, turbo cost never appears in the
    run summary.  A bounded timeout stops one stuck request from inheriting
    LiteLLM's multi-hour default.
    """

    from auto_bug_fix.turbo.resolver import output_token_cap
    from common import llm_client

    profile = claude_config.profile

    def complete(prompt: str) -> str:
        start = time.monotonic()
        result = llm_client.completion(
            model=claude_config.model,
            messages=[{"role": "user", "content": prompt}],
            profile=profile,
            max_tokens=output_token_cap(prompt),
            timeout=600,
        )
        if tracker is not None:
            tracker.record_query(
                "turbo_hunk",
                start,
                time.monotonic(),
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                model=result.model or claude_config.model,
                profile=profile,
            )
        return result.text

    return complete


def _commit_port_resolution(
    config: BugFixConfig,
    label: str,
    conflict_summary_parts: list[str],
    base_head: str,
) -> bool:
    """Commit the resolved port before any verification runs.

    The turbo resolver stages files but does not commit.  If Phase 4a then runs
    while the cherry-pick is still open, its recovery commit becomes the port
    itself and is titled ``fixup``.  Concluding the cherry-pick with the normal
    ``Port`` commit first keeps the repair commit separate and keeps the
    candidate patch reviewable.
    """

    repo = config.repo_path
    if git_rev_parse(repo, "HEAD") != base_head:
        return True
    summary = (
        "; ".join(conflict_summary_parts) if conflict_summary_parts else "resolved"
    )
    git_commit(
        repo,
        f"Port {label}\n\n[ Conflict summary: {summary} ]",
        trailers=_COAUTHOR_TRAILERS,
    )
    if git_rev_parse(repo, "HEAD") == base_head:
        log.warning(
            "%s: turbo resolution commit did not move HEAD "
            "(empty resolution or a rejecting commit hook)",
            label,
        )
        return False
    return True


def _try_turbo_resolution(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
    commit: str,
    label: str,
    conflict_summary_parts: list[str],
    base_head: str,
    *,
    defer_verify: bool = False,
) -> bool:
    """Resolve remaining conflicts with the turbo path, then verify and finalize.

    Returns ``True`` only after the turbo resolution passed the normal build and
    test check and the existing post-resolution review completed.  A failure in
    resolution or build/test repair returns ``False`` so the caller can reset
    and use the established resolver.  Finalization is deliberately outside
    that fallback: a ``PipelineStop`` or a post-acceptance escalation is the
    pipeline's decision, not a reason to discard and re-resolve the candidate.

    ``defer_verify`` is the series mode: resolve and commit this pick, but do
    not run Phase 4a after every intermediate commit.  The final Phase 4
    build/test (and its one repair pass, if needed) covers the whole series.
    """

    from auto_bug_fix.turbo.runner import resolve_repository, unmerged_paths

    verify_failures_before = list(state.verify_failures)

    def fallback(
        reason: str,
        *,
        repair_failed: bool = False,
        exc: BaseException | None = None,
    ) -> bool:
        state.turbo_port_commit_sha = ""
        if defer_verify:
            state.turbo_series_fallback += 1
        if repair_failed:
            # Phase 4a appends failure evidence for its own attempts.  Drop
            # only that evidence; never wipe entries a caller or earlier phase
            # put there.
            state.verify_failures = [
                entry
                for entry in state.verify_failures
                if entry in verify_failures_before
                or not str(entry.get("phase", "")).startswith("Phase 4a attempt ")
            ]
        if tracker and not defer_verify:
            tracker.record_gate(
                "turbo_resolution",
                "fallback_repair" if repair_failed else "fallback",
            )
            tracker.record_gate("resolution_mode", "turbo_fallback")
        detail = f"{type(exc).__name__}: {exc}" if exc is not None else reason
        state.dossier.add("Turbo fallback", detail, "Phase 2+3a")
        return False

    turbo_start = time.monotonic()
    try:
        turbo_run = resolve_repository(
            config.repo_path,
            _turbo_complete(claude_config, tracker),
            model=claude_config.model,
            write=True,
            use_locator=True,
            use_mechanical=False,
            stop_on_failure=True,
            require_all_text=True,
            guard_manual_edits=False,
        )
    except PipelineStop:
        raise
    except Exception as exc:  # noqa: BLE001 - explicit fallback is the contract
        elapsed = time.monotonic() - turbo_start
        if defer_verify:
            state.turbo_series_attempts += 1
            state.turbo_series_seconds += elapsed
        if tracker and not defer_verify:
            tracker.record_gate("turbo_seconds", f"{elapsed:.1f}")
        log.warning("%s: turbo resolution failed: %s", label, exc)
        return fallback("turbo resolution raised", exc=exc)

    elapsed = time.monotonic() - turbo_start
    model_calls = sum(
        1
        for item in turbo_run.files
        for provenance in item.provenance
        if not provenance.endswith(":locator")
    )
    if defer_verify:
        state.turbo_series_attempts += 1
        state.turbo_series_seconds += elapsed
        state.turbo_series_model_calls += model_calls
    if tracker and not defer_verify:
        tracker.record_gate("turbo_seconds", f"{elapsed:.1f}")
        tracker.record_gate(
            "turbo_conflicts",
            str(sum(item.conflicts for item in turbo_run.files)),
        )
        tracker.record_gate(
            "turbo_resolution",
            "resolved" if turbo_run.ok else "fallback",
        )
        tracker.record_gate(
            "resolution_mode",
            "turbo" if turbo_run.ok else "turbo_fallback",
        )
        tracker.record_gate("turbo_model_calls", str(model_calls))

    if not turbo_run.ok:
        detail = "; ".join(
            f"{item.path}: {item.error or item.status}" for item in turbo_run.files
        )
        state.dossier.add(
            "Turbo resolution",
            f"fallback: {detail or 'incomplete'}",
            "Phase 2+3a",
        )
        diagnostics = [
            diagnostic for item in turbo_run.files for diagnostic in item.diagnostics
        ]
        if diagnostics:
            state.dossier.add(
                "Turbo diagnostics",
                "\n\n".join(diagnostics),
                "Phase 2+3a",
            )
        return fallback(f"turbo resolution incomplete: {detail or 'incomplete'}")

    state.dossier.add(
        "Turbo resolution",
        "\n".join(
            f"{item.path}: {item.status}"
            + (f" ({item.mechanical_rung})" if item.mechanical_rung else "")
            for item in turbo_run.files
        ),
        "Phase 2+3a",
    )

    if unmerged_paths(config.repo_path):
        return fallback("turbo resolution left unmerged paths")

    conflict_summary_parts.append("Turbo hunk resolution")
    if not _commit_port_resolution(config, label, conflict_summary_parts, base_head):
        return fallback("could not commit the turbo port before build/test repair")
    state.turbo_port_commit_sha = git_rev_parse(config.repo_path, "HEAD")
    if tracker and not defer_verify:
        tracker.record_gate("turbo_port_commit", "created")
    if not defer_verify:
        state.dossier.add(
            "Turbo port commit",
            "Committed before build/test repair, so a Phase 4a recovery commit "
            "is a separate fixup rather than the port itself.",
            "Phase 2+3a",
        )

    try:
        fix_diff = _compute_fix_diff(config, commit)
    except PipelineStop:
        raise
    except Exception as exc:  # noqa: BLE001
        return fallback("could not compute the fix diff", exc=exc)

    if _has_build_or_test_commands(config) and not defer_verify:
        # A failing build must improve the turbo candidate, not discard it.
        # Phase 4a runs the project's build/test commands and lets the
        # recovery agent adapt the code in place; the frozen-base reset is
        # reached only if this bounded loop also fails.
        repair_start = time.monotonic()
        try:
            phase_4a_build_recovery(config, claude_config, state, tracker, fix_diff)
        except PipelineStop:
            raise
        except PipelineEscalation as exc:
            if tracker:
                tracker.record_gate(
                    "turbo_repair_seconds",
                    f"{time.monotonic() - repair_start:.1f}",
                )
                tracker.record_gate("turbo_repair", "failed")
            return fallback(
                f"build/test repair failed: {exc}",
                repair_failed=True,
                exc=exc,
            )
        except Exception as exc:  # noqa: BLE001
            if tracker:
                tracker.record_gate(
                    "turbo_repair_seconds",
                    f"{time.monotonic() - repair_start:.1f}",
                )
                tracker.record_gate("turbo_repair", "failed")
            return fallback(
                f"build/test repair raised: {exc}",
                repair_failed=True,
                exc=exc,
            )
        else:
            if tracker:
                tracker.record_gate(
                    "turbo_repair_seconds",
                    f"{time.monotonic() - repair_start:.1f}",
                )
                tracker.record_gate("turbo_repair", "passed")
            state.turbo_verified_head = git_rev_parse(config.repo_path, "HEAD")
            state.turbo_verified_clean = not git_status_porcelain(config.repo_path)
    elif defer_verify:
        if tracker:
            tracker.record_gate("turbo_repair", "deferred")
    elif tracker:
        tracker.record_gate("turbo_repair", "skipped")

    context = create_context_str(claude_config, config)
    _chunk_effort, _chunk_profile = _resolution_effort_override(claude_config, config)
    claude_config_resolve = _phase_config(
        claude_config,
        config,
        effort=_chunk_effort,
        profile=_chunk_profile,
        wall_minutes=config.resolution_wall_minutes,
        max_iterations=config.resolution_max_iterations,
        wrapup_at=config.resolution_wrapup_at,
        idle_turns=config.resolution_idle_turns,
        wall_optimizations=False,
    )
    turbo_conflicted_files = [item.path for item in turbo_run.files if item.conflicts]
    _finalize_resolution(
        config,
        claude_config_resolve,
        state,
        tracker,
        commit,
        label,
        conflict_summary_parts,
        base_head,
        fix_diff,
        context,
        conflicted_files=turbo_conflicted_files,
    )
    if defer_verify:
        state.turbo_series_resolved += 1
        state.turbo_series_port_commits += 1
        if tracker:
            tracker.record_gate("turbo_phase4_reuse", "deferred")
    else:
        state.turbo_phase4_reuse = (
            state.turbo_verified_clean
            and bool(state.turbo_verified_head)
            and git_rev_parse(config.repo_path, "HEAD") == state.turbo_verified_head
            and not git_status_porcelain(config.repo_path)
        )
        if tracker:
            tracker.record_gate(
                "turbo_phase4_reuse",
                "yes" if state.turbo_phase4_reuse else "no",
            )
    return True


def cherry_pick_and_resolve(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
    commit: str,
    label: str,
    files_to_skip: list[str] | None = None,
    drop_empty: bool = False,
    defer_turbo_verify: bool = False,
) -> str:
    """Cherry-pick a single commit trying multiple strategies.

    Returns 'clean' or 'resolved', or raises when resolution is impossible.
    ``drop_empty`` is for an ordered commit series: an upstream commit that
    only touches files absent from the older target becomes empty and must
    be dropped rather than aborting the whole series.  ``defer_turbo_verify``
    keeps turbo as the per-commit resolver but defers build/test and Phase 4a
    to the final Phase 4, as series mode requires.
    """
    # A previous pick in a series may have left a Port SHA behind.  It only
    # describes the current turbo candidate, so clear it before every pick.
    state.turbo_port_commit_sha = ""
    skip_set = set(files_to_skip or [])
    outcome, uu_files, conflict_summary_parts = _apply_cherry_pick(
        config, state, commit, label, skip_set, drop_empty=drop_empty
    )
    if outcome != "conflicts":
        return outcome
    base_head = git_rev_parse(config.repo_path, "HEAD")
    uu_files = _resolve_conflicts_mechanically(
        config, state, tracker, commit, label, uu_files, conflict_summary_parts
    )

    if uu_files and config.turbo:
        turbo_untracked_before = set(_untracked_paths(config.repo_path))
        if _try_turbo_resolution(
            config,
            claude_config,
            state,
            tracker,
            commit,
            label,
            conflict_summary_parts,
            base_head,
            defer_verify=defer_turbo_verify,
        ):
            return "resolved"
        log.warning(
            "%s: turbo resolution did not verify — falling back to the "
            "established resolver",
            label,
        )
        git_cherry_pick_abort(config.repo_path)
        git_reset_hard(config.repo_path, base_head)
        _clean_new_untracked_paths(config, turbo_untracked_before)
        _clean_untracked_fix_paths(config, commit)
        outcome, uu_files, conflict_summary_parts = _apply_cherry_pick(
            config, state, commit, label, skip_set, drop_empty=drop_empty
        )
        if outcome != "conflicts":
            if tracker:
                tracker.record_gate(
                    "resolution_mode",
                    "mechanical" if outcome == "resolved" else "clean",
                )
            return outcome
        uu_files = _resolve_conflicts_mechanically(
            config, state, tracker, commit, label, uu_files, conflict_summary_parts
        )

    if uu_files and config.fused_resolution:
        fused_result = _run_fused_resolution(
            config,
            claude_config,
            state,
            tracker,
            commit=commit,
            label=label,
            base_head=base_head,
            conflicted_files=uu_files,
            files_to_skip=sorted(skip_set),
            conflict_summary_parts=conflict_summary_parts,
        )
        if fused_result:
            return fused_result
        log.warning(
            "%s: fused resolution did not finish — retrying with the per-chunk "
            "resolver",
            label,
        )
        if tracker:
            tracker.record_gate("resolution_mode", "fused_fallback")
        # Reset and clean: a failed session may have written untracked files
        # that would block the fresh cherry-pick.
        _discard_fused_session(config.repo_path, base_head)
        outcome, uu_files, conflict_summary_parts = _apply_cherry_pick(
            config, state, commit, label, skip_set, drop_empty=drop_empty
        )
        if outcome != "conflicts":
            if tracker:
                tracker.record_gate(
                    "resolution_mode",
                    "mechanical" if outcome == "resolved" else "clean",
                )
            return outcome
        uu_files = _resolve_conflicts_mechanically(
            config, state, tracker, commit, label, uu_files, conflict_summary_parts
        )

    original_uu_files = list(uu_files)
    fix_diff = _compute_fix_diff(config, commit)
    context = create_context_str(claude_config, config)
    priority = state.priority_files if state.priority_files else state.allowed_modules

    _chunk_effort, _chunk_profile = _resolution_effort_override(claude_config, config)
    claude_config_resolve = _phase_config(
        claude_config,
        config,
        effort=_chunk_effort,
        profile=_chunk_profile,
        wall_minutes=config.resolution_wall_minutes,
        # The per-chunk resolver and its retries run the same long session as
        # the fused one; without an explicit cap they fall back to the
        # runner's 9999 iterations (measured: PHP 8.1 retries ran 828 and 495
        # turns, 2 h each).
        max_iterations=config.resolution_max_iterations,
        wrapup_at=config.resolution_wrapup_at,
        idle_turns=config.resolution_idle_turns,
        wall_optimizations=False,
    )

    if not uu_files:
        if tracker:
            tracker.record_gate("resolution_mode", "mechanical")
        return _finalize_resolution(
            config,
            claude_config_resolve,
            state,
            tracker,
            commit,
            label,
            conflict_summary_parts,
            base_head,
            fix_diff,
            context,
            conflicted_files=original_uu_files,
        )

    if tracker:
        # The established per-chunk resolver is now responsible for the
        # candidate.  Do not leave the fallback mode crediting turbo for
        # a tree it did not produce.
        tracker.record_gate("resolution_mode", "per_chunk")

    followup_note = ""
    if state.followup_fixes and _is_followup_target(config.repo_path, commit, state):
        followup_note = "\n".join(f"  - {f}" for f in state.followup_fixes)

    _max_diff, max_chunk = _diff_char_caps(config)
    CHUNK_SIZE = 30 if max_chunk <= 50_000 else 45

    for attempt in range(1, config.max_resolution_retries + 1):
        if len(uu_files) > CHUNK_SIZE:
            if len(uu_files) > 100:
                chunk_size = 10 if max_chunk <= 50_000 else 15
            elif len(fix_diff) > max_chunk:
                chunk_size = 15 if max_chunk <= 50_000 else 20
            else:
                chunk_size = CHUNK_SIZE
            log.info(
                "%s attempt %d/%d — resolving %d conflicts in chunks of %d",
                label,
                attempt,
                config.max_resolution_retries,
                len(uu_files),
                chunk_size,
            )
            for chunk_start in range(0, len(uu_files), chunk_size):
                chunk = uu_files[chunk_start : chunk_start + chunk_size]
                log.info(
                    "%s: chunk %d-%d of %d",
                    label,
                    chunk_start + 1,
                    chunk_start + len(chunk),
                    len(uu_files),
                )
                chunk_diff = _compute_fix_diff(config, commit, for_files=chunk)
                prompt = NarrowResolutionAgentPrompt(
                    fix_diff=chunk_diff,
                    conflicted_files=chunk,
                    context=context,
                    allowed_modules=priority,
                    triage_assessment=(
                        json.dumps(state.triage_assessment, indent=2)
                        if state.triage_assessment
                        else ""
                    ),
                    target_branch=config.target_branch,
                    baseline_ref=base_head,
                    followup_fixes=followup_note,
                    external_context_section=_external_context_section(
                        config, "resolution", files=chunk
                    ),
                )
                with _agent_commit_guard(
                    config, state, f"Phase 3a ({label})", base_head
                ):
                    asyncio.run(
                        claude_run(
                            claude_config_resolve, [prompt.prompt()], tracker=tracker
                        )
                    )
        else:
            prompt = NarrowResolutionAgentPrompt(
                fix_diff=fix_diff,
                conflicted_files=uu_files,
                context=context,
                allowed_modules=priority,
                triage_assessment=(
                    json.dumps(state.triage_assessment, indent=2)
                    if state.triage_assessment
                    else ""
                ),
                target_branch=config.target_branch,
                baseline_ref=base_head,
                followup_fixes=followup_note,
                external_context_section=_external_context_section(
                    config, "resolution", files=uu_files
                ),
            )
            log.info(
                "%s attempt %d/%d — resolving %d conflicts",
                label,
                attempt,
                config.max_resolution_retries,
                len(uu_files),
            )
            with _agent_commit_guard(config, state, f"Phase 3a ({label})", base_head):
                asyncio.run(
                    claude_run(
                        claude_config_resolve, [prompt.prompt()], tracker=tracker
                    )
                )

        remaining = git_status_porcelain(config.repo_path)
        still_conflicted = _has_conflicts(remaining)
        if not still_conflicted:
            conflict_summary_parts.append(
                f"LLM resolved {len(original_uu_files)} source conflicts ({attempt} attempt(s))"
            )
            return _finalize_resolution(
                config,
                claude_config_resolve,
                state,
                tracker,
                commit,
                label,
                conflict_summary_parts,
                base_head,
                fix_diff,
                context,
                conflicted_files=original_uu_files,
            )
        log.warning(
            "%s: attempt %d: %d conflicts remain", label, attempt, len(still_conflicted)
        )
        uu_files = _conflicted_files(still_conflicted)

    git_cherry_pick_abort(config.repo_path)
    raise PipelineEscalation(
        f"{label}: failed after {config.max_resolution_retries} attempts"
    )


def _committed_conflict_markers(repo: str, base_head: str) -> list[str]:
    """Files changed since *base_head* that carry both conflict markers."""
    marked: list[str] = []
    for path in git_diff_name_only_range(repo, base_head, "HEAD"):
        abs_path = os.path.join(repo, path)
        if not os.path.isfile(abs_path) or os.path.getsize(abs_path) > 5_000_000:
            continue
        try:
            with open(abs_path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        if _MARKER_START_RE.search(text) and _MARKER_END_RE.search(text):
            marked.append(path)
    return marked


_FUSED_RESOLUTION_SCOPE = (
    "One resolution session produced this backport. The per-chunk resolver, "
    "substitution/rename/snap-back post-passes, "
    "token/line-provenance/dead-config audits, the evidence-fed verification "
    "agent and Phase 3b's rollback point did not run. Phase 4 build/test, 4.1 "
    "checks and 4.5 range-diff still apply. In-session self-review (Task E) "
    "and the triage-blind review (3a.2) depend on `blind_review` and the "
    "review thresholds; see the `blind_review` gate for what actually ran."
)


def _fused_resolution_unmatched(config: BugFixConfig) -> bool:
    """True when the fused result cannot be tied to the fix's changes.

    Line-level overlap is the only reliable signal: a merge-based fix spans many
    commits while the backport is squashed into one, so range-diff reports
    unmatched rows however faithful the port is. A session that changed nothing
    relevant shares none of the fix's lines and still goes to the per-chunk
    resolver.
    """
    return not _shares_content_with_fix(config)


def _resolved_hunk_count(repo: str, base_head: str, files: list[str]) -> int:
    """Hunks the resolution changed in the conflicted files.

    The review gate cares about the size of the adaptation, not only how
    many files conflicted: a single-file conflict can carry the whole port.
    Fails safe — an uncountable diff reports a count above any threshold so
    the review still runs.
    """
    if not files:
        return 0
    try:
        result = subprocess.run(
            ["git", "diff", "--no-color", base_head, "HEAD", "--", *files],
            cwd=repo,
            capture_output=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return sys.maxsize
    if result.returncode != 0:
        return sys.maxsize
    text = result.stdout.decode("utf-8", errors="replace")
    return sum(1 for line in text.split("\n") if line.startswith("@@"))


def _blind_review_gate(
    config: BugFixConfig,
    repo: str,
    base_head: str,
    conflicted_files: list[str],
) -> tuple[bool, int, int]:
    """Apply the profile's review thresholds to one resolution.

    Fused and per-chunk/turbo resolutions must use the same gate; otherwise
    ``quick`` skips review for a small fused resolution but pays for one after
    a small turbo resolution.
    """

    resolved_hunks = _resolved_hunk_count(repo, base_head, conflicted_files)
    # 0/0 means "review every resolution", including a mechanical resolution
    # that no longer has an unmerged file to count.
    always_review = (
        config.review_min_conflicts == 0 and config.review_min_resolved_hunks == 0
    )
    warranted = (
        always_review
        or len(conflicted_files) > config.review_min_conflicts
        or resolved_hunks > config.review_min_resolved_hunks
    )
    return warranted, len(conflicted_files), resolved_hunks


def _run_fused_resolution(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
    *,
    commit: str,
    label: str,
    base_head: str,
    conflicted_files: list[str],
    files_to_skip: list[str],
    conflict_summary_parts: list[str],
) -> str | None:
    """One session to resolve, complete, build/test, review and commit.

    Returns "resolved", or None when the caller must redo the cherry-pick and
    use the per-chunk resolver.
    """
    repo = config.repo_path
    # Entries added during a failed attempt must not claim work the fallback
    # discarded.
    dossier_mark = len(state.dossier.items) if state.dossier else None

    def reject_attempt() -> None:
        if dossier_mark is not None and state.dossier is not None:
            del state.dossier.items[dossier_mark:]

    report_path = os.path.join(
        _fused_artifact_dir(tracker), FUSED_RESOLUTION_REPORT_FILE
    )
    followup_fixes = (
        "\n".join(f"  - {f}" for f in state.followup_fixes)
        if state.followup_fixes and _is_followup_target(repo, commit, state)
        else ""
    )
    triage_regeneration = state.triage_assessment.get("regeneration_commands")
    prompt = FusedResolutionPrompt(
        context=create_context_str(claude_config, config),
        fix_diff=_fix_diff_for_prompt(config, commit),
        fix_commit=commit,
        conflicted_files=conflicted_files,
        triage_assessment=(
            json.dumps(state.triage_assessment, indent=2)
            if state.triage_assessment
            else ""
        ),
        build_command=config.build_command,
        test_command=config.test_command,
        check_commands=_fused_check_commands(state),
        regeneration_commands=[
            cmd for cmd in _strings(triage_regeneration) if cmd.strip()
        ],
        files_to_skip=files_to_skip,
        baseline_ref=base_head,
        target_branch=config.target_branch,
        report_path=report_path,
        followup_fixes=followup_fixes,
        external_context_section=_external_context_section(config, "resolution"),
        self_review=(
            not config.blind_review
            or config.review_min_conflicts > 0
            or config.review_min_resolved_hunks > 0
        ),
    )
    log.info(
        "%s: fused session — resolving %d conflicts in one prompt",
        label,
        len(conflicted_files),
    )
    if tracker:
        tracker.record_gate("resolution_mode", "fused")
    _resolution_effort, _resolution_profile = _resolution_effort_override(
        claude_config, config
    )
    _run_fused_session(
        config,
        claude_config,
        state,
        prompt.prompt(),
        tracker,
        max_iterations=config.resolution_max_iterations,
        wrapup_at=config.resolution_wrapup_at,
        idle_turns=config.resolution_idle_turns,
        wall_minutes=config.resolution_wall_minutes,
        wall_optimizations=False,
        effort=_resolution_effort,
        profile=_resolution_profile,
        tool_extra_paths=[report_path],
        wrapup_message=(
            "You have used many turns. Stop exploring and re-verifying. Make "
            "only essential edits, run the build and test once, commit, write "
            f"{report_path}, and finish. Do not re-run a check that already "
            "passed."
        ),
    )
    _add_fused_report_to_dossier(state, report_path)
    carriers = _changed_packaging_paths(repo, f"{base_head}..HEAD")
    if carriers and tracker:
        tracker.record_gate("resolution_carrier", "packaging")

    # Every later gate compares trees, so a session that reset to another
    # commit would pass them while silently dropping base_head's commits.
    if not git_is_ancestor(repo, base_head, "HEAD"):
        log.warning("%s: fused session rewrote history — falling back", label)
        reject_attempt()
        return None

    remaining = _conflicted_files(git_status_porcelain(repo))
    if remaining:
        log.warning("%s: fused session left %d conflicts", label, len(remaining))
        reject_attempt()
        return None
    if git_rev_parse(repo, "HEAD") == base_head:
        if not _non_artifact_dirt(config):
            log.warning("%s: fused session changed nothing", label)
            reject_attempt()
            return None
        git_commit(
            repo,
            f"Port {label}\n\n[ Fused resolution session ]",
            trailers=_COAUTHOR_TRAILERS,
        )
        if git_rev_parse(repo, "HEAD") == base_head:
            log.warning("%s: fused changes could not be committed", label)
            reject_attempt()
            return None
    if _non_artifact_dirt(config):
        # Leftover edits would affect the verified build but miss the
        # candidate patch, so fold them into the session's commit.
        _run_git(repo, ["add", "-A"])
        git_amend(repo)
        log.info("%s: committed leftover session edits", label)
    _strip_or_escalate(config, state, base_head, f"Phase 2+3a fused ({label})")
    markers = _committed_conflict_markers(repo, base_head)
    if markers:
        log.warning(
            "%s: fused session committed conflict markers in %d files",
            label,
            len(markers),
        )
        reject_attempt()
        return None
    stripped = _strip_session_scratch(
        repo, base_head, keep=set(state.seed), build_dir=config.build_dir
    )
    if stripped is None:
        log.warning("%s: could not strip session scratch cleanly — falling back", label)
        reject_attempt()
        return None
    if stripped and state.dossier:
        state.dossier.add(
            "Build scratch stripped from fused commit",
            "\n".join(stripped[:50])
            + (f"\n... and {len(stripped) - 50} more" if len(stripped) > 50 else ""),
            "Phase 2+3a fused session",
        )
    if _fused_resolution_unmatched(config):
        # Relatedness is a heuristic.  The session already committed, passed
        # its own build/tests and is about to get an independent review; a low
        # line overlap must not throw that work away.  Record it for humans.
        log.warning(
            "%s: low line overlap with the fix — keeping the fused result "
            "(build/test + 3a.2 decide)",
            label,
        )
        if tracker:
            tracker.record_gate("semantic_equivalence", "fused_unmatched")
            tracker.record_gate("fused_relatedness", "advisory")
        if state.dossier:
            state.dossier.add(
                "Fused relatedness",
                "Line overlap with the fix is low; the fused commit is kept and "
                "the independent review decides.  Treat the semantic-equivalence "
                "gate as a human spot-check, not a fallback.",
                "Phase 2+3a fused session",
            )
    review_warranted, review_conflicts, resolved_hunks = _blind_review_gate(
        config, repo, base_head, conflicted_files
    )
    if config.blind_review and review_warranted:
        _run_triage_blind_review(
            config,
            _phase_config(claude_config, config, wall_minutes=config.aux_wall_minutes),
            state,
            tracker,
            base_head,
        )
    elif config.blind_review:
        log.info(
            "Phase 3a.2 — blind review skipped: %d conflict(s) / %d hunk(s) "
            "<= review_min_conflicts=%d, review_min_resolved_hunks=%d",
            review_conflicts,
            resolved_hunks,
            config.review_min_conflicts,
            config.review_min_resolved_hunks,
        )
        if tracker is not None:
            tracker.record_gate(
                "blind_review",
                f"skipped ({review_conflicts} files / "
                f"{resolved_hunks} hunks below thresholds)",
            )
    if config.blind_review:
        # Post-review guard, in both branches: a review that ran, a review
        # that was gated off, must both leave a fallback-safe tree.
        if not git_is_ancestor(repo, base_head, "HEAD") or (
            git_rev_parse(repo, "HEAD") == base_head
        ):
            log.warning("%s: blind review rewrote history — falling back", label)
            reject_attempt()
            return None
        markers = _committed_conflict_markers(repo, base_head)
        if markers:
            log.warning(
                "%s: blind review committed conflict markers in %d files",
                label,
                len(markers),
            )
            reject_attempt()
            return None
        _strip_or_escalate(config, state, base_head, f"Phase 3a fused ({label})")
    if state.dossier:
        state.dossier.add(
            "Fused resolution",
            f"{len(conflicted_files)} source conflicts resolved in one session; "
            "completion, build/test and checks ran in-session. Review depth "
            "depends on the blind_review gate (Task E and/or 3a.2).",
            "Phase 2+3a fused session",
        )
        state.dossier.add(
            "Evidence scope (fused resolution)",
            _FUSED_RESOLUTION_SCOPE,
            "Phase 2+3a fused session",
        )
    conflict_summary_parts.append(
        f"Fused session resolved {len(conflicted_files)} source conflicts "
        "in one prompt"
    )
    state.fused_resolution_ran = True
    return "resolved"


def _is_followup_target(repo_path: str, commit: str, state: PipelineState) -> bool:
    """True if the follow-up fixes scanned in Phase 0 refer to this commit.

    Prerequisite ports go through the same resolution path but must not be
    told that the main commit's follow-ups correct THEM.
    """
    if not state.followup_fixes_commit:
        return False
    try:
        return git_rev_parse(repo_path, commit) == state.followup_fixes_commit
    except RuntimeError:
        return False


def _repair_touched_paths(repo: str, base_head: str) -> set[str]:
    """Paths changed by commits after the first port commit.

    The turbo path commits the port first, then lets Phase 4a add repair
    fixups.  The deterministic formatting passes must not rewrite those files:
    a snap-back to source bytes can undo the exact target-API adaptation the
    repair just made.
    """

    commits = _git_lines(repo, "rev-list", "--reverse", f"{base_head}..HEAD")
    if len(commits) < 2:
        return set()
    paths: set[str] = set()
    for sha in commits[1:]:
        paths.update(_git_lines(repo, "diff", "--name-only", f"{sha}^", sha))
    return paths


def _finalize_resolution(
    config: BugFixConfig,
    claude_config_resolve: ClaudeConfig,
    state: PipelineState,
    tracker,
    commit: str,
    label: str,
    conflict_summary_parts: list[str],
    base_head: str,
    fix_diff: str,
    context: str,
    conflicted_files: list[str] | None = None,
) -> str:
    """Commit the resolution, run deterministic post-passes, then Phase 3a.1.

    Post-passes read only the upstream history and the target branch:
    - substitution mining + auto-apply of unambiguous downstream renames
      whose upstream form does not exist on the target at all
    - whitespace snap-back of LLM-drifted lines to source bytes
    - token audit + optional per-file checks, injected as evidence into the
      Phase 3a.1 verification agent
    """
    repo = config.repo_path

    # The resolution agent is instructed to commit; conclude the cherry-pick
    # ourselves if it didn't.  The turbo path has already done this before
    # its build/test repair, so this is normally a no-op there.
    if not _commit_port_resolution(config, label, conflict_summary_parts, base_head):
        # Empty resolution or a rejecting commit hook — never amend or
        # post-process base_head itself.
        log.warning(
            "%s: resolution commit did not move HEAD — skipping post-passes", label
        )
        return "resolved"

    # The resolution agent commits for itself, so the staging guard never ran
    # over what it committed. Take build output back out before anything
    # downstream reads the range as "the fix".
    _strip_or_escalate(config, state, base_head, f"Phase 3a ({label})")

    # Series mode: a resolver may reintroduce upstream-only files (fuzzers, CI
    # config) that the skip set already excluded. Prune them from the commit
    # the same way a clean cherry-pick is pruned.
    if config.source_fix_commits:
        skip_patterns = sorted(state.triage_assessment.get("files_to_skip") or [])
        if skip_patterns:
            pruned, emptied = _prune_skipped_from_commit(repo, base_head, skip_patterns)
            if pruned:
                log.info(
                    "%s: pruned %d skip-listed file(s) from the resolution commit",
                    label,
                    len(pruned),
                )
                if state.dossier:
                    state.dossier.add(
                        f"{label}: skipped files pruned from the resolution",
                        "\n".join(pruned[:50]),
                        "Phase 3a (commit series)",
                    )
            if emptied:
                log.info("%s: resolution commit became empty — dropped", label)
                return "resolved"

    changed_files = git_diff_name_only_range(repo, base_head, "HEAD")
    packaging_only = _packaging_only(changed_files)
    repair_paths = (
        _repair_touched_paths(repo, base_head)
        if config.turbo and state.turbo_port_commit_sha
        else set()
    )
    if repair_paths and state.dossier:
        state.dossier.add(
            "Post-passes protected build/test repair",
            "Skipped deterministic rewrites for files changed by Phase 4a: "
            + ", ".join(sorted(repair_paths)),
            "Phase 3a post-pass",
        )
    if packaging_only:
        log.info(
            "Evidence checks: source is delivered via packaging carriers; "
            "skipping token/line audits and snapback"
        )
        if tracker:
            tracker.record_gate("evidence_scope", "packaging")
        if state.dossier:
            state.dossier.add(
                "Evidence scope (packaging)",
                "Source changes are delivered inside packaging patch files; "
                "token/line audits and snapback need a source tree and are "
                "skipped.  Build, tests and independent review carry the evidence.",
                "Phase 3a post-pass",
            )

    findings = []
    line_findings = []
    applied_subs: dict[str, str] = {}
    advisory_subs: dict[str, str] = {}
    auto_restored: dict[str, int] = {}
    file_check_failures: list[str] = []
    marker_files: list[str] = []

    # --- Deterministic rewrites (run before any auditing) -----------------
    if config.evidence_checks and not packaging_only:
        try:
            port_diff = subprocess.run(
                ["git", "diff", base_head, "HEAD"],
                cwd=repo,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            ).stdout
            added_by_file = added_lines_by_file(port_diff)
            # Mining references base_head — the tree the port actually lands
            # on (target tip PLUS ported prerequisites/tests). Using the bare
            # target branch would mine a ported prerequisite's own rename
            # backwards and mechanically revert it.
            mined = mine_substitutions(
                repo, f"{commit}^1", base_head, sorted(added_by_file)
            )
            guarded = {
                old: new
                for old, new in mined.items()
                if not token_exists_on_ref(repo, base_head, old)
            }
            advisory_subs = {o: n for o, n in mined.items() if o not in guarded}
            for f in changed_files:
                if f in repair_paths:
                    continue
                abs_path = os.path.join(repo, f)
                if not guarded or not os.path.isfile(abs_path):
                    continue
                try:
                    with open(abs_path, encoding="utf-8", newline="") as fh:
                        current = fh.read()
                except (UnicodeDecodeError, OSError):
                    continue
                preimage = _git_blob(repo, base_head, f) or ""
                new_text, hits = apply_substitutions(current, preimage, guarded)
                if hits:
                    with open(abs_path, "w", encoding="utf-8", newline="") as fh:
                        fh.write(new_text)
                    for token in hits:
                        applied_subs[token] = guarded[token]
            if applied_subs:
                log.info(
                    "Auto-applied downstream substitutions: %s",
                    ", ".join(f"{o}->{n}" for o, n in sorted(applied_subs.items())),
                )
                if state.dossier:
                    state.dossier.add(
                        "Auto-applied downstream substitutions",
                        "\n".join(
                            f"{o} -> {n}" for o, n in sorted(applied_subs.items())
                        ),
                        "Phase 3a post-pass (mined from upstream-base vs target delta)",
                    )

            # Deterministically restore fix bytes for pure token-renames: the
            # clearest three-way violations must not depend on the verifier's
            # obedience. Guards inside the finder ensure every restored token
            # exists on the target.
            restorations = find_pure_rename_restorations(
                repo, base_head, commit, port_diff
            )
            restorations = {
                f: items for f, items in restorations.items() if f not in repair_paths
            }
            for f, items in restorations.items():
                abs_path = os.path.join(repo, f)
                if not os.path.isfile(abs_path):
                    continue
                try:
                    with open(abs_path, encoding="utf-8", newline="") as fh:
                        lines = fh.read().split("\n")
                except (UnicodeDecodeError, OSError):
                    continue
                changed = False
                for lineno, old_line, fix_line in items:
                    idx = lineno - 1
                    if not (0 <= idx < len(lines)):
                        continue
                    # Diff-derived lines lose their \r; the worktree keeps it.
                    eol = "\r" if lines[idx].endswith("\r") else ""
                    if lines[idx].rstrip("\r") == old_line:
                        lines[idx] = fix_line + eol
                        auto_restored[f] = auto_restored.get(f, 0) + 1
                        changed = True
                if changed:
                    with open(abs_path, "w", encoding="utf-8", newline="") as fh:
                        fh.write("\n".join(lines))
            if auto_restored:
                log.info(
                    "Auto-restored fix bytes for %d pure-renamed lines in %d files",
                    sum(auto_restored.values()),
                    len(auto_restored),
                )
                if state.dossier:
                    state.dossier.add(
                        "Fix lines auto-restored (pure renames)",
                        "\n".join(
                            f"{f}: {n} lines" for f, n in sorted(auto_restored.items())
                        ),
                        "Phase 3a post-pass",
                    )
        except Exception as e:
            log.warning("Evidence checks failed (continuing): %s", e)

    if config.snapback and not packaging_only:
        try:
            snap_counts = snap_back_files(
                repo,
                [f for f in changed_files if f not in repair_paths],
                base_head,
                commit,
            )
            if snap_counts:
                log.info(
                    "Snap-back: restored source bytes in %d files (%d lines)",
                    len(snap_counts),
                    sum(snap_counts.values()),
                )
                if state.dossier:
                    state.dossier.add(
                        "Snap-back (drifted formatting restored to source bytes)",
                        "\n".join(
                            f"{f}: {n} lines" for f, n in sorted(snap_counts.items())
                        ),
                        "Phase 3a post-pass",
                    )
        except Exception as e:
            log.warning("Snap-back failed (continuing): %s", e)

    if git_diff_name_only(repo):
        subprocess.run(["git", "add", "-u"], cwd=repo, capture_output=True)
        if repair_paths:
            # HEAD is the Phase 4a fixup.  Amending it would fold formatting
            # rewrites of port-only files into the repair commit; keep them in
            # a separate, clearly labelled fixup instead.
            head_before_post_passes = git_rev_parse(repo, "HEAD")
            git_commit(
                repo,
                f"fixup: post-resolution rewrites for {config.issue_id}",
                trailers=_COAUTHOR_TRAILERS,
            )
            if git_rev_parse(repo, "HEAD") == head_before_post_passes:
                raise PipelineEscalation(
                    "post-resolution rewrites could not be committed"
                )
        else:
            git_amend(repo)
        changed_files = git_diff_name_only_range(repo, base_head, "HEAD")
        packaging_only = _packaging_only(changed_files)

    # --- Deterministic audits (on the final rewritten state) --------------
    current_texts: dict[str, str] = {}
    for f in changed_files:
        abs_path = os.path.join(repo, f)
        if not os.path.isfile(abs_path):
            continue
        try:
            with open(abs_path, encoding="utf-8", newline="") as fh:
                current_texts[f] = fh.read()
        except (UnicodeDecodeError, OSError):
            continue

    try:
        # Require BOTH an opening and closing marker: a lone seven-equals
        # line is legitimate content (doc tables, setext underlines).
        marker_files = [
            f
            for f, text in current_texts.items()
            if _MARKER_START_RE.search(text) and _MARKER_END_RE.search(text)
        ]
        if marker_files:
            log.warning(
                "Conflict markers committed in %d files: %s",
                len(marker_files),
                ", ".join(marker_files),
            )
            if tracker:
                tracker.record_gate("conflict_markers", f"{len(marker_files)} files")
            if state.dossier:
                state.dossier.add(
                    "Conflict markers committed",
                    "\n".join(marker_files),
                    "Phase 3a post-pass (deterministic scan)",
                )
    except Exception as e:
        log.warning("Conflict-marker scan failed (continuing): %s", e)

    if config.evidence_checks and not packaging_only:
        try:
            port_diff = subprocess.run(
                ["git", "diff", base_head, "HEAD"],
                cwd=repo,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            ).stdout
            added_by_file = added_lines_by_file(port_diff)
            findings = audit_added_tokens(repo, base_head, commit, added_by_file)
            port_changes = port_line_changes(port_diff)
            annotate_dead_config(
                findings,
                port_changes,
                current_texts,
                lambda s: target_config_state(repo, base_head, s),
            )
            if findings:
                log.info(
                    "Token audit: %d identifiers flagged (%s)",
                    len(findings),
                    ", ".join(f.token for f in findings[:8]),
                )
            if tracker:
                tracker.record_gate("token_audit", f"{len(findings)} flagged")

            line_findings = audit_line_provenance(
                repo,
                base_head,
                commit,
                port_diff,
                current_texts,
                substitutions=applied_subs,
            )
            if line_findings:
                log.info(
                    "Three-way discipline: %d line findings (%s)",
                    len(line_findings),
                    ", ".join(sorted({lf.kind for lf in line_findings})),
                )
            if tracker:
                tracker.record_gate("line_provenance", f"{len(line_findings)} findings")
        except Exception as e:
            log.warning("Evidence audits failed (continuing): %s", e)

    if config.file_check_command:
        try:
            file_check_failures = run_file_checks(
                repo, changed_files, config.file_check_command, config.command_timeout
            )
            if file_check_failures:
                log.warning(
                    "Per-file checks failed for %d files", len(file_check_failures)
                )
                if state.dossier:
                    state.dossier.add(
                        "Per-file check failures",
                        "\n".join(file_check_failures),
                        "Phase 3a post-pass",
                    )
        except Exception as e:
            log.warning("Per-file checks failed to run (continuing): %s", e)

    followups = state.followup_fixes if _is_followup_target(repo, commit, state) else []
    evidence_report = render_evidence(
        findings,
        applied_subs,
        advisory_subs,
        followups,
        file_check_failures,
        line_findings=line_findings,
        conflict_marker_files=marker_files,
        auto_restored=auto_restored,
    )

    current_diff = _safe_git_diff(repo, base_head)
    if config.post_resolution_check and current_diff.strip():
        log.info("Phase 3a.1 — post-resolution adaptation check")
        check_prompt = PostResolutionCheckPrompt(
            context=context,
            fix_diff=fix_diff,
            current_diff=current_diff,
            target_branch=config.target_branch,
            triage_assessment=(
                json.dumps(state.triage_assessment, indent=2)
                if state.triage_assessment
                else ""
            ),
            evidence_report=evidence_report,
            baseline_ref=base_head,
            external_context_section=_external_context_section(config, "verification"),
        )
        try:
            asyncio.run(
                claude_run(
                    claude_config_resolve, [check_prompt.prompt()], tracker=tracker
                )
            )
        except Exception:
            log.warning(
                "Phase 3a.1 — post-resolution check failed, continuing with existing resolution"
            )
        else:
            # No snap-back after the verifier: its deliberate corrections must
            # never be rewritten, and every pre-verifier line was already
            # snapped with the same sources — a second pass could only undo
            # the verifier's work (observed on real runs) or do nothing.
            post_status = git_status_porcelain(repo)
            if post_status:
                subprocess.run(["git", "add", "-u"], cwd=repo, capture_output=True)
                git_commit(
                    repo,
                    "fixup: adapt backport to target branch API",
                    trailers=_COAUTHOR_TRAILERS,
                )
                log.info("Phase 3a.1 — post-resolution check committed adaptations")
            if config.evidence_checks and findings:
                try:
                    port_diff = subprocess.run(
                        ["git", "diff", base_head, "HEAD"],
                        cwd=repo,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    ).stdout
                    remaining = audit_added_tokens(
                        repo, base_head, commit, added_lines_by_file(port_diff)
                    )
                    if tracker:
                        tracker.record_gate(
                            "token_audit_post", f"{len(remaining)} remaining"
                        )
                    if remaining:
                        log.warning(
                            "Token audit: %d identifiers still flagged after Phase 3a.1",
                            len(remaining),
                        )
                        if state.dossier:
                            state.dossier.add(
                                "Token audit — unresolved after Phase 3a.1",
                                "\n".join(
                                    f"{f.token} [{f.status}] in {', '.join(sorted(set(f.files))[:3])}"
                                    for f in remaining
                                ),
                                "Phase 3a.1 advisory re-audit",
                            )
                except Exception as e:
                    log.warning("Post-3a.1 token re-audit failed: %s", e)

    if config.blind_review:
        if conflicted_files is None:
            # Direct callers may not know the conflict set.  Preserve the
            # conservative old behaviour and review; the pipeline passes the
            # exact set so the profile gate applies.
            review_warranted, review_conflicts, resolved_hunks = (True, 0, 0)
        else:
            review_warranted, review_conflicts, resolved_hunks = _blind_review_gate(
                config, repo, base_head, conflicted_files
            )
        if review_warranted:
            _run_triage_blind_review(
                config,
                claude_config_resolve,
                state,
                tracker,
                base_head,
            )
        else:
            log.info(
                "Phase 3a.2 — blind review skipped: %d conflict(s) / %d hunk(s) "
                "<= review_min_conflicts=%d, review_min_resolved_hunks=%d",
                review_conflicts,
                resolved_hunks,
                config.review_min_conflicts,
                config.review_min_resolved_hunks,
            )
            if tracker is not None:
                tracker.record_gate(
                    "blind_review",
                    f"skipped ({review_conflicts} files / "
                    f"{resolved_hunks} hunks below thresholds)",
                )

    # The Phase 3a.1 and 3a.2 agents commit for themselves too, after the
    # strip above — run the guard once more over everything they added.
    _strip_or_escalate(config, state, base_head, f"Phase 3a ({label})")

    return "resolved"


def _run_triage_blind_review(
    config: BugFixConfig,
    claude_config_resolve: ClaudeConfig,
    state: PipelineState,
    tracker,
    base_head: str,
) -> None:
    """One triage-blind review of the current resolution (Phase 3a.2).

    Runs in the ladder and after a fused resolution session: the resolver has
    seen the fix and its own adaptations, so an independent read of the diff is
    the check that catches anchoring errors.
    """
    repo = config.repo_path
    if not _worktree_changed(config, base_head):
        if tracker is not None:
            tracker.record_gate("blind_review", "skipped (no changes)")
        return
    head_before = git_rev_parse(repo, "HEAD")
    # The overview is unconditional: the review is cheap to compact, and the
    # prompt tells the reviewer how to fetch exact bytes.
    current_diff = _compact_diff_overview(config, base_head)
    log.info("Phase 3a.2 — triage-blind independent review")
    prompt = TriageBlindReviewPrompt(
        context=create_context_str(claude_config_resolve, config),
        # The full fix diff is resent on every review turn; the reviewer
        # fetches exact per-file bytes with `git show`.
        fix_diff=_compact_fix_overview(config, config.source_fix_commit),
        current_diff=current_diff,
        target_branch=config.target_branch,
        baseline_ref=base_head,
        external_context_section=_external_context_section(config, "review"),
    )
    # Review is bounded: it verifies and corrects, it does not re-resolve.
    # It is read-only by design, so the wall tool set would only add schema
    # tokens to every turn.
    review_config = replace(
        claude_config_resolve,
        max_iterations=config.review_max_iterations,
        wrapup_at=config.review_wrapup_at,
        idle_turns=config.review_idle_turns,
        wall_optimizations=False,
        max_wall_seconds=(
            config.review_wall_minutes * 60
            if config.review_wall_minutes is not None
            else claude_config_resolve.max_wall_seconds
        ),
        wrapup_message=(
            "You have used many review turns. Stop searching: apply only the "
            "corrections you have already justified, stage them, and finish."
        ),
    )
    try:
        asyncio.run(
            claude_run(
                review_config,
                [prompt.prompt()],
                tracker=tracker,
            )
        )
    except Exception:
        log.warning("Phase 3a.2 — blind review failed, continuing")
        if tracker is not None:
            tracker.record_gate("blind_review", "failed")
        return
    finally:
        _restore_protected_refs(config, state)
    dirty = bool(git_status_porcelain(repo))
    if dirty:
        subprocess.run(["git", "add", "-u"], cwd=repo, capture_output=True)
        git_commit(
            repo,
            "fixup: independent review corrections (Phase 3a.2)",
            trailers=_COAUTHOR_TRAILERS,
        )
    head_after = git_rev_parse(repo, "HEAD")
    corrected = (
        git_diff_name_only_range(repo, head_before, head_after)
        if head_after != head_before
        else []
    )
    if tracker is not None:
        tracker.record_gate("blind_review", "ran")
        tracker.record_gate(
            "blind_review_corrections",
            f"{len(corrected)} files" if corrected else "none",
        )
    if not dirty and not corrected:
        return
    log.info("Phase 3a.2 — blind review committed corrections")
    if state.dossier:
        state.dossier.add(
            "Independent review corrections",
            "Triage-blind reviewer found and fixed symbol "
            "adaptations that were incorrect.",
            "Phase 3a.2",
        )


def port_prerequisite_chain(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker,
) -> list[dict]:
    """Port prerequisite commits identified by Phase 0.5 before the main commit."""
    prerequisites = state.triage_assessment.get("prerequisites", [])
    portable = [
        p for p in prerequisites if p.get("portable", False) and p.get("introduced_by")
    ]

    if not portable:
        return []

    log.info(
        "Phase 0.5 identified %d portable prerequisites to port first", len(portable)
    )

    overflow = portable[MAX_PREREQUISITE_DEPTH:]
    if overflow:
        skipped = [p.get("symbol", "unknown") for p in overflow]
        state.skipped_prerequisites.extend(skipped)
        log.warning(
            "Phase 0.5: %d portable prerequisites exceed the depth cap (%d); "
            "skipping: %s",
            len(overflow),
            MAX_PREREQUISITE_DEPTH,
            ", ".join(skipped),
        )
        state.dossier.add(
            "Prerequisites skipped (depth cap)",
            "\n".join(
                f"{p.get('symbol', 'unknown')}: {p.get('introduced_by', '')}"
                for p in overflow
            ),
            f"Phase 0.5 prerequisite chain (cap {MAX_PREREQUISITE_DEPTH})",
        )

    ported = []

    for i, prereq in enumerate(portable[:MAX_PREREQUISITE_DEPTH]):
        sha = prereq["introduced_by"]
        symbol = prereq.get("symbol", "unknown")
        subject = prereq.get("subject", "")
        label = f"prerequisite {i+1}/{len(portable)}: {symbol} ({sha[:10]})"

        log.info("Porting %s — %s", label, subject)
        state.dossier.add(
            f"Prerequisite {i+1}: {symbol}",
            f"Commit: {sha}\nSubject: {subject}\nReason: {prereq.get('reason', '')}",
            "Phase 0.5 prerequisite chain",
        )

        old_commit = config.source_fix_commit
        old_fused = config.fused_resolution
        try:
            config.source_fix_commit = sha
            # The fused session is tailored to the main fix's triage and
            # regeneration commands; prerequisites must use the legacy path.
            config.fused_resolution = False
            result = cherry_pick_and_resolve(
                config,
                claude_config,
                state,
                tracker,
                commit=sha,
                label=label,
                files_to_skip=state.triage_assessment.get("files_to_skip", []),
            )
            ported.append({"sha": sha, "symbol": symbol, "result": result})
            log.info("Prerequisite %s ported: %s", symbol, result)
        except PipelineEscalation as e:
            log.warning("Prerequisite %s failed: %s — continuing without it", symbol, e)
            state.failed_prerequisites.append(symbol)
            state.dossier.add(
                f"Prerequisite failed: {symbol}",
                str(e),
                "Phase 0.5 prerequisite chain",
            )
        finally:
            config.source_fix_commit = old_commit
            config.fused_resolution = old_fused

    return ported


def _squashed_backport_range(config: BugFixConfig, state: PipelineState) -> str | None:
    """Synthetic single-commit range spanning the whole backport.

    Pipeline commits (test port, resolution, review fixups, 4a/4b recovery)
    make target..HEAD multi-commit, and range-diff pairs commits one-to-one,
    so every extra commit shows up as an unmatched row regardless of content.
    Squashing the backport into one synthetic commit (tree = HEAD's tree,
    parent = the target base) makes the comparison about content, not
    commit count.

    Cached on ``state``: commit objects embed the committer timestamp, so
    calling this twice yields two different SHAs (and two dangling objects)
    for the same tree. The verdict and the dossier's range-diff must quote
    the same object.
    """
    if state.squashed_backport_range:
        return state.squashed_backport_range
    repo = config.repo_path
    try:
        # Range from the frozen baseline, not the branch name — the agent
        # may have moved the branch (see run_pipeline); merge-base against
        # the moved tip can collapse to HEAD and return None here.
        target_base = git_merge_base(
            repo, config.frozen_target_sha or config.target_branch, "HEAD"
        )
        head = git_rev_parse(repo, "HEAD")
        if not target_base or not head or target_base == head:
            return None
        result = subprocess.run(
            [
                "git",
                "commit-tree",
                f"{head}^{{tree}}",
                "-p",
                target_base,
                "-m",
                f"squashed backport for {config.issue_id}",
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            return None
        squash = result.stdout.strip()
        if not squash:
            return None
        state.squashed_backport_range = f"{squash}^..{squash}"
        return state.squashed_backport_range
    except Exception:
        return None


def _backport_completeness(
    config: BugFixConfig, state: PipelineState
) -> tuple[str, str]:
    """Classify the finished backport as "success" or "partial_success".

    Fires ONLY for non-bugfix commits (feature/api-change ports). A bug fix
    that reached this point ported its whole file set by construction, while
    a feature port can "succeed" by dropping most of its files —
    files_to_skip reverts them to the target's version, so a passing build
    mostly proves the target still compiles. Returns (outcome, detail).
    """
    raw_type = state.triage_assessment.get("commit_type")
    commit_type = raw_type if isinstance(raw_type, str) else ""
    # Normalize LLM variants ("Bug Fix", " bug_fix ") before matching, so a
    # sloppily-labeled bug fix can never be downgraded.
    commit_type = commit_type.strip().lower().replace("_", "-").replace(" ", "-")
    if not commit_type or commit_type in _BUGFIX_TYPES:
        return "success", ""

    reasons = []
    try:
        if state.failed_prerequisites:
            reasons.append(
                "prerequisites failed to port: "
                + ", ".join(str(s) for s in state.failed_prerequisites)
            )

        if state.skipped_prerequisites:
            reasons.append(
                "prerequisites skipped by the depth cap: "
                + ", ".join(str(s) for s in state.skipped_prerequisites)
            )

        # state.seed is the fix's file set with merge-commit (-m1) handling;
        # git show --name-only is the fallback and is empty for merges.
        fix_files = set(state.seed) or set(
            git_show_files(config.repo_path, config.source_fix_commit)
        )
        skipped = set(state.triage_assessment.get("files_to_skip", [])) & fix_files
        if fix_files and skipped:
            target_base = git_merge_base(
                config.repo_path,
                config.frozen_target_sha or config.target_branch,
                "HEAD",
            )
            result = subprocess.run(
                ["git", "diff", "--name-only", f"{target_base}..HEAD"],
                cwd=config.repo_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            backported = (
                set(result.stdout.splitlines()) if result.returncode == 0 else set()
            )
            # A skipped file that reappears in the final diff was regenerated
            # (Phase 3b) or otherwise recovered — only count real drops.
            dropped = sorted(skipped - backported)
            ratio = len(dropped) / len(fix_files)
            if dropped and ratio >= config.partial_success_skip_ratio:
                reasons.append(
                    f"{len(dropped)}/{len(fix_files)} of the fix's files were "
                    f"dropped (reverted to target, never regenerated): "
                    + ", ".join(dropped[:10])
                    + (" …" if len(dropped) > 10 else "")
                )
    except Exception as e:
        log.warning("Completeness check failed: %s", e)

    if reasons:
        return "partial_success", "; ".join(reasons)
    return "success", ""


def _has_build_or_test_commands(config: BugFixConfig) -> bool:
    """True when build/test can independently verify a resolved tree."""
    return bool(
        (config.build_command or "").strip() or (config.test_command or "").strip()
    )


def _phase_4_can_reuse(config: BugFixConfig, state: PipelineState) -> bool:
    """True when Phase 4a verified this exact tree and no lint remains.

    The turbo path's Phase 4a runs build and tests; reusing that result avoids
    paying for the same commands twice.  Lint is not part of Phase 4a, so a
    configured lint command forces a fresh Phase 4.
    """

    return bool(
        state.turbo_phase4_reuse
        and not config.lint_command
        and not state.triage_assessment.get("lint_commands")
    )


def _record_verify_gate(config: BugFixConfig, state: PipelineState, tracker) -> None:
    """Record Phase 4 evidence without claiming a vacuous pass.

    A force-resolved tree with no build/test commands has nothing to verify;
    the same rule applies to the post-recovery sweep, so both call sites use
    this helper instead of hard-coding ``passed``.
    """
    if state.force_resolved and not _has_build_or_test_commands(config):
        tracker.record_gate("verify", "unverified")
        state.dossier.add(
            "Verification unavailable",
            "Build and test commands are both empty; the "
            "force-resolved tree cannot be verified automatically",
            "Phase 4",
        )
    else:
        tracker.record_gate("verify", "passed")


def _force_resolve_outcome(
    config: BugFixConfig,
    state: PipelineState,
    outcome: str,
    detail: str,
) -> tuple[str, str]:
    """Downgrade a force-resolved port that was never independently verified.

    A failed resolution that is papered over with ``git checkout --theirs``
    (or a clean re-apply) may only be reported as success when build/test
    commands ran and passed. With both commands empty, Phase 4's
    "verification" is vacuous: the conflicts were discarded, not resolved.
    Keep the explicit ``unverified`` outcome instead of promoting it to
    success, and preserve any completeness evidence that came before it.
    """
    if state.force_resolved and not _has_build_or_test_commands(config):
        reason = state.force_resolved_reason or "resolution failed"
        how = (
            "conflicts were force-resolved with --theirs"
            if state.force_resolved_with_theirs
            else "the cherry-pick was re-applied after resolution failed"
        )
        parts = [
            reason,
            f"{how}; no build/test commands were available to verify the result",
        ]
        if detail:
            parts.append(detail)
        return "unverified", "; ".join(parts)
    return outcome, detail


# Relatedness thresholds for the Phase 4.5 fallback (see
# _shares_content_with_fix). Derived by measurement, not taste — re-derive them
# before changing: compare commits with disjoint file sets and check that the
# resulting overlap ratios stay well under the threshold.
_RELATEDNESS_MIN_LINE_LEN = 6
_RELATEDNESS_MIN_OVERLAP = 0.30


def _changed_payload_lines(repo: str, diff_args: list[str]) -> set[tuple[str, str]]:
    """The +/- lines of a diff, as (polarity, normalized content) pairs.

    Polarity is kept: a line the fix *adds* matching a line the backport
    *removes* is not evidence that the two are the same work.

    Structural noise is dropped — hunk headers, file headers, and payloads too
    short to carry meaning (``}``, ``else:``, blanks), which match between any
    two diffs of the same language.
    """
    result = subprocess.run(
        ["git", "diff", "--unified=0", *diff_args],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        return set()
    lines = set()
    for raw in result.stdout.splitlines():
        if raw[:3] in ("+++", "---") or not raw or raw[0] not in "+-":
            continue
        payload = " ".join(raw[1:].split())  # collapse whitespace
        if len(payload) >= _RELATEDNESS_MIN_LINE_LEN:
            lines.add((raw[0], payload))
    return lines


def _expanded_payload_lines(repo: str, diff_args: list[str]) -> set[tuple[str, str]]:
    """Payload lines of a diff plus the payloads of changed patch carriers.

    The post-image is read from ``HEAD``; callers compare ranges ending there.
    A carrier that cannot be parsed contributes nothing here — the fused path
    keeps the work and reports the uncertainty instead of falling back.
    """
    lines = _changed_payload_lines(repo, diff_args)
    changed = _run_git(repo, ["diff", "--name-only", *diff_args]).stdout.splitlines()
    for path in changed:
        if not is_patch_carrier(path):
            continue
        content = _git_blob(repo, "HEAD", path)
        if content:
            lines |= carrier_payload(content, _RELATEDNESS_MIN_LINE_LEN)
    return lines


def _shares_content_with_fix(config: BugFixConfig) -> bool:
    """Does the backport change any of the same lines the upstream fix changed?

    It is the relatedness signal for the fused result — a multi-commit merge
    fix defeats range-diff pairing — and recovers the "unmatched" verdict that
    forced pairing destroys in Phase 4.5. File-set overlap is not enough: a backport that touches
    the right file but changes something else entirely in it — a reworded
    comment beside the untouched bug — shares a filename while sharing no
    content, and would pass a filename test.

    Comparison is at line level, and requires a *proportion* of the fix's
    changed lines to reappear — not merely one. Any two diffs in the same
    language share boilerplate: measured over 918 pairs of commits in this
    repository with disjoint file sets, requiring a single shared line called
    204 of them related, on lines like ``return []`` and ``try:``. Their
    overlap ratio peaked at 0.23 with a 99th percentile of 0.03, so the
    threshold sits an order of magnitude above the noise floor and far below
    what a faithful port yields — this pipeline's discipline is that lines the
    fix changes carry the fix's exact bytes, so a real port overlaps heavily.

    Errs towards True: when either side cannot be determined it declines to
    override, so it can only ever add an unmatched verdict on strong evidence
    (nothing in common at all), never remove one. A port landing entirely in
    renamed files or rewritten line-by-line reads as unrelated here — the safe
    direction, since it asks a human to look.
    """
    try:
        fix_commit = config.source_fix_commit
        if is_merge_commit(config.repo_path, fix_commit):
            fix_args = [f"{fix_commit}^1..{fix_commit}"]
        else:
            fix_args = [f"{fix_commit}^..{fix_commit}"]
        fix_lines = _changed_payload_lines(config.repo_path, fix_args)
        if not fix_lines:
            return True

        target_base = git_merge_base(
            config.repo_path, config.frozen_target_sha or config.target_branch, "HEAD"
        )
        if not target_base:
            return True
        backport_lines = _expanded_payload_lines(
            config.repo_path, [f"{target_base}..HEAD"]
        )
        if not backport_lines:
            return False

        shared = fix_lines & backport_lines
        overlap = len(shared) / len(fix_lines)
        if overlap < _RELATEDNESS_MIN_OVERLAP:
            log.info(
                "Relatedness: only %d/%d of the fix's changed lines appear "
                "in the backport (%.0f%%, below %.0f%%)",
                len(shared),
                len(fix_lines),
                overlap * 100,
                _RELATEDNESS_MIN_OVERLAP * 100,
            )
            return False
        return True
    except Exception as e:
        log.warning("Relatedness check failed: %s", e)
        return True


def phase_4_5_semantic_equivalence(
    config: BugFixConfig,
    state: PipelineState,
) -> str:
    """Run range-diff to classify the port as identical, modified, or unmatched.

    Two things have to be true at once, and range-diff's pairing threshold
    cannot deliver both on its own:

    - A legitimate backport carrying pipeline commits (test port, resolution,
      4a/4b recovery) must not be called "unmatched" just for containing more
      than the fix did. The squash handles the commit count; the threshold
      still rejects the pairing once the extra content is large enough.
    - A backport with nothing to do with the fix must not be called "modified".

    Measured on both cases, every creation-factor flips them together — there
    is no value that separates them. So the pairing is forced, which settles
    the first, and the "unmatched" signal is recovered independently from
    whether the backport touches any of the files the fix touched.
    """
    repo = config.repo_path
    try:
        backport_range = _squashed_backport_range(config, state)
        # See above: forcing is only sound because _shares_content_with_fix
        # supplies the unmatched signal that forcing destroys.
        creation_factor = 999 if backport_range else None
        if backport_range is None:
            # Range from the frozen baseline, not the branch name — the
            # agent may have moved the branch (see run_pipeline).
            target_base = git_merge_base(
                repo, config.frozen_target_sha or config.target_branch, "HEAD"
            )
            backport_range = f"{target_base}..HEAD"
        rd_output = run_range_diff(
            repo,
            f"{config.source_fix_commit}^..{config.source_fix_commit}",
            backport_range,
            creation_factor=creation_factor,
        )
    except Exception:
        return "unmatched"

    equivalence = parse_equivalence(rd_output)
    if (
        equivalence != "unmatched"
        and creation_factor is not None
        and not _shares_content_with_fix(config)
    ):
        log.warning(
            "Phase 4.5: range-diff paired the commits, but the backport "
            "changes none of the lines the fix changed — reporting unmatched"
        )
        return "unmatched"
    return equivalence


def _tracker_gates(tracker) -> dict[str, str]:
    """All deterministic gate decisions recorded by the tracker."""
    gates: dict[str, str] = {}
    if tracker is None:
        return gates
    for phase in getattr(tracker, "phases", []):
        gates.update(getattr(phase, "gate_decisions", {}) or {})
    return gates


def _pipeline_outcome(exc: BaseException) -> str:
    """Snake-case outcome for a pipeline exception.

    The tracker persists this value, and the human view renders it verbatim;
    ``type(exc).__name__.lower()`` produced ``pipelinestop`` instead of the
    ``pipeline_stop`` spelling the summary and docs use.
    """
    return re.sub(r"(?<!^)(?=[A-Z])", "_", type(exc).__name__).lower()


def _write_dossier_on_failure(state: PipelineState, tracker: Tracker) -> None:
    """Persist dossier.md and dossier_human.md even when the pipeline aborts.

    ``run_targets`` drops the dossier object on PipelineStop/Escalation and
    unexpected errors; without this write those runs leave no dossier.md
    even though Phases 0-4 recorded rich evidence. Best-effort: never
    raises.
    """
    try:
        if state.dossier is None:
            return
        os.makedirs(tracker.output_dir, exist_ok=True)
        path = os.path.join(tracker.output_dir, DOSSIER_FILE)
        with open(path, "w", encoding="utf-8") as f:
            f.write(format_dossier(state.dossier))
        human = os.path.join(tracker.output_dir, DOSSIER_HUMAN_FILE)
        # A PipelineStop can suppress the patch export; never link a file
        # that was not written. The caller exports first, then writes here.
        candidate_patch = (
            PATCH_FILE
            if os.path.exists(os.path.join(tracker.output_dir, PATCH_FILE))
            else ""
        )
        with open(human, "w", encoding="utf-8") as f:
            f.write(
                format_dossier_human(
                    state.dossier,
                    outcome=getattr(tracker, "outcome", ""),
                    gates=_tracker_gates(tracker),
                    dossier_name=DOSSIER_FILE,
                    candidate_patch=candidate_patch,
                )
            )
        log.info("Failure path: dossier written to %s", path)
        log.info("Failure path: human dossier written to %s", human)
    except Exception as e:
        log.warning("Failure-path dossier write failed: %s", e)


def _export_candidate_patch_bytes(config: BugFixConfig) -> bytes:
    """format-patch bytes for the Phase 5 deliverable; escalates if empty.

    Success paths must never ship a 0-byte patch: an empty range means no
    deliverable exists (observed 2026-10-15: agent moved the target branch,
    "target..HEAD" collapsed, a perfect backport exported as nothing). The
    net-diff check catches the degenerate sibling: commits exist in the
    range but change no file (message-only fixups), which format-patch
    renders as headers without a diff — still an empty deliverable.
    """
    patch_base = config.frozen_target_sha or config.target_branch
    patch_bytes = git_format_patch_bytes(config.repo_path, base_ref=patch_base)
    changed = _changed_files_since(config.repo_path, patch_base)
    if changed is None:
        raise PipelineEscalation(
            "Phase 5: could not determine which files changed between the "
            f"frozen baseline ({patch_base}) and HEAD (git diff failed) — "
            "refusing to report success without a verified deliverable"
        )
    if not patch_bytes.strip() or not changed:
        raise PipelineEscalation(
            "Phase 5: candidate patch is empty — no commits between the "
            f"frozen baseline ({patch_base}) and HEAD; refusing to report "
            "success without a deliverable"
        )
    return patch_bytes


def _looks_like_test_path(path: str) -> bool:
    """Conservative heuristic: does a changed file look like a test file?

    Used only on the failure path to keep a ``PipelineStop`` (e.g. "fix
    already present", RED-triage "not vulnerable") from shipping a patch
    whose only content is the test files Phase 0.5c ported before the stop.
    Errs towards "not a test": a mixed patch always gets emitted.

    Path-segment matches (src/test/, spec/, __tests__/, testdata/) cover the
    Maven/Gradle/JVM layout where a *directory* marks the tests; basename
    patterns cover Python, Go, C, and JavaScript conventions (test_*.py,
    *_test.go, *_test.c, *.test.js). The JVM class convention is matched
    case-sensitively, at the CamelCase boundary (``[a-z0-9]Tests?\\.java``): a
    lowercased endswith would misclassify ordinary sources like Contest.java or Latest.java.
    """
    lowered = path.lower()
    parts = lowered.split("/")
    if any(
        seg in ("test", "tests", "spec", "__tests__", "testdata") for seg in parts[:-1]
    ):
        return True
    base = parts[-1]
    return (
        base.startswith("test_")
        or base.startswith("test.")
        or ".test." in base
        or ".spec." in base
        or base.endswith("_test.py")
        or base.endswith("_test.go")
        or base.endswith("_test.c")
        or re.search(r"[a-z0-9]Tests?\.java$", path) is not None
    )


def _changed_files_since(repo_path: str, base_ref: str) -> list[str] | None:
    """Files changed between base_ref and HEAD, or None when git fails.

    Paths are C-unquoted: ``git diff --name-only`` quotes non-ASCII paths
    the same way porcelain does, and callers (e.g. the test-only patch
    suppression) match on path segments.

    ``None`` (rather than ``[]``) on failure is deliberate: an unreadable
    diff is not an empty one. Phase 5 escalates on it with the real cause
    instead of claiming the patch range is empty, and the failure-path
    suppression stays silent rather than pretending the patch is test-only.
    """
    result = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}..HEAD"],
        cwd=repo_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        log.warning(
            "git diff --name-only %s..HEAD failed (exit %d): %s",
            base_ref,
            result.returncode,
            result.stderr.strip(),
        )
        return None
    return [
        decoded
        for decoded in (
            _porcelain_path(line.strip()) for line in result.stdout.splitlines()
        )
        if decoded
    ]


def _commit_worktree_edits(
    config: BugFixConfig, phase_label: str, state: PipelineState | None = None
) -> bool:
    """Best-effort commit of uncommitted agent work on an *aborting* path.

    Non-raising sibling of ``_commit_recovery_edits``: when the pipeline is
    already failing (agent-reported failure, missing result marker) it is
    still better to commit the session's work than to let it vanish from
    candidate.patch. On paths that can still succeed, the strict
    ``_commit_recovery_edits`` is used instead, so a failed commit is
    never silently ignored. Returns True if a commit was created; a
    failure is logged, never raised.

    Staging goes through ``_stage_agent_work``: a build directory git knows
    nothing about is fenced, and paths the orchestrator's own verifications
    were seen to create are left unstaged. Orchestrator-run verification
    itself is covered by ``_discard_verification_dirt`` (run in a
    ``finally`` around every verification), so it can never contaminate this
    boundary. Known limitation: this cannot separate agent-run modification
    of a *tracked* file (e.g. a build command that re-patches a spec in
    place) from an edit — dropping it would risk dropping the fix, so it is
    committed; only an isolated build tree could separate the two.
    """
    for marker in (RUN_AND_FIX_FAILURE_FILE, RUN_AND_FIX_SUCCESS_FILE):
        path = os.path.join(config.repo_path, marker)
        if os.path.exists(path):
            os.remove(path)
    try:
        status = git_status_porcelain_all(config.repo_path)
        if not status.success:
            # Never read an unreadable status as "nothing to commit" on the
            # one path whose purpose is to rescue work: try the commit anyway
            # and let the staging/commit steps report their own errors.
            log.warning(
                "Best-effort work commit (%s): git status failed (exit %d): "
                "%s — attempting the commit without the emptiness check",
                phase_label,
                status.exit_code,
                status.stderr.strip(),
            )
        elif not status.stdout.strip():
            return False
        head_before = git_rev_parse(config.repo_path, "HEAD")
        staged = _stage_agent_work(config, state)
        git_commit(
            config.repo_path,
            f"fixup: uncommitted work for {config.issue_id} ({phase_label})",
            trailers=_COAUTHOR_TRAILERS,
        )
        committed = git_rev_parse(config.repo_path, "HEAD") != head_before
        if committed and not staged.ok:
            # Rescue path: keeping the work beats a clean stage, so the commit
            # stands. But an incomplete stage (typically the same unreadable
            # status) means learned build output was never unstaged, so name
            # the risk — this commit feeds candidate.patch.
            log.warning(
                "Best-effort work commit (%s) landed with an incomplete "
                "stage — build output may be included in the commit",
                phase_label,
            )
        if not committed:
            left = _non_artifact_dirt(config, staged)
            if left is None:
                log.warning(
                    "Best-effort work commit (%s): could not read the "
                    "worktree afterwards — some work may be uncommitted",
                    phase_label,
                )
            elif left:
                log.warning(
                    "Best-effort work commit (%s) left work uncommitted:\n%s",
                    phase_label,
                    "\n".join(left),
                )
        return committed
    except Exception as e:
        log.warning("Best-effort work commit (%s) failed: %s", phase_label, e)
        return False


def _porcelain_path(field: str) -> str:
    """Decode a porcelain status path field.

    git quotes paths with non-ASCII or special bytes as C strings with octal
    escapes (``"\\303\\251data.c"``). Passing that literal to checkout/clean
    targets a nonexistent path, so the escapes must be decoded first.
    """
    if field.startswith('"') and field.endswith('"'):
        try:
            return (
                field[1:-1]
                .encode("ascii")
                .decode("unicode_escape")
                .encode("latin-1")
                .decode("utf-8", "surrogateescape")
            )
        except (UnicodeDecodeError, UnicodeEncodeError):
            # Undecodable quoted path (invalid UTF-8 filename bytes): pass it
            # through undecoded, loudly — git will not find the path and the
            # dirt on it survives the discard, which must not be silent.
            log.warning(
                "Could not decode git-quoted path %r — dirt on it may "
                "survive the verification discard",
                field,
            )
            return field[1:-1]
    return field


def _split_rename_field(field: str) -> tuple[str, str] | None:
    """Split a porcelain ``old -> new`` field, quoting included.

    git C-quotes a path that contains whitespace, so either side of the
    separator may be quoted. A quoted path is quoted *as a whole*, which
    means it can contain the literal `` -> `` text that would otherwise be
    taken for the separator (``"a -> b.c" -> c.c``). Starting the split at
    the first occurrence would cut inside the quotes and name a path that
    does not exist; when the field opens with a quote, walk past its closing
    quote first. Unquoted paths cannot contain whitespace, so the first
    separator is the real one there.

    Returns None for a field not shaped like a rename/copy record.
    """
    if field.startswith('"'):
        i = 1
        while i < len(field):
            if field[i] == "\\":
                i += 2
                continue
            if field[i] == '"':
                break
            i += 1
        else:
            return None
        rest = field[i + 1 :]
        if not rest.startswith(" -> "):
            return None
        return field[: i + 1], rest[len(" -> ") :]
    old, sep, new = field.partition(" -> ")
    if not sep:
        return None
    return old, new


def _porcelain_line_paths(line: str) -> tuple[str, str | None]:
    """(on-disk path, rename source or None) from one porcelain line.

    Rename lines (``R  old -> new``) carry two paths and both matter. ``new``
    is what the worktree holds now; ``old`` no longer exists on disk but is
    still in HEAD. A caller that only knows ``new`` cannot restore ``old``,
    and the half-reverted rename survives as a staged deletion — the source
    is then committed away by the next commit boundary.
    """
    field = line[3:].strip() if len(line) > 3 else line.strip()
    rename_source: str | None = None
    codes = line[:2]
    if " -> " in field and ("R" in codes or "C" in codes):
        # Both renames and copies print ``src -> dst``. Only a rename takes
        # the source off the worktree, so only a rename reports it. The
        # status codes gate the split: an untracked file may legally be
        # *named* ``a -> b``, and splitting that line would name the wrong
        # path.
        split = _split_rename_field(field)
        if split is not None:
            old_field, field = split
            if "R" in codes:
                rename_source = _porcelain_path(old_field)
    return _porcelain_path(field), rename_source


def _porcelain_line_path(line: str) -> str:
    """Extract the on-disk path from one ``git status --porcelain`` line.

    Shared by every porcelain consumer so they cannot disagree about
    renames (``old -> new``) or C-quoted paths.
    """
    return _porcelain_line_paths(line)[0]


class WorktreeSnapshot(NamedTuple):
    """Worktree state a verification started from.

    ``empty_dirs`` are directories that exist on disk but are invisible to
    git (empty and untracked): without recording them, the discard's
    empty-directory prune could not tell a verification-created directory
    from scaffolding that predates the verification, and would rmdir the
    latter. ``None`` when the directory walk failed — the prune is then
    disabled, but the file-level discard still runs.

    ``dirty_ref`` is a commit capturing the *content* of the files that
    were already modified when the snapshot was taken (``git stash
    create`` — objects only, the worktree is untouched), or ``None`` when
    there were none or it could not be created. Without it, a file that
    was already dirty at the baseline is indistinguishable from one a
    verification dirtied further, and the safe direction is to leave it
    alone — with it, the baseline content is restored exactly.

    ``modified`` holds both sides of a rename: the destination (on disk)
    and the source (still in HEAD, gone from the worktree). Restoring only
    the destination would leave the source's staged deletion in the index.
    """

    modified: set[str]
    untracked: set[str]
    empty_dirs: set[str] | None
    dirty_ref: str | None = None


def _capture_dirty_ref(config: BugFixConfig, modified: set[str]) -> str | None:
    """Commit the current dirty tracked state, returning its SHA.

    ``git stash create`` writes objects only — no ref, no worktree or index
    change — so the snapshot can restore exact baseline content later.
    Returns None when there is nothing to capture or git refuses (e.g. in
    the middle of a merge); the discard then reports itself incomplete when
    such a path was modified during the verification, rather than pretending
    the baseline content was restored.
    """
    if not modified:
        return None
    result = _run_git(config.repo_path, ["stash", "create"])
    sha = result.stdout.strip()
    if not result.success or not sha:
        log.warning(
            "Could not capture baseline content of %d modified path(s) "
            "(git stash create exit %d): %s — a discard that finds them "
            "modified again will report itself incomplete",
            len(modified),
            result.exit_code,
            result.stderr.strip(),
        )
        return None
    return sha


def _worktree_snapshot(
    config: BugFixConfig,
    *,
    capture_content: bool = True,
    track_empty_dirs: bool = True,
) -> WorktreeSnapshot | None:
    """Worktree state right now, for before/after comparison.

    The discard logic compares two of these snapshots — one taken when a
    verification starts, one when it ends — so only state that appeared
    *during* the verification is reverted. Everything that predates it
    (task files, Phase 0/0.5 evidence like semantic_triage.json, anything
    the caller left behind) is preserved untouched.

    Untracked directories are expanded file-by-file (``-uall``): plain
    ``git status`` collapses an untracked directory to a single ``?? dir/``
    entry, so a new file inside a pre-existing untracked directory would be
    invisible to the set difference and never discarded.

    ``capture_content`` records the baseline content of already-dirty files
    (``dirty_ref``) so the *starting* snapshot can restore them exactly.
    Pass False for the comparison snapshot: its content is never restored
    from, and capturing it would copy every modified blob a second time —
    an unreachable commit per discard on trees the size of the kernel.

    ``track_empty_dirs`` records the directories that are empty at this
    instant, which is what protects pre-existing scaffolding from the
    discard's prune. Only the *starting* snapshot needs it: the discard
    derives its prune candidates from the paths it actually removed, so the
    end-of-verification snapshot does no directory walk. A verification's
    full tree traversals drop from three (baseline, comparison, prune) to
    one — the baseline's — and the prune's cost is bounded by the paths that
    were removed rather than by the size of the checkout.

    Fails closed: when ``git status`` itself fails, returns ``None`` rather
    than an empty snapshot — an empty-looking baseline would make the discard
    treat every pre-existing modification as new and destroy it.
    """
    dirty = _dirty_paths(config)
    if dirty is None:
        log.warning(
            "Worktree snapshot failed (git status error) — treating as no "
            "baseline rather than an empty tree"
        )
        return None
    modified, untracked = dirty
    return WorktreeSnapshot(
        modified,
        untracked,
        _empty_dirs(config) if track_empty_dirs else None,
        _capture_dirty_ref(config, modified) if capture_content else None,
    )


def _empty_dirs(config: BugFixConfig) -> set[str] | None:
    """Repo-relative paths of directories with no files anywhere beneath them.

    "Empty" is about the whole subtree, not the immediate listing: after a
    verification's output is cleaned up, ``build/x/y`` is empty and its
    parent ``build`` holds nothing but that empty child. Only the leaves
    would be removable if the judgment stopped at the immediate listing, so
    every ancestor of a file-free subtree has to be reported too (the prune
    then goes deepest-first and removes the chain).

    A directory whose only child is the pruned build tree still counts as
    empty here — ``os.rmdir`` refuses it on disk, and the baseline set
    protects anything that was already empty before the verification.

    git cannot see any of this, so only a recorded set can protect these
    directories from the discard's prune. Returns None when the walk fails
    (the prune is then disabled rather than allowed to guess) — including a
    permission error partway through, which must not look like "this
    directory is empty".
    """

    def _raise(error: OSError) -> None:
        raise error

    seen: set[str] = set()
    with_files: set[str] = set()
    try:
        repo = os.path.abspath(config.repo_path)
        build_rel = _build_dir_relpath(config)
        for root, dirs, files in os.walk(repo, onerror=_raise):
            if root == repo:
                rel = ""
            else:
                rel = os.path.relpath(root, repo).replace(os.sep, "/")
            seen.add(rel)
            if files:
                # Any file makes this directory and all its ancestors
                # non-empty; the ancestors are folded in below.
                with_files.add(rel)
            # Prune .git and the build tree from the descent: neither can
            # ever be pruned by the discard (build-dir paths are excluded
            # from removal), and the build tree is where the multi-GB
            # directory counts live on kernel-scale checkouts.
            prefix = rel + "/" if rel else ""
            dirs[:] = [d for d in dirs if d != ".git" and prefix + d != build_rel]
    except OSError as e:
        log.warning("Empty-directory walk failed (%s) — prune disabled", e)
        return None
    nonempty = set(with_files)
    # The repo root always holds .git and everything else; it is never a
    # prune candidate, so it must never be reported as empty.
    nonempty.add("")
    for path in with_files:
        parent = path
        while parent:
            parent = parent.rsplit("/", 1)[0] if "/" in parent else ""
            if parent in nonempty:
                break
            nonempty.add(parent)
    return seen - nonempty


def _build_dir_relpath(config: BugFixConfig) -> str | None:
    """config.build_dir as a repo-relative POSIX path, or None when it is
    the repo root itself or lives outside the repository (nothing to exclude)."""
    try:
        rel = os.path.relpath(
            os.path.abspath(config.build_dir), os.path.abspath(config.repo_path)
        )
    except ValueError:  # different drives (Windows) — outside the repo
        return None
    if rel == "." or rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return None
    return rel.replace(os.sep, "/")


def _discard_verification_dirt(
    config: BugFixConfig,
    baseline: WorktreeSnapshot | None,
    state: PipelineState | None = None,
) -> bool:
    """Undo the worktree changes a verification command made.

    Verification commands modify the working tree (centpkg prep re-unpacks
    and re-patches; compilers and test runners write output). ``baseline``
    is the ``_worktree_snapshot`` taken when the verification started: only
    tracked files *newly* modified and untracked paths *newly* appeared are
    reverted/removed, so pre-existing state is never touched — the safe
    direction is to leave dirt behind, never to destroy work. Targeted
    files that were *already* dirty at the baseline are restored to their
    recorded baseline content (``WorktreeSnapshot.dirty_ref``): content is
    preserved exactly, and a verification cannot smuggle its change into a
    later commit merely because the path was dirty when it started. When the
    baseline content could not be captured, such a path makes the discard
    report itself incomplete instead of passing silently. Untracked files
    that predate the verification are never deleted: one the verification
    merely staged is unstaged back to its baseline state. A verification's
    rename of a tracked file is undone on both sides — the source restored
    from HEAD, the destination removed.

    Known limitation: the *content* of a pre-existing untracked file is not
    captured (it was never in git), so a verification that both edits and
    stages one leaves the edit in place. Deleting it instead would destroy
    work the run does not own, so it is kept and named in the log; the next
    commit boundary's ``git add -A`` may then include that edit.

    The newly-appeared untracked paths are also recorded in
    ``state.generated_output``, with the content hash of each in
    ``state.generated_digests``: they are build output by construction, so a
    later commit boundary can leave them unstaged when the agent's own run
    of the same command recreates them (``_stage_agent_work``) — but only
    while the content there is still something a build wrote.

    A ``None`` baseline (snapshot failure) disables the discard entirely:
    reverting without a trusted baseline could delete pre-existing work.
    The configured build directory is never removed, even when a
    verification command created it: later commands (and the agent) run
    with ``cwd=config.build_dir`` and would fail on a missing directory.
    Known limitation: when build_dir IS the repo root (in-tree builds) it
    cannot be excluded from git; gitignored artifacts survive (clean runs
    without -x), but non-ignored in-tree build output is discarded after
    every check and rebuilt by the next one.

    Returns False when the discard could not be completed — no trusted
    baseline, a failed snapshot, or a git command that failed — so callers
    can escalate instead of letting the dirt reach a later commit boundary.
    Never raises.
    """
    if baseline is None:
        log.warning(
            "No trusted baseline snapshot — skipping verification-dirt "
            "discard (fail closed; dirt is left in place)"
        )
        return False
    try:
        # Comparison snapshot only: its content is never restored from, so
        # do not pay for a second stash commit here — and no directory walk
        # either, since the prune below derives its candidates from the paths
        # this discard actually removes.
        current = _worktree_snapshot(
            config, capture_content=False, track_empty_dirs=False
        )
        if current is None:
            log.warning(
                "Post-verification snapshot failed — leaving the tree "
                "untouched rather than risking pre-existing work"
            )
            return False
        clean = True
        new_untracked = current.untracked - baseline.untracked
        if state is not None and new_untracked:
            state.generated_output |= new_untracked
            # Hash now, while the files are still on disk — the clean below
            # may remove them. Paths inside a fenced build directory are
            # hashed too: the fence spares the pipeline from deciding about
            # the whole subtree, but a *learned* path inside it is decided
            # per path at a commit boundary, where a name is not an identity
            # (``_recognized_build_output``). This is bounded by what one
            # verification created, not by the size of a pre-existing tree,
            # since later verifications see those files in their baseline.
            _record_generated_digests(config, state, new_untracked)
        # The comparison only ever subtracts forward, so a file that was
        # untracked before the verification and is gone after it was removed
        # by the verification command itself (``make clean`` is the common
        # case) and would otherwise vanish without a trace. Its content was
        # never in git, so nothing can restore it, and failing the discard
        # cannot bring it back — the run would abort for nothing. Report it
        # loudly instead of passing as a clean discard. ``lexists`` rather
        # than the set difference alone: a verification that merely staged
        # such a file moves it from ``untracked`` to ``modified`` while it is
        # still on disk, and that file is not lost.
        #
        # A *non-root* build directory is excluded: everything under it is
        # pipeline-disposable by policy (``to_remove`` below never cleans
        # there either), so a clean-before-build verification removing its
        # artifacts is expected, not lost work. With a repo-root build dir
        # there is no such subtree and every vanished path is reported — the
        # orchestrator cannot tell an untracked object file from an
        # untracked source file, so it warns rather than guess.
        build_dir_rel = _build_dir_relpath(config)
        vanished = sorted(
            path
            for path in baseline.untracked - current.untracked
            if not (build_dir_rel is not None and _is_under(path, build_dir_rel))
            and not os.path.lexists(os.path.join(config.repo_path, path))
        )
        if vanished:
            shown = vanished[:5]
            log.warning(
                "Verification deleted %d pre-existing untracked file(s); "
                "their content was never in git and cannot be restored: %s%s",
                len(vanished),
                ", ".join(shown),
                f" (+{len(vanished) - len(shown)} more)" if len(vanished) > 5 else "",
            )
        to_restore = sorted(current.modified - baseline.modified)
        # A verification that only *staged* a pre-existing untracked file
        # (``git add``, ``git add -A``) moves it into ``modified`` without
        # writing it. Its content predates the verification, so it is not
        # build output — learning it here would make ``_stage_agent_work``
        # drop that file from every later commit, which is the agent's source
        # if the session authored it. It still goes through
        # ``_restore_tracked_files``, which unstages it and leaves it in
        # place.
        rewritten = [p for p in to_restore if p not in baseline.untracked]
        if state is not None and rewritten:
            # A build that rewrites a *tracked* file leaves a modification,
            # not a new path. Record what it wrote while the content is still
            # on disk, so a later commit carrying the build's version can be
            # told apart from the agent's own edit (which will not match).
            state.generated_output |= set(rewritten)
            _record_generated_digests(config, state, set(rewritten))
        if to_restore and not _restore_tracked_files(
            config, to_restore, baseline.untracked
        ):
            clean = False
        # Files already dirty at the baseline are restored to their baseline
        # *content*, not skipped: a verification that touches one of them
        # must not be able to smuggle its change into a later commit just
        # because the path was dirty before it started.
        #
        # Every baseline-dirty path, not just the ones still modified: a
        # verification that resets one to HEAD content leaves it unmodified,
        # so intersecting with ``current.modified`` would miss it entirely —
        # it is in neither ``to_restore`` (current - baseline) nor that
        # intersection — and the baseline content would be lost.
        protected = sorted(baseline.modified)
        if protected:
            if baseline.dirty_ref is None:
                log.warning(
                    "%d path(s) were already dirty at the baseline and its "
                    "content was not captured — a verification's further edit "
                    "to them cannot be reverted: %s",
                    len(protected),
                    ", ".join(protected[:5]),
                )
                clean = False
            elif not _restore_from_ref(config, baseline.dirty_ref, protected):
                clean = False
        to_remove = sorted(
            path
            for path in new_untracked
            if not (build_dir_rel is not None and _is_under(path, build_dir_rel))
        )
        # -ff: `git clean -fd` exits 0 on a nested repository without
        # removing it, so the discard would report a clean tree while the
        # verification's content survives — and a later `git add -A` would
        # sweep it into the deliverable. The survivor check below is what
        # makes the exit code trustworthy in the first place.
        if to_remove and not _run_git_pathspec_batches(
            config, ["clean", "-ffd", "--"], to_remove
        ):
            clean = False
        survivors = sorted(
            path
            for path in to_remove
            if os.path.lexists(os.path.join(config.repo_path, path))
        )
        if survivors:
            log.warning(
                "Verification dirt could not be removed: %d path(s) survived "
                "git clean (e.g. %s) — they could reach a later commit boundary",
                len(survivors),
                ", ".join(survivors[:5]),
            )
            clean = False
        # git clean removes files, not the directories left empty behind
        # them. The removed paths name exactly which directories can have
        # become empty, so the prune needs no further walk of the tree.
        _prune_emptied_dirs(config, baseline.empty_dirs, to_remove)
        return clean
    except Exception as e:
        log.warning("Verification-dirt discard failed: %s", e)
        return False


def _discard_or_escalate(
    config: BugFixConfig,
    baseline: WorktreeSnapshot | None,
    state: PipelineState | None,
    phase_label: str,
) -> None:
    """Discard verification dirt, escalating when the discard itself failed.

    For call sites outside a ``finally`` block. Inside one, use
    ``_finish_verification``: raising there would replace an exception that
    is already propagating.
    """
    if _discard_verification_dirt(config, baseline, state):
        return
    raise PipelineEscalation(
        f"{phase_label}: verification dirt could not be discarded — "
        "uncommitted side effects could reach a later commit boundary"
    )


def _finish_verification(
    config: BugFixConfig,
    baseline: WorktreeSnapshot | None,
    state: PipelineState | None,
    phase_label: str,
    *,
    in_flight: bool,
) -> None:
    """Discard verification dirt from a ``finally`` block.

    ``in_flight`` reports whether an exception is leaving the verification
    block this call closes. Raising here would replace that exception and
    hide the real failure, so the escalation is deferred: that run really
    is aborting and reports its own cause, and the dirty worktree is not
    part of candidate.patch, which is cut from commits. When nothing is in
    flight the run carries on, a later ``git add -A`` would sweep the dirt
    into the deliverable, and a failed discard is a contract violation that
    escalates like ``_discard_or_escalate``.

    Callers must not compute the flag from ``sys.exc_info()`` — see
    ``_discarding_verification_dirt``, which is the supported way to get
    it right.
    """
    if _discard_verification_dirt(config, baseline, state):
        return
    if in_flight:
        log.warning(
            "%s: dirt could not be discarded, but an exception is already "
            "propagating — leaving the abort path to handle it",
            phase_label,
        )
        return
    raise PipelineEscalation(
        f"{phase_label}: verification dirt could not be discarded — "
        "uncommitted side effects could reach a later commit boundary"
    )


@contextlib.contextmanager
def _discarding_verification_dirt(
    config: BugFixConfig,
    baseline: WorktreeSnapshot | None,
    state: PipelineState | None,
    phase_label: str,
) -> Iterator[None]:
    """Run a verification, then discard whatever it dirtied — pass or fail.

    The ``in_flight`` flag handed to ``_finish_verification`` must mean
    "an exception is leaving *this* block", so that a failed discard
    escalates on the paths where the run carries on. It cannot be derived
    from ``sys.exc_info()``: that is per-thread and keeps reporting the
    enclosing handler's exception all the way down the call stack, so every
    verification reached from inside an ``except`` — which is how Phase 4b
    and the post-recovery re-verifies are always reached — saw a spurious
    ``True`` and downgraded its escalation to a warning. The dirt then
    survived to the next ``git add -A`` and landed in candidate.patch.
    Catching here is the only reading that is local to the block.
    """
    in_flight = False
    try:
        yield
    except BaseException:
        in_flight = True
        raise
    finally:
        _finish_verification(config, baseline, state, phase_label, in_flight=in_flight)


def _literal_pathspec(path: str) -> str:
    """A pathspec that matches *path* literally.

    Porcelain paths are filenames, not globs: a file literally named
    ``util/[ab].py`` passed bare to checkout/clean would glob-match
    ``util/a.py`` too and destroy pre-existing work. ``:(literal)``
    disables glob interpretation.
    """
    return f":(literal){path}"


def _paths_in_ref(config: BugFixConfig, ref: str, paths: list[str]) -> set[str] | None:
    """Which of *paths* exist in the tree of *ref* (batched, literal).

    Returns None when ``git ls-tree`` failed, so callers can fail closed
    instead of guessing that a path is absent.
    """
    ordered = sorted(set(paths))
    found: set[str] = set()
    for start in range(0, len(ordered), _PATHSPEC_BATCH):
        batch = ordered[start : start + _PATHSPEC_BATCH]
        ls = subprocess.run(
            [
                "git",
                "ls-tree",
                "--name-only",
                ref,
                "--",
                *(_literal_pathspec(p) for p in batch),
            ],
            cwd=config.repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if ls.returncode != 0:
            log.warning(
                "git ls-tree %s failed while discarding verification dirt "
                "(exit %d): %s",
                ref,
                ls.returncode,
                ls.stderr.strip(),
            )
            return None
        found.update(
            decoded
            for decoded in (
                _porcelain_path(line.strip()) for line in ls.stdout.splitlines()
            )
            if decoded
        )
    return found


def _restore_from_ref(config: BugFixConfig, ref: str, paths: list[str]) -> bool:
    """Write the *ref* version of *paths* back to the worktree, unstaged.

    Used to return already-dirty baseline files to the content they had
    before the verification ran. ``git checkout <ref> -- <path>`` updates
    the index too, so a reset follows to leave the change in the worktree
    only — the baseline's staging state is not meaningful between commit
    boundaries, its content is.

    A path absent from *ref* was *deleted* at the baseline: the index is
    unstaged and a copy the verification put back is removed, restoring the
    deletion. Skipping these instead would leave the verification's content
    in the tree, where the next ``git add -A`` boundary would commit it into
    the candidate patch — the leak this whole discard exists to stop.
    """
    ordered = sorted(set(paths))
    in_ref = _paths_in_ref(config, ref, ordered)
    if in_ref is None:
        return False
    ok = True
    if in_ref and not _run_git_pathspec_batches(
        config, ["checkout", ref, "--"], sorted(in_ref)
    ):
        ok = False
    # Reset every path, not just the restored ones: the checkout staged the
    # present paths, and a verification that staged its own recreation of a
    # baseline-deleted path must be unstaged too.
    if not _run_git_pathspec_batches(config, ["reset", "-q", "HEAD", "--"], ordered):
        return False
    for path in ordered:
        if path in in_ref:
            continue
        full = os.path.join(config.repo_path, path)
        try:
            if os.path.isfile(full) or os.path.islink(full):
                os.remove(full)
        except OSError as e:
            log.warning("Could not restore a baseline deletion of %s: %s", path, e)
            ok = False
    return ok


def _restore_tracked_files(
    config: BugFixConfig,
    paths: list[str],
    baseline_untracked: set[str] | None = None,
) -> bool:
    """Restore tracked files to HEAD, index included. Returns success.

    ``git checkout -- <path>`` restores the worktree from the *index*, so a
    verification command that staged changes (``git apply --index``,
    vendoring build steps) would keep them. Unstage first, then restore
    from HEAD; a path staged as a *new* file exists in neither, so its
    worktree copy is removed outright.

    ``baseline_untracked`` are the paths that were already untracked when
    the verification started. Such a file is not the verification's to
    delete: if it only *staged* one (``git add``, ``git add -A``), unstaging
    returns it to its baseline state and the delete below would destroy a
    file that was never in git and cannot be recovered. The set comes from
    the same before-snapshot the discard compares against, so it is only
    incomplete when the snapshot itself failed — in which case the discard
    is skipped entirely.

    Pathspecs are batched like every other boundary (ARG_MAX on
    kernel-scale trees). Returns False when any step failed, so the caller
    can escalate rather than let dirt survive silently.
    """
    repo = config.repo_path
    keep = baseline_untracked or set()
    if not _run_git_pathspec_batches(config, ["reset", "-q", "HEAD", "--"], paths):
        return False
    in_head = _paths_in_ref(config, "HEAD", paths)
    if in_head is None:
        return False
    ordered = sorted(set(paths))
    ok = True
    to_checkout = [p for p in ordered if p in in_head]
    if to_checkout and not _run_git_pathspec_batches(
        config, ["checkout", "HEAD", "--"], to_checkout
    ):
        ok = False
    left_in_place: list[str] = []
    for path in ordered:
        if path in in_head:
            continue
        if path in keep:
            # Pre-existing untracked file, only staged by the verification.
            # The reset above already restored its baseline state; deleting
            # it would destroy work the run does not own.
            left_in_place.append(path)
            continue
        # Staged as a new file: after the reset it is untracked on disk —
        # the reset unstaged it, so remove the worktree copy too. ``islink``
        # as well as ``isfile``: a dangling symlink (a link to a build
        # artifact that was never produced) fails ``isfile``, and leaving it
        # behind puts verification dirt in the next commit boundary.
        full = os.path.join(repo, path)
        try:
            if os.path.isfile(full) or os.path.islink(full):
                os.remove(full)
        except OSError as e:
            log.warning("Could not remove staged-new verification file %s: %s", path, e)
            ok = False
    if left_in_place:
        # One line, not one per file: a verification that runs `git add -A`
        # on a tree full of untracked output lands here with every one of
        # them.
        log.info(
            "Left %d pre-existing untracked file(s) in place after unstaging "
            "them at the verification boundary: %s",
            len(left_in_place),
            ", ".join(left_in_place[:5]),
        )
    return ok


def _prune_emptied_dirs(
    config: BugFixConfig,
    baseline_empty_dirs: set[str] | None,
    removed_paths: list[str] | set[str],
) -> None:
    """Remove directories that became empty during a verification.

    git clean removes files, not the directories left empty behind them.
    Directories that were already empty at the baseline are scaffolding the
    verification did not create — they are kept (git cannot see them, so
    only the recorded baseline set can protect them). When that set is
    unavailable (walk failed), the prune is disabled entirely.

    ``removed_paths`` are the untracked paths the discard just deleted; their
    ancestor directories are the only ones that can have become empty.
    Walking the whole repository to rediscover them would cost a full tree
    traversal per verification — on the same kernel-scale checkouts the
    rest of this module batches pathspecs for — and the answer is already
    known from what was removed. A directory the verification itself emptied
    (created and deleted a file inside) is not pruned; that leaves an empty
    directory behind, which is harmless and recorded by the next baseline.

    Deepest-first so a nested chain created by one command goes in a single
    pass; ``os.rmdir`` refuses non-empty directories, so scaffolding with
    contents (build output under the fence, ignored files) survives.
    """
    if baseline_empty_dirs is None or not removed_paths:
        return
    repo = os.path.abspath(config.repo_path)
    candidates: set[str] = set()
    for path in removed_paths:
        parts = path.split("/")[:-1]
        while parts:
            candidates.add("/".join(parts))
            parts.pop()
    # The repo root is never a prune candidate, and neither is anything the
    # baseline recorded as already empty.
    candidates -= baseline_empty_dirs
    for path in sorted(candidates, key=lambda p: p.count("/"), reverse=True):
        try:
            os.rmdir(os.path.join(repo, *path.split("/")))
        except OSError as e:
            log.debug("Not pruning %s: %s", path, e)


def _emit_candidate_patch_on_failure(
    config: BugFixConfig, tracker: Tracker, allow_test_only: bool = True
) -> None:
    """Best-effort candidate.patch export when the pipeline aborts.

    The benchmark verifier judges the exported patch on its own build+test
    gates, not the pipeline's internal verdict — and on escalation the agent
    may have produced a good backport that only Phase 4's re-verify rejected
    (observed on expat c8s, four identical runs: green tree, escalation, no
    patch, reward 0). Emit whatever exists between the frozen baseline and
    HEAD so the verifier can score the work on its merits.

    This function never commits anything: the phases commit agent work at
    their pre-verification boundaries (see ``_commit_worktree_edits``), so
    whatever is still uncommitted at abort time is verification-command
    side effects (e.g. an unpacked source tree), which must not be swept
    into the deliverable. The unexpected-error handler is the exception: an
    agent session that raised mid-flight has no boundary behind it, so that
    handler lands the pending work with ``_commit_worktree_edits`` before
    calling this.

    ``allow_test_only=False`` suppresses the export when every changed file
    is a test file: a ``PipelineStop`` after Phase 0.5c's test port must not
    submit a test-only patch as if it were the fix. Suppression is reserved
    for ``PipelineStop`` because a stop asserts "there is nothing to port"
    — any patch from it can only be the ported tests. An escalation makes
    no such assertion; the escalated fix may be real and merely rejected by
    an over-strict re-verify, so escalations always emit and let the
    independent verifier judge. Never raises.
    """
    try:
        if not os.path.isdir(config.repo_path):
            return
        patch_base = config.frozen_target_sha or config.target_branch
        if not allow_test_only:
            changed = _changed_files_since(config.repo_path, patch_base)
            if changed is None:
                # Cannot prove the patch is test-only, and suppressing a real
                # fix is the worse error: emit and let the verifier judge.
                log.warning(
                    "Failure path: could not determine the changed files "
                    "(git diff failed) — emitting without test-only suppression"
                )
            elif changed and all(_looks_like_test_path(f) for f in changed):
                log.info(
                    "Failure path: only test files changed since the frozen "
                    "baseline — not emitting a candidate patch"
                )
                return
        patch_bytes = git_format_patch_bytes(config.repo_path, base_ref=patch_base)
        if not patch_bytes.strip():
            # Not silent: an empty range here is indistinguishable, from the
            # verifier's side, from the bug this export exists to fix (a
            # moved target branch collapsing "target..HEAD"), so say which
            # baseline produced nothing rather than just writing no file.
            log.warning(
                "Failure path: no candidate patch emitted — the range from "
                "the frozen baseline (%s) to HEAD is empty, so no committed "
                "agent work exists to export",
                patch_base,
            )
            return
        os.makedirs(tracker.output_dir, exist_ok=True)
        patch_path = os.path.join(tracker.output_dir, PATCH_FILE)
        with open(patch_path, "wb") as f:
            f.write(patch_bytes)
        log.info(
            "Failure path: candidate patch written to %s (%d bytes)",
            patch_path,
            len(patch_bytes),
        )
    except Exception as e:
        log.warning("Failure-path patch export failed: %s", e)


def _restore_target_baseline(
    source_path: str, worktree_path: str, branch: str, frozen_sha: str
) -> str | None:
    """Point the target branch back at the frozen baseline if the agent moved it.

    The task verifier builds its own worktree from the branch NAME; if the
    agent left its commits on the target branch, a pristine-baseline apply
    of candidate.patch would fail. The agent's work stays preserved in
    candidate.patch, on the ``amalgamator/`` branch for successful runs, and
    — when no deliverable exists — on the ``amalgamator-failed/`` branch
    created here, so restoring never discards it.

    Returns ``None`` when the branch is at the frozen baseline (or was
    restored), and a human-readable reason when it was left moved. Every
    skip case has the same consequence — the verifier may apply
    candidate.patch to a non-pristine tree and score 0, which is exactly the
    failure this PR exists to prevent — so the caller records the reason in
    the run summary rather than leaving it in a log nobody reads on a
    benchmark run.

    This is a ``run_targets`` responsibility: it owns the worktree and the
    source checkout, and only it knows the frozen baseline the branch must
    return to. Callers of ``run_pipeline`` that manage their own checkouts
    must arrange their own cleanup. Never raises.
    """
    try:
        if not frozen_sha:
            return (
                "no frozen baseline was recorded — cannot tell whether the branch moved"
            )
        current = git_rev_parse(source_path, branch)
        if current == frozen_sha:
            return None
        # Only local branches (refs/heads/*) can be repointed. "branch" may
        # name a remote-tracking ref or a tag (origin/main, v1.2); moving a
        # remote-tracking ref corrupts the view of the remote, and
        # "git branch -f <tag> <sha>" creates a bogus same-named local
        # branch instead of touching the tag. Non-branch refs are left
        # alone: the verifier building from them is unaffected by the
        # agent's local commits either way.
        sym = subprocess.run(
            ["git", "rev-parse", "--symbolic-full-name", branch],
            cwd=source_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).stdout.strip()
        if not sym.startswith("refs/heads/"):
            reason = (
                f"target ref resolves to {sym or 'nothing'}, not a local "
                "branch — only refs/heads/* are restored, so it is left at "
                f"{current[:12]}"
            )
            log.warning(
                "Target ref %s resolves to %s, not a local branch — leaving "
                "it at %s; only refs/heads/* are restored",
                branch,
                sym or "nothing",
                current[:12],
            )
            return reason
        # Never move a branch that another worktree holds checked out: the
        # ref is shared state, and repointing it under that checkout corrupts
        # the other worktree's view (its index and HEAD still reference the
        # old tip while the branch name resolves elsewhere). Our own
        # pipeline worktree is excluded — it is detached below. The check
        # fails closed: if the worktree list cannot be read, restoration is
        # skipped rather than guessing.
        holders = _branch_checkout_holders(source_path, sym, exclude=worktree_path)
        if holders is None:
            reason = (
                "cannot determine which worktrees hold the target branch "
                f"(git worktree list failed) — it is left at {current[:12]}"
            )
            log.warning(
                "Cannot determine which worktrees hold %s — leaving it at "
                "%s; restoration requires a readable worktree list",
                branch,
                current[:12],
            )
            return reason
        if holders:
            reason = (
                "target branch is checked out in another worktree "
                f"({', '.join(holders)}) — the shared ref is left at "
                f"{current[:12]}"
            )
            log.warning(
                "Target branch %s is checked out in %s — leaving it at %s; "
                "the ref is shared state and will not be moved under another "
                "worktree",
                branch,
                ", ".join(holders),
                current[:12],
            )
            return reason
        log.warning(
            "Target branch %s moved during the run (%s -> %s); restoring "
            "the frozen baseline so the verifier applies candidate.patch "
            "to a pristine tree",
            branch,
            frozen_sha[:12],
            current[:12],
        )
        # Preserve the moved tip first: if no candidate.patch was emitted,
        # this ref is the only surviving copy of the agent's commits.
        preserve_name = "amalgamator-failed/" + _sanitize_branch_slug(branch)
        preserved = subprocess.run(
            ["git", "branch", "-f", preserve_name, current],
            cwd=source_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if preserved.returncode != 0:
            # Resetting now would leave the moved commits reachable only
            # from the pipeline worktree, which cleanup deletes — and when
            # no candidate.patch was emitted this ref was the only copy of
            # the agent's work. Fail closed: report instead of resetting.
            reason = (
                f"could not preserve the moved tip on {preserve_name} "
                f"({(preserved.stderr or '').strip()}) — the target branch is "
                f"left at {current[:12]} rather than reset, so the moved "
                "commits keep a ref"
            )
            log.warning(
                "Could not preserve the moved tip on %s (%s) — leaving %s at "
                "%s instead of resetting it; the moved commits would otherwise "
                "have no remaining ref",
                preserve_name,
                (preserved.stderr or "").strip(),
                branch,
                current[:12],
            )
            return reason
        log.info("Moved tip preserved on branch %s", preserve_name)
        # Detach the worktree HEAD first so the checkout is consistent with
        # the moved ref; the commits stay reachable from the worktree until
        # cleanup, and live on in candidate.patch regardless. If the detach
        # fails the branch is still checked out here, so moving it would
        # corrupt this worktree — skip the update entirely.
        detach = subprocess.run(
            ["git", "checkout", "--detach"],
            cwd=worktree_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if detach.returncode != 0:
            reason = (
                "git checkout --detach failed in the pipeline worktree — the "
                f"branch is still checked out there and is left at {current[:12]}"
            )
            log.warning(
                "git checkout --detach failed (%s) — leaving %s at %s; the "
                "branch is still checked out in the pipeline worktree",
                (detach.stderr or "").strip(),
                branch,
                current[:12],
            )
            return reason
        # Compare-and-swap: if the branch moved again between the read above
        # and this update, git update-ref fails and the concurrent writer's
        # value wins — we never clobber commits we did not observe.
        result = subprocess.run(
            ["git", "update-ref", sym, frozen_sha, current],
            cwd=source_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            reason = (
                f"git update-ref (CAS) failed — {branch} appears to have "
                "moved concurrently and was left where it was"
            )
            log.warning(
                "git update-ref (CAS) failed — %s moved concurrently; "
                "leaving it alone: %s",
                sym,
                (result.stderr or "").strip(),
            )
            return reason
        return None
    except Exception as e:
        log.warning("Target baseline restore failed: %s", e)
        return f"restore failed: {e}"


def _branch_checkout_holders(
    source_path: str, sym_ref: str, exclude: str
) -> list[str] | None:
    """Worktrees (other than ``exclude``) with ``sym_ref`` checked out.

    Returns None when the worktree list cannot be read — callers must treat
    that as "unknown" and fail closed, never as "no holders".
    """
    result = subprocess.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=source_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        return None
    exclude_real = os.path.realpath(exclude)
    paths: list[tuple[str | None, str | None]] = []
    current_path: str | None = None
    current_branch: str | None = None
    for line in result.stdout.splitlines():
        if line.startswith("worktree "):
            paths.append((current_path, current_branch))
            # Porcelain paths are C-quoted when they contain special
            # characters; unquote before comparing realpaths, or a worktree
            # under a path with a space or non-ASCII byte is missed and the
            # branch is repointed under a live checkout.
            current_path = _porcelain_path(line[len("worktree ") :])
            current_branch = None
        elif line.startswith("branch "):
            current_branch = line[len("branch ") :]
    paths.append((current_path, current_branch))
    return [
        path
        for path, branch in paths
        if path is not None
        and branch == sym_ref
        and os.path.realpath(path) != exclude_real
    ]


def run_pipeline(
    config: BugFixConfig | None = None,
    claude_config: ClaudeConfig | None = None,
    output_dir: str = "runs",
) -> tuple[Dossier, Tracker]:
    """Orchestrate the full pipeline: triage, baseline, cherry-pick, resolve, verify, equivalence."""
    if config is None:
        raise ConfigError("run_pipeline() requires a config")
    if claude_config is None:
        raise ConfigError("run_pipeline() requires a claude_config")

    # Freeze the target baseline before any agent phase runs. Phase 0.5
    # drives an LLM with shell access inside this worktree, and it may
    # attach HEAD to the shared target branch ref and commit there
    # (observed 2026-10-15: the django run whose format-patch
    # "target..HEAD" then exported an empty range). Everything that later
    # computes "what did the agent produce" must range from this SHA, not
    # from the movable branch name.
    # Always re-freeze, by design: this is runtime state of *this* run, and
    # a config object reused across runs must not keep ranging its patches
    # from the previous run's (possibly moved) baseline. A caller-provided
    # frozen_target_sha is therefore intentionally overwritten — passing a
    # baseline in buys nothing. run_targets constructs a fresh config per
    # target, so only direct run_pipeline callers reusing a config are
    # affected, and for them the overwrite is the safe behavior.
    try:
        config.frozen_target_sha = git_rev_parse(config.repo_path, config.target_branch)
    except Exception:
        try:
            config.frozen_target_sha = git_rev_parse(config.repo_path, "HEAD")
        except Exception:
            config.frozen_target_sha = ""
            log.warning(
                "Could not freeze the target baseline in %s; patch "
                "export falls back to the branch name",
                config.repo_path,
            )

    # Checked after the freeze, not before: run_targets restores the branch
    # from this SHA in a ``finally``, so even a run rejected here needs a
    # baseline recorded — otherwise every such run reports the branch as
    # "not confirmed at the frozen baseline" when it never moved.
    if not config.source_fix_commit:
        raise ConfigError(
            "source_fix_commit is empty. In patch mode, run ingest_patch() "
            "before calling run_pipeline."
        )

    from common.model_registry import public_config_snapshot

    tracker = Tracker(
        issue_id=config.issue_id,
        config_dict=public_config_snapshot(config),
        model=claude_config.model,
        profile=claude_config.profile,
        output_dir=output_dir,
    )

    state = PipelineState()
    state.dossier = Dossier(
        issue_id=config.issue_id,
        source_branch=config.source_branch,
        target_branch=config.target_branch,
        fix_commit=config.source_fix_commit,
        bug_description=f"Porting fix for {config.issue_id}",
    )

    # Load the external resolver context (hybrid pipelines). Absent or
    # empty file yields the inactive strategy object: every rendered
    # section is "" and the pipeline behaves exactly as before.
    from auto_bug_fix.external_context import load_external_context

    config.external_context = load_external_context(config.external_context_file)
    if config.external_context.active:
        log.info(
            "External resolver context active: %s (%d findings, %d resolved files)",
            config.external_context.source_path,
            len(config.external_context.findings),
            len(config.external_context.resolved_files),
        )

    try:
        return _run_pipeline_phases(config, claude_config, state, tracker)
    except (PipelineStop, PipelineEscalation) as e:
        tracker.set_outcome(_pipeline_outcome(e))
        # A PipelineStop after Phase 0.5c's test port must not submit a
        # test-only patch as if it were the fix; every other failure path
        # emits whatever work exists. Export before writing the human view
        # so its candidate.patch link reflects the file that exists.
        _emit_candidate_patch_on_failure(
            config, tracker, allow_test_only=not isinstance(e, PipelineStop)
        )
        _write_dossier_on_failure(state, tracker)
        raise
    except Exception:
        tracker.set_outcome("error")
        # An unexpected error can leave an agent session's edits in the
        # worktree with no commit boundary behind them (an SDK/transport
        # error after the agent wrote its fix is the common case), and the
        # export below reads commits only. Land that work first — best
        # effort and non-raising, and ``_stage_agent_work`` keeps build
        # output out where it can be accounted for. Without this the fix is
        # destroyed with the worktree.
        _commit_worktree_edits(config, "failure-path export", state)
        _emit_candidate_patch_on_failure(config, tracker)
        _write_dossier_on_failure(state, tracker)
        raise
    finally:
        run_path = tracker.save()
        log.info("Run saved to %s", run_path)
        print(tracker.summary())


def _force_resolve_for_phase_4b(config: BugFixConfig, state: PipelineState) -> None:
    """Land whatever the failed cherry-pick resolution produced, for Phase 4b.

    Extracted from the Phase 2+3a recovery handler so the boundary is
    reachable from tests: it is the one commit boundary that must commit
    *before* it escalates. Phase 4b and the failure-path export both read
    commits only, and ``_emit_candidate_patch_on_failure`` never commits,
    so raising on an incomplete stage before ``git_commit`` would discard
    the conflicts this function just force-resolved.

    Raises PipelineEscalation when a staging step failed: the commit
    stands and carries what it could, but the run must not continue as
    though the boundary had been complete.
    """
    status = git_status_porcelain_all(config.repo_path)
    if not status.success:
        # Fail closed: an unreadable status taken as "no conflicts" would
        # reset a tree that may still hold them.
        raise PipelineEscalation(
            "Phase 2+3a force-resolve: could not read the worktree "
            f"(exit {status.exit_code}): {status.stderr.strip()}"
        )
    remaining_conflicts = _conflicted_files(status.stdout.splitlines())
    if remaining_conflicts:
        state.force_resolved_with_theirs = True
        log.info(
            "Force-resolving %d remaining conflicts with --theirs before Phase 4b",
            len(remaining_conflicts),
        )
        for f in remaining_conflicts:
            subprocess.run(
                ["git", "checkout", "--theirs", "--", f],
                cwd=config.repo_path,
                capture_output=True,
            )
            subprocess.run(
                ["git", "add", "--", f], cwd=config.repo_path, capture_output=True
            )
        staged = _stage_agent_work(config, state)
        git_commit(
            config.repo_path,
            f"Port {config.issue_id} (partial — force-resolved for Phase 4b)\n\n"
            f"[ {len(remaining_conflicts)} conflicts force-resolved with --theirs ]",
            trailers=_COAUTHOR_TRAILERS,
        )
        # Commit first, escalate after: this boundary feeds Phase 4b and
        # the failure-path export, neither of which commits anything.
        _require_complete_stage(
            staged, "Phase 2+3a force-resolve (remaining conflicts)"
        )
    else:
        cherry_pick_in_progress = (
            subprocess.run(
                ["git", "rev-parse", "--verify", "CHERRY_PICK_HEAD"],
                cwd=config.repo_path,
                capture_output=True,
            ).returncode
            == 0
        )
        if cherry_pick_in_progress:
            subprocess.run(
                ["git", "cherry-pick", "--abort"],
                cwd=config.repo_path,
                capture_output=True,
            )
        # Reset to the frozen baseline, not the (movable) branch name.
        git_reset_hard(
            config.repo_path, config.frozen_target_sha or config.target_branch
        )
        git_cherry_pick(config.repo_path, config.source_fix_commit)
        status = git_status_porcelain_all(config.repo_path)
        if not status.success:
            raise PipelineEscalation(
                "Phase 2+3a force-resolve: could not read the worktree after "
                f"re-applying the cherry-pick (exit {status.exit_code}): "
                f"{status.stderr.strip()}"
            )
        force_conflicts = _conflicted_files(status.stdout.splitlines())
        state.force_resolved_with_theirs = bool(force_conflicts)
        if force_conflicts:
            log.info(
                "Re-applied cherry-pick, force-resolving %d conflicts with --theirs",
                len(force_conflicts),
            )
            for f in force_conflicts:
                subprocess.run(
                    ["git", "checkout", "--theirs", "--", f],
                    cwd=config.repo_path,
                    capture_output=True,
                )
                subprocess.run(
                    ["git", "add", "--", f],
                    cwd=config.repo_path,
                    capture_output=True,
                )
        staged = _stage_agent_work(config, state)
        git_commit(
            config.repo_path,
            f"Port {config.issue_id} (force-resolved for Phase 4b)\n\n"
            f"[ All conflicts force-resolved with --theirs ]",
            trailers=_COAUTHOR_TRAILERS,
        )
        _require_complete_stage(
            staged, "Phase 2+3a force-resolve (re-applied cherry-pick)"
        )


def _pre_cherry_pick_cleanup(config: BugFixConfig, state: PipelineState) -> None:
    """Commit what a pre-cherry-pick step left staged, then reset to HEAD.

    The reset is ``--hard``, so an unreadable status here is not benign: it
    would be taken for "nothing to commit" and the work just staged would be
    discarded. Fail closed instead — an unreadable status is not a clean
    tree, the same rule every other call site in this module follows.
    """
    _stage_or_escalate(config, state, "Pre-cherry-pick cleanup")
    status = git_status_porcelain_all(config.repo_path)
    if not status.success:
        raise PipelineEscalation(
            "Pre-cherry-pick cleanup: could not read the worktree "
            f"(exit {status.exit_code}): {status.stderr.strip()} — the reset "
            "would discard the work this boundary just staged"
        )
    if status.stdout.strip():
        git_commit(config.repo_path, f"Pre-cherry-pick cleanup for {config.issue_id}")
    git_reset_hard(config.repo_path, "HEAD")


def _run_pipeline_phases(
    config: BugFixConfig,
    claude_config: ClaudeConfig,
    state: PipelineState,
    tracker: Tracker,
) -> tuple[Dossier, Tracker]:
    """Execute all pipeline phases. Separated from run_pipeline for try/finally tracker saving."""
    state.protected_refs = _protected_refs(
        config.repo_path, (config.target_branch, config.source_branch)
    )
    if config.fix_patch:
        msg = _run_git(
            config.repo_path, ["log", "-1", "--format=%B", config.source_fix_commit]
        )
        trailer_match = [
            line
            for line in msg.stdout.splitlines()
            if line.startswith(f"{PATCH_TRAILER_KEY}:")
        ]
        ingest_lines = [
            f"Patch file: {config.fix_patch}",
            f"Source fix commit (synthetic): {config.source_fix_commit}",
        ]
        if trailer_match:
            ingest_lines.append(f"Trailer: {trailer_match[0]}")
        state.dossier.add("Patch ingest", "\n".join(ingest_lines), "Phase -1 — Ingest")

    assessment: dict = {}
    fused_pre_red_ok = False
    turbo_series = config.turbo and bool(config.source_fix_commits)
    if config.turbo:
        if turbo_series:
            log.info(
                "turbo: series mode — per-commit resolution; "
                "Phase 4 build/test deferred until the series is complete"
            )
            state.dossier.add(
                "Turbo series mode",
                "Phase 0.5/cluster/skip/drop policy kept; turbo resolves each "
                "commit; build/test and Phase 4a run once after the series.",
                "Phase 0",
            )
        else:
            log.info(
                "turbo: skipping Phase 0 through Phase 1.5; starting at cherry-pick"
            )
            state.dossier.add(
                "Turbo mode",
                "Phase 0 through Phase 1.5 skipped; starting at the cherry-pick. "
                "The operator allowlist is applied directly, and an empty/already-"
                "applied cherry-pick stops instead of entering force-resolve.",
                "Phase 0",
            )
        if config.allowed_modules is not None:
            state.allowed_modules = list(config.allowed_modules)
            state.dossier.add(
                "Operator allowlist",
                "\n".join(state.allowed_modules) or "(empty)",
                "Turbo mode",
            )
        if not turbo_series:
            # Phase 0 is skipped in single-commit turbo; keep the one cheap
            # git-log scan whose output feeds evidence and fallback prompts.
            _scan_followup_fixes(config, state, tracker)
    if not config.turbo or turbo_series:
        with tracker.phase("Phase 0 — Triage"):
            triage_gates = phase_0_triage(config, claude_config, state)
            state.dossier.add("Triage result", str(triage_gates), "Phase 0")
            tracker.record_gate("forward_patch_id", triage_gates["forward_patch_id"])
            tracker.record_gate("ancestry", triage_gates["ancestry"])

            _scan_followup_fixes(config, state, tracker)

        with tracker.phase("Phase 0.5 — Semantic triage"):
            assessment: dict = {}
            fused_pre_red_ok = False
            if config.fused_pre_red and config.source_fix_commits:
                log.info(
                    "Phase 0.5: fused pre-RED session skipped in commit-series mode — "
                    "the series needs its own triage and per-cluster planning"
                )
                tracker.record_gate("pre_red_mode", "series_legacy")
            if config.fused_pre_red and not config.source_fix_commits:
                assessment = (
                    _run_fused_pre_red_phase(config, claude_config, state, tracker)
                    or {}
                )
                fused_pre_red_ok = bool(assessment)
                if not fused_pre_red_ok:
                    log.warning(
                        "Fused pre-RED session failed — falling back to separate "
                        "Phase 0.5/0.5b/0.5c"
                    )
                    tracker.record_gate("pre_red_mode", "fused_fallback")
            if not assessment:
                deterministic = (
                    _series_triage_assessment(config, state)
                    if config.source_fix_commits
                    else {}
                )
                assessment = phase_0_5_semantic_triage(
                    config, claude_config, state, tracker
                )
                if deterministic:
                    assessment = _merge_series_assessment(deterministic, assessment)
                    state.triage_assessment = assessment
                    state.priority_files = (
                        assessment.get("priority_files") or state.allowed_modules
                    )
                    _ensure_series_clusters(config, claude_config, state, tracker)
            state.dossier.add(
                "Semantic triage",
                json.dumps(assessment, indent=2) if assessment else "no assessment",
                "Phase 0.5",
            )
            tracker.record_gate(
                "difficulty", assessment.get("estimated_difficulty", "unknown")
            )
            tracker.record_gate(
                "recommendation", assessment.get("recommendation", "unknown")
            )
            tracker.record_gate("triage_effort", config.triage_effort or "inherit")
            tracker.record_gate("run_effort", claude_config.effort or "unset")
            triage_dest: str | None = None
            if assessment:
                triage_dest = os.path.join(tracker.output_dir, "semantic_triage.json")
                with open(triage_dest, "w") as f:
                    json.dump(assessment, f, indent=2)

            if config.evidence_checks:
                prereqs = state.triage_assessment.get("prerequisites", [])
                if prereqs:
                    try:
                        corrections = validate_triage_prerequisites(
                            config.repo_path, config.target_branch, prereqs
                        )
                    except Exception as e:
                        log.warning("Triage prerequisite validation failed: %s", e)
                        corrections = []
                    for corr in corrections:
                        log.warning(
                            "Triage correction: %s — %s", corr.symbol, corr.correction
                        )
                        for p in prereqs:
                            if p.get("symbol") == corr.symbol:
                                p["corrected"] = True
                                p["original_reason"] = corr.original_reason
                                p["reason"] = corr.correction
                        state.dossier.add(
                            f"Triage correction: {corr.symbol}",
                            f"Original: {corr.original_reason}\n"
                            f"Correction: {corr.correction}",
                            "Phase 0.5.1 — deterministic prerequisite validation",
                        )
                    if corrections:
                        tracker.record_gate("triage_corrections", str(len(corrections)))
                        if assessment and triage_dest is not None:
                            with open(triage_dest, "w") as f:
                                json.dump(assessment, f, indent=2)

    cherry_pick_succeeded = False
    try:
        if not config.turbo or turbo_series:
            prereqs = state.triage_assessment.get("prerequisites", [])
            portable_prereqs = [
                p
                for p in prereqs
                if p.get("portable", False) and p.get("introduced_by")
            ]
            if (
                portable_prereqs
                and not fused_pre_red_ok
                and not config.source_fix_commits
            ):
                with tracker.phase("Phase 0.5b — Prerequisite chain"):
                    ported = port_prerequisite_chain(
                        config, claude_config, state, tracker
                    )
                    state.dossier.add(
                        "Prerequisites ported",
                        json.dumps(ported, indent=2) if ported else "none",
                        "Phase 0.5b",
                    )
                    tracker.record_gate("prerequisites_ported", str(len(ported)))
            elif portable_prereqs and config.source_fix_commits:
                # Series mode ports the ordered upstream commits exactly as the
                # source branch presents them. Porting triage-inferred
                # prerequisites first would change that order and can pull in a
                # large feature the series does not need on its own (e.g. the
                # billion-laughs accounting on expat 2.2.5).
                log.info(
                    "Phase 0.5b: skipping prerequisite chain in commit-series mode "
                    "(%d portable prerequisite(s) not ported)",
                    len(portable_prereqs),
                )
                state.dossier.add(
                    "Prerequisites skipped (commit-series mode)",
                    "\n".join(
                        f"{p.get('symbol', 'unknown')}: {p.get('introduced_by', '')}"
                        for p in portable_prereqs
                    ),
                    "Phase 0.5b",
                )
                tracker.record_gate("prerequisites_ported", "0 (series mode)")

            test_files_in_commit = _planned_test_files(state)
            if test_files_in_commit and not fused_pre_red_ok:
                with tracker.phase("Phase 0.5c — Test port"):
                    head_before_test_port = git_rev_parse(config.repo_path, "HEAD")
                    # The test-port agent may commit for itself; the boundary
                    # below only covers what it left in the worktree.
                    with _agent_commit_guard(
                        config, state, "Phase 0.5c", head_before_test_port
                    ):
                        ported_tests = phase_0_5c_test_port(
                            config,
                            claude_config,
                            state,
                            tracker,
                            test_files=test_files_in_commit,
                        )
                    state.dossier.add(
                        "Test port",
                        "\n".join(ported_tests) if ported_tests else "no tests ported",
                        "Phase 0.5c",
                    )
                    tracker.record_gate("test_files_ported", str(len(ported_tests)))
                    if ported_tests:
                        _stage_or_escalate(config, state, "Phase 0.5c (test port)")
                        git_commit(
                            config.repo_path,
                            f"Port test files for {config.issue_id} (Phase 0.5c)\n\nPorted before fix to enable RED/GREEN checking",
                        )

            if not config.turbo:
                with tracker.phase("Phase 1 — Baseline + RED"):
                    phase_1_baseline_and_red(
                        config,
                        claude_config,
                        state,
                        skip_tests=bool(config.source_fix_commits),
                    )

                    baseline_summary = f"Build: {'PASSED' if state.baseline_build_exit == 0 else 'FAILED (exit ' + str(state.baseline_build_exit) + ')'}"
                    if config.source_fix_commits:
                        baseline_summary += (
                            f"\nTest ({config.test_command}): skipped (commit-series mode; "
                            "runs after the final commit)"
                        )
                    else:
                        baseline_summary += f"\nTest ({config.test_command}): {'PASSED' if not state.baseline else str(len(state.baseline)) + ' pre-existing failures'}"
                    for entry in state.baseline_verification:
                        status = (
                            "PASSED"
                            if entry["exit_code"] == 0
                            else f"FAILED (exit {entry['exit_code']}, pre-existing)"
                        )
                        baseline_summary += f"\n{entry['cmd']}: {status}"
                    state.dossier.add(
                        "Baseline (clean target branch)", baseline_summary, "Phase 1"
                    )

                if state.red_passed_output:
                    with tracker.phase("Phase 1.5 — RED triage"):
                        triage_result = phase_1_5_red_triage(
                            config, claude_config, state, tracker
                        )
                        verdict = (
                            triage_result.get("verdict", "inconclusive").strip().lower()
                        )
                        tracker.record_gate("red_triage_verdict", verdict)
                        state.dossier.add(
                            "RED triage",
                            f"Verdict: {verdict}\n{triage_result.get('reasoning', 'no reasoning')}",
                            "Phase 1.5",
                        )

                        if verdict == "not_vulnerable":
                            raise PipelineStop(
                                f"RED triage: target branch is not vulnerable — {triage_result.get('reasoning', '')[:200]}"
                            )

                        if verdict == "mitigated":
                            log.info(
                                "RED triage: root cause present but mitigated — porting fix for defense-in-depth"
                            )
                            state.red_passed_output = ""

                        elif verdict == "vulnerable":
                            replacement = triage_result.get("replacement_test_file")
                            if replacement and os.path.exists(replacement):
                                log.info(
                                    "RED triage produced replacement test — rerunning RED check"
                                )
                                _stage_or_escalate(
                                    config, state, "Phase 1.5 (replacement test)"
                                )
                                git_commit(
                                    config.repo_path,
                                    f"RED triage replacement test for {config.issue_id} (Phase 1.5)",
                                )
                                # Baseline for the rerun's own side effects: the
                                # replacement test is committed above, so anything the
                                # rerun dirties is verification dirt, not agent work.
                                rerun_baseline = _worktree_snapshot(config)
                                with _discarding_verification_dirt(
                                    config,
                                    rerun_baseline,
                                    state,
                                    "Phase 1.5 RED re-run",
                                ):
                                    rerun_exit, rerun_output = capture_output(
                                        [config.test_command],
                                        config.build_dir,
                                        timeout=config.command_timeout,
                                    )
                                if rerun_exit != 0:
                                    log.info(
                                        "RED triage replacement test confirms vulnerability (exit %d) — continuing",
                                        rerun_exit,
                                    )
                                    state.baseline = parse_test_failures(
                                        rerun_output, ""
                                    )
                                    state.red_passed_output = ""
                                else:
                                    log.warning(
                                        "RED triage replacement test also passes — escalating to Phase 4b"
                                    )
                                    raise PipelineEscalation(
                                        "RED triage: replacement test also passes on unmodified code"
                                    )
                            else:
                                log.warning(
                                    "RED triage says vulnerable but no valid replacement test — escalating"
                                )
                                raise PipelineEscalation(
                                    "RED triage: vulnerable verdict but no replacement test produced"
                                )
                        else:
                            raise PipelineEscalation(
                                "RED triage inconclusive — escalating to Phase 4b"
                            )

            _pre_cherry_pick_cleanup(config, state)

        with tracker.phase("Phase 2+3a — Cherry-pick and resolve"):
            if config.turbo:
                tracker.record_gate("turbo", "on")
            if turbo_series:
                tracker.record_gate("turbo_series", "on")
            if state.followup_fixes:
                tracker.record_gate("followup_fixes", str(len(state.followup_fixes)))
            files_to_skip = state.triage_assessment.get("files_to_skip", [])
            fix_commits = config.source_fix_commits or [config.source_fix_commit]
            cp_results: list[str] = []
            groups = _prepare_series_clusters(config, state, tracker)
            if groups:
                total = sum(len(cluster.commits) for cluster in groups)
                seen = 0
                for cluster in groups:
                    plan = _generate_cluster_plan(
                        config, claude_config, state, tracker, cluster
                    )
                    if plan:
                        # The resolvers already receive triage_assessment
                        # verbatim, so the plan travels with it.
                        state.triage_assessment["cluster_plan"] = plan
                    state.current_cluster = cluster.id
                    if config.turbo:
                        # Turbo's unit is one cherry-pick with one fix diff.
                        # Series mode therefore applies one commit at a time
                        # and lets the cluster policy decide grouping only for
                        # the established resolver.
                        batches = [[commit] for commit in cluster.commits]
                        if config.batch_conflicting_commits:
                            tracker.record_gate("turbo_series_batches", "disabled")
                    else:
                        batches = (
                            batch_groups(
                                cluster, max_commits=config.cluster_max_commits
                            )
                            if config.batch_conflicting_commits
                            and cluster.predicted_conflicts
                            else [[commit] for commit in cluster.commits]
                        )
                    for position, batch in enumerate(batches, start=1):
                        seen += len(batch)
                        if len(batch) == 1:
                            commit = batch[0]
                            label = (
                                f"commit {seen}/{total} ({commit[:12]}) "
                                f"[cluster {cluster.id} {position}/{len(batches)}]"
                            )
                            cp_results.append(
                                cherry_pick_and_resolve(
                                    config,
                                    claude_config,
                                    state,
                                    tracker,
                                    commit=commit,
                                    label=label,
                                    files_to_skip=files_to_skip,
                                    drop_empty=total > 1,
                                    defer_turbo_verify=turbo_series,
                                )
                            )
                        else:
                            first = seen - len(batch) + 1
                            label = (
                                f"commits {first}-{seen}/{total} "
                                f"(batch of {len(batch)}: {batch[0][:8]}..{batch[-1][:8]}) "
                                f"[cluster {cluster.id} {position}/{len(batches)}]"
                            )
                            cp_results.append(
                                cherry_pick_batch_and_resolve(
                                    config,
                                    claude_config,
                                    state,
                                    tracker,
                                    commits=batch,
                                    label=label,
                                    files_to_skip=files_to_skip,
                                )
                            )
                        _restore_protected_refs(config, state)
                    if plan:
                        failures = _verify_cluster_plan(config, plan)
                        if failures:
                            log.warning(
                                "Cluster %s: %d plan check(s) failed — one repair pass",
                                cluster.id,
                                len(failures),
                            )
                            failures = _repair_cluster_plan(
                                config,
                                claude_config,
                                state,
                                tracker,
                                cluster,
                                plan,
                                failures,
                            )
                        if failures:
                            # Plan checks are predicates, not build/test
                            # commands. A failing predicate is evidence for the
                            # reviewer, never a reason to abort the series.
                            log.warning(
                                "Cluster %s: plan checks still failing — "
                                "recording as advisory: %s",
                                cluster.id,
                                "; ".join(failures),
                            )
                            tracker.record_gate(f"cluster_{cluster.id}", "advisory")
                            if state.dossier:
                                state.dossier.add(
                                    f"Cluster {cluster.id}: plan-check advisories",
                                    "\n".join(failures),
                                    "Phase 2.5 (cluster plan)",
                                )
                        else:
                            tracker.record_gate(f"cluster_{cluster.id}", "verified")
                        state.dossier.add(
                            f"Cluster {cluster.id}",
                            json.dumps(plan, indent=2),
                            "Phase 2.5 (cluster plan)",
                        )
                    state.triage_assessment.pop("cluster_plan", None)
                if state.dropped_commits:
                    tracker.record_gate(
                        "clusters_dropped", str(len(state.dropped_commits))
                    )
            else:
                for index, commit in enumerate(fix_commits, start=1):
                    if len(fix_commits) == 1:
                        label = f"main commit ({config.issue_id})"
                    else:
                        label = f"commit {index}/{len(fix_commits)} " f"({commit[:12]})"
                    cp_results.append(
                        cherry_pick_and_resolve(
                            config,
                            claude_config,
                            state,
                            tracker,
                            commit=commit,
                            label=label,
                            files_to_skip=files_to_skip,
                            drop_empty=len(fix_commits) > 1,
                            defer_turbo_verify=turbo_series,
                        )
                    )
                    _restore_protected_refs(config, state)
            if turbo_series:
                tracker.record_gate(
                    "turbo_series_attempts", str(state.turbo_series_attempts)
                )
                tracker.record_gate(
                    "turbo_series_resolved", str(state.turbo_series_resolved)
                )
                tracker.record_gate(
                    "turbo_series_fallback", str(state.turbo_series_fallback)
                )
                tracker.record_gate(
                    "turbo_series_model_calls",
                    str(state.turbo_series_model_calls),
                )
                tracker.record_gate(
                    "turbo_series_seconds", f"{state.turbo_series_seconds:.1f}"
                )
                tracker.record_gate(
                    "turbo_series_port_commits",
                    str(state.turbo_series_port_commits),
                )
                tracker.record_gate("resolution_mode", "turbo_series")

            cp_result = (
                "clean"
                if all(result == "clean" for result in cp_results)
                else "resolved"
            )
            state.cherry_pick_path = cp_result
            state.dossier.cherry_pick_path = cp_result
            tracker.record_gate("cherry_pick", cp_result)

            regen_cmds = state.triage_assessment.get("regeneration_commands", [])
            if regen_cmds and files_to_skip:
                state.dossier.add(
                    "Regeneration commands needed",
                    "\n".join(regen_cmds),
                    "Phase 0.5 semantic triage",
                )

        regen_cmds = [
            c
            for c in state.triage_assessment.get("regeneration_commands", [])
            if _validate_shell_command(c)
        ]
        files_skipped = state.triage_assessment.get("files_to_skip", [])
        if regen_cmds and files_skipped and not state.fused_resolution_ran:
            with tracker.phase("Phase 3b — Regeneration"):
                phase_3b_regeneration(config, state, regen_cmds)

        cherry_pick_succeeded = True

    except (PipelineEscalation, RuntimeError, OSError, subprocess.SubprocessError) as e:
        # A session may have moved a branch before failing; the recovery path
        # resets to the target branch, so restore the refs first.
        _restore_protected_refs(config, state)
        if config.source_fix_commits:
            # Series mode must not silently collapse back to the merge commit
            # in _force_resolve_for_phase_4b: that would defeat the point of
            # applying each upstream commit separately.
            raise PipelineEscalation(
                f"commit-series mode failed at {type(e).__name__}: {e}; "
                "refusing to fall back to a merge-commit cherry-pick"
            ) from e
        log.warning(
            "Cherry-pick resolution failed (%s: %s) — force-resolving and escalating to Phase 4b",
            type(e).__name__,
            str(e)[:200],
        )
        state.dossier.add(
            "Cherry-pick resolution failed", f"{type(e).__name__}: {e}", "Phase 2+3a"
        )

        _force_resolve_for_phase_4b(config, state)

        # Resolution failed; the tree below is force-resolved, not resolved.
        # It may only become a success outcome if build/test independently
        # verify it (Phase 4b). Otherwise the final outcome is "unverified".
        state.force_resolved = True
        state.force_resolved_reason = (
            f"resolution failed ({type(e).__name__}: {str(e)[:200]})"
        )

        # Enter 4b only when it has something to drive. With both build and
        # test commands empty the run-and-fix loop has no success criterion:
        # it cannot distinguish a good port from a --theirs-poisoned one, and
        # a marker-less session would fail the whole target after the
        # force-resolved tree is already committed. Let the port stand, but
        # keep it explicitly unverified.
        if _has_build_or_test_commands(config):
            with tracker.phase("Phase 4b — Run-and-fix loop (build-test-fix)"):
                phase_4b_run_and_fix(config, claude_config, state, tracker)
        else:
            log.warning(
                "Phase 4b skipped after force-resolve: build and test "
                "commands are both empty — the force-resolved tree is "
                "UNVERIFIED and will not be reported as success"
            )
            state.dossier.add(
                "Run-and-fix loop skipped — result unverified",
                "Build and test commands are both empty — Phase 4b not "
                "entered after force-resolution; the force-resolved tree "
                "is unverified and must be reviewed by a human",
                "Phase 4b",
            )
        cherry_pick_succeeded = True

    if not cherry_pick_succeeded:
        return state.dossier, tracker

    fix_diff = _compute_fix_diff(config)

    try:
        with tracker.phase("Phase 4 — Verify"):
            if _phase_4_can_reuse(config, state):
                # Phase 4a's _run_build_and_test already recorded these
                # advisories; calling it again only duplicates the log lines.
                _record_verify_gate(config, state, tracker)
                state.dossier.add(
                    "Verification reused",
                    "Phase 4a build and tests passed on this exact tree; "
                    "finalization did not change it, so Phase 4 did not rerun "
                    "the same commands.",
                    "Phase 4",
                )
            else:
                phase_4_verify(config, state)
                _record_verify_gate(config, state, tracker)
    except PipelineEscalation:
        try:
            with tracker.phase("Phase 4a — Build error recovery"):
                phase_4a_build_recovery(config, claude_config, state, tracker, fix_diff)
                state.dossier.add(
                    "Build recovery", "Agent-assisted fix applied", "Phase 4a"
                )

            with tracker.phase("Phase 4 — Verify (post-recovery)"):
                phase_4_verify(config, state)
                _record_verify_gate(config, state, tracker)
        except PipelineEscalation:
            with tracker.phase("Phase 4b — Run-and-fix loop (build-test-fix)"):
                escalated_checks = [
                    command
                    for command in _triage_commands(
                        state.triage_assessment.get("lint_commands")
                    )
                    if _validate_shell_command(command)
                ]
                if config.lint_command and config.lint_command not in escalated_checks:
                    escalated_checks.insert(0, config.lint_command)
                phase_4b_run_and_fix(
                    config,
                    claude_config,
                    state,
                    tracker,
                    extra_verification=escalated_checks,
                )

    phase4_lint = _resolve_lint_command(config, state)
    lint_cmds = [
        c
        for c in _triage_commands(state.triage_assessment.get("lint_commands"))
        if _validate_shell_command(c) and c != phase4_lint
    ]
    verification_cmds = list(lint_cmds)
    if config.auto_discover_tests:
        for c in _triage_commands(state.triage_assessment.get("verification_commands")):
            if _validate_shell_command(c):
                verification_cmds.append(c)

    baseline_failures = {
        e["cmd"]: e["exit_code"]
        for e in state.baseline_verification
        if e["exit_code"] != 0
    }

    if verification_cmds:
        ext_failures = []
        baseline = _worktree_snapshot(config)
        # Discard the verification commands' side effects (pass, fail, or
        # unexpected exception) so they reach neither Phase 4a's
        # agent-commit boundary nor Phase 5.
        with (
            _discarding_verification_dirt(
                config, baseline, state, "Phase 4.1 extended verification"
            ),
            tracker.phase("Phase 4.1 — Extended verification"),
        ):
            for vcmd in verification_cmds:
                log.info("Phase 4.1: running verification command: %s", vcmd)
                try:
                    vresult = subprocess.run(
                        vcmd,
                        shell=True,
                        cwd=config.build_dir,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=config.command_timeout,
                    )
                except subprocess.TimeoutExpired:
                    # A timeout is never treated as a pre-existing failure —
                    # we cannot conclude anything from a command that didn't
                    # finish.
                    log.warning(
                        "Phase 4.1: verification timed out — treating as "
                        "failure: %s",
                        vcmd,
                    )
                    ext_failures.append(
                        {
                            "cmd": vcmd,
                            "output": (f"Timed out after {config.command_timeout}s"),
                        }
                    )
                    state.dossier.add(
                        f"Extended verification timed out: {vcmd}",
                        f"Timed out after {config.command_timeout}s",
                        "Phase 4.1",
                    )
                    continue
                if vresult.returncode == 0:
                    log.info("Phase 4.1: verification passed: %s", vcmd)
                elif vcmd in baseline_failures:
                    log.info(
                        "Phase 4.1: verification failed (pre-existing, " "exit %d): %s",
                        vresult.returncode,
                        vcmd,
                    )
                else:
                    output = (vresult.stdout + "\n" + vresult.stderr)[-3000:]
                    log.warning(
                        "Phase 4.1: verification failed (NEW, exit %d): %s",
                        vresult.returncode,
                        vcmd,
                    )
                    ext_failures.append({"cmd": vcmd, "output": output})
                    state.dossier.add(
                        f"Extended verification failed: {vcmd}",
                        output,
                        "Phase 4.1",
                    )

        if ext_failures:
            ext_failures = _repair_known_formatter_failures(config, ext_failures, state)

        if ext_failures:
            log.info(
                "Phase 4.1: %d verification commands failed — triggering Phase 4a recovery",
                len(ext_failures),
            )
            # Bound before the try: Phase 4a can raise before the post-recovery
            # sweep runs, and the handler below reads this.
            still_failing: list[str] = []
            try:
                with tracker.phase("Phase 4a — Build error recovery (from 4.1)"):
                    phase_4a_build_recovery(
                        config, claude_config, state, tracker, fix_diff
                    )
                    state.dossier.add(
                        "Build recovery (from extended verification)",
                        "Agent-assisted fix applied",
                        "Phase 4a",
                    )

                with tracker.phase("Phase 4.1 — Extended verification (post-recovery)"):
                    still_failing = []
                    # Phase 4a's commit boundary has since reset the dirt
                    # floor; re-baseline before re-running verification.
                    baseline = _worktree_snapshot(config)
                    with _discarding_verification_dirt(
                        config, baseline, state, "Phase 4.1 re-verification"
                    ):
                        for vcmd in verification_cmds:
                            try:
                                vresult = subprocess.run(
                                    vcmd,
                                    shell=True,
                                    cwd=config.build_dir,
                                    capture_output=True,
                                    text=True,
                                    encoding="utf-8",
                                    errors="replace",
                                    timeout=config.command_timeout,
                                )
                            except subprocess.TimeoutExpired:
                                still_failing.append(vcmd)
                                continue
                            if vresult.returncode != 0 and vcmd not in (
                                baseline_failures
                            ):
                                still_failing.append(vcmd)
                    if still_failing:
                        log.warning(
                            "Phase 4.1: %d commands still failing after recovery: %s",
                            len(still_failing),
                            ", ".join(still_failing),
                        )
                        state.dossier.add(
                            "Extended verification still failing after Phase 4a",
                            "\n".join(still_failing),
                            "Phase 4.1 (post-recovery)",
                        )
                        raise PipelineEscalation(
                            f"Extended verification still failing: {', '.join(still_failing)}"
                        )
                    else:
                        log.info(
                            "Phase 4.1: all verification commands pass after recovery"
                        )
            except PipelineEscalation as e:
                log.warning(
                    "Phase 4a recovery failed — escalating to run-and-fix loop: %s", e
                )

                # Hand 4b the commands that got us here. Its own success
                # criteria cover only build and test, so without these it can
                # report success while the failing command is untouched.
                # If 4a raised before the post-recovery sweep, fall back to the
                # first-sweep failures — not every non-baseline command, which
                # would also name checks that passed.
                escalated_cmds = still_failing or [f["cmd"] for f in ext_failures]
                with tracker.phase("Phase 4b — Run-and-fix loop (build-test-fix)"):
                    phase_4b_run_and_fix(
                        config,
                        claude_config,
                        state,
                        tracker,
                        extra_verification=escalated_cmds,
                    )

    with tracker.phase("Phase 4.5 — Semantic equivalence"):
        eq_result = phase_4_5_semantic_equivalence(config, state)
        state.dossier.add("Semantic equivalence", eq_result, "Phase 4.5 range-diff")
        tracker.record_gate("semantic_equivalence", eq_result)

        try:
            squashed = _squashed_backport_range(config, state)
            # Display only, and deliberately not how eq_result was computed:
            # forcing the pairing renders a side-by-side even when the two
            # commits are too dissimilar to pair, which is exactly the case a
            # reviewer most needs to see. The verdict above uses git's default
            # threshold so that "unmatched" stays reachable.
            rd_output = run_range_diff(
                config.repo_path,
                f"{config.source_fix_commit}^..{config.source_fix_commit}",
                squashed or f"{config.frozen_target_sha or config.target_branch}..HEAD",
                creation_factor=999 if squashed else None,
            )
            if rd_output.strip():
                state.dossier.add(
                    "Range-diff (upstream vs backport)",
                    rd_output[:10000]
                    + ("\n[TRUNCATED]" if len(rd_output) > 10000 else ""),
                    f"Phase 4.5 — for reviewer: shows how the backport differs from the "
                    f"original fix. Commit pairing is forced for display, so this renders "
                    f"a diff even when the verdict is 'unmatched' (verdict: {eq_result}).",
                )
        except Exception:
            pass

    state.dossier.trailers = build_trailers(
        phase=state.cherry_pick_path,
        model=claude_config.model,
    )

    log.info("Phase 5 — Dossier ready for human review")
    _restore_protected_refs(config, state)
    if config.frozen_target_sha:
        state.dossier.add(
            "Frozen baseline",
            f"{config.target_branch} @ {config.frozen_target_sha}",
            "recorded at pipeline start, before Phase 0.5 agent shell access",
        )
    # Export against the frozen baseline, not the branch name: if the agent
    # moved the target branch mid-run, "target..HEAD" is an empty range and
    # a perfect backport would ship as a 0-byte patch (observed 2026-10-15).
    patch_bytes = _export_candidate_patch_bytes(config)
    # Written as bytes: the patch has to apply, and a repo carrying non-UTF-8
    # source would otherwise be handed a patch full of replacement characters.
    # The dossier copy is for humans, so a lossy decode is fine there.
    state.dossier.add(
        "Candidate patch", patch_bytes.decode("utf-8", "replace"), "git format-patch"
    )
    os.makedirs(tracker.output_dir, exist_ok=True)
    patch_path = os.path.join(tracker.output_dir, PATCH_FILE)
    with open(patch_path, "wb") as f:
        f.write(patch_bytes)
    log.info("Patch written to %s", patch_path)
    state.dossier.add(
        "Allowlist conformance",
        "\n".join(state.allowed_modules),
        "git diff --name-only",
    )

    with tracker.phase("Phase 5 — Completeness check"):
        outcome, completeness_detail = _backport_completeness(config, state)
        outcome, completeness_detail = _force_resolve_outcome(
            config, state, outcome, completeness_detail
        )
        tracker.record_gate(
            "completeness",
            (
                "complete"
                if outcome == "success"
                else "unverified" if outcome == "unverified" else "partial"
            ),
        )
        if outcome != "success":
            log.warning("Backport outcome is %s: %s", outcome, completeness_detail)
            label = (
                "Unverified force-resolved port"
                if outcome == "unverified"
                else "Partial backport"
            )
            state.dossier.add(label, completeness_detail, "completeness check")
    tracker.set_outcome(outcome)
    return state.dossier, tracker


@dataclass
class TargetResult:
    target_branch: str
    issue_id: str
    outcome: str
    duration_s: float
    cost_usd: float
    dossier_path: str
    tracker_path: str
    error: str = ""
    pre_red_mode: str = ""
    resolution_mode: str = ""
    dossier_human_path: str = ""


def _read_tracker_info(
    target_run_dir: str, issue_id: str
) -> tuple[float, str, dict[str, str]]:
    """Cost, path and recorded modes from the target's tracker JSON."""
    matches = sorted(
        glob.glob(os.path.join(target_run_dir, f"{issue_id}_*.json")),
        key=os.path.getmtime,
        reverse=True,
    )
    modes = {"pre_red_mode": "", "resolution_mode": ""}
    if not matches:
        return 0.0, "", modes
    tracker_path = matches[0]
    try:
        with open(tracker_path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return 0.0, tracker_path, modes
    for phase in data.get("phases", []):
        gates = phase.get("gate_decisions") or {}
        for key in modes:
            if gates.get(key):
                modes[key] = str(gates[key])
    return data.get("total_cost_usd", 0.0), tracker_path, modes


def _write_summary(
    results: list[TargetResult],
    parent_run_dir: str,
    warnings: list[str] | None = None,
) -> None:
    """Write summary.json aggregating all target outcomes."""
    succeeded = sum(1 for r in results if r.outcome == "success")
    summary: dict = {
        "total_targets": len(results),
        "succeeded": succeeded,
        "failed": len(results) - succeeded,
        "total_duration_s": round(sum(r.duration_s for r in results), 1),
        "total_cost_usd": round(sum(r.cost_usd for r in results), 4),
        "targets": [asdict(r) for r in results],
    }
    if warnings:
        summary["warnings"] = warnings
    path = os.path.join(parent_run_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Summary written to %s", path)


def run_targets(
    targets: list[TargetSpec],
    base_config: BugFixConfig,
    claude_config: ClaudeConfig,
    source_path: str,
    workdir: str,
    parent_run_dir: str,
    build_subdir: str,
    run_warnings: list[str] | None = None,
) -> list[TargetResult]:
    """Execute the pipeline serially for each target branch.

    A failure on one target does not prevent subsequent targets from running.

    Callers must ensure target branch uniqueness after sanitization — enforced
    by ``parse_targets`` upstream, not defensively here.
    """
    os.makedirs(workdir, exist_ok=True)
    run_warnings = [] if run_warnings is None else run_warnings
    results: list[TargetResult] = []

    for i, spec in enumerate(targets, 1):
        # --- Per-target config ---
        target_config = replace(
            base_config,
            target_branch=spec.branch,
            # or: empty issue_id/bug_description is meaningless, fall through to base
            issue_id=spec.issue_id or base_config.issue_id,
            bug_description=spec.bug_description or base_config.bug_description,
            # is not None: build_command="" means "skip build", not "inherit"
            build_command=(
                spec.build_command
                if spec.build_command is not None
                else base_config.build_command
            ),
            test_command=(
                spec.test_command
                if spec.test_command is not None
                else base_config.test_command
            ),
            lint_command=(
                spec.lint_command
                if spec.lint_command is not None
                else base_config.lint_command
            ),
        )
        sanitized = _sanitize_ref(spec.branch)
        target_run_dir = os.path.join(parent_run_dir, sanitized)
        os.makedirs(target_run_dir, exist_ok=True)

        log.info(
            "=== Target %d/%d: %s (issue_id=%s) ===",
            i,
            len(targets),
            spec.branch,
            target_config.issue_id,
        )

        target_start = time.time()
        worktree_created = False
        worktree_path = os.path.join(workdir, f"{target_config.issue_id}_{sanitized}")

        try:
            target_log_file = open(  # noqa: SIM115 (tee target, closed in finally)
                os.path.join(target_run_dir, "run_log.txt"), "w", encoding="utf-8"
            )
        except OSError as e:
            log.warning("Target %s: cannot open run log: %s", spec.branch, e)
            results.append(
                TargetResult(
                    target_branch=spec.branch,
                    issue_id=target_config.issue_id,
                    outcome="error",
                    duration_s=round(time.time() - target_start, 1),
                    cost_usd=0.0,
                    dossier_path="",
                    tracker_path="",
                    error=f"cannot open run log: {e}",
                )
            )
            continue

        saved_stdout = sys.stdout
        sys.stdout = Tee(saved_stdout, target_log_file)

        outcome = "error"
        error_msg = ""
        dossier_path = ""
        human_dossier_path = ""
        run_tracker = None

        try:
            # --- Worktree setup ---
            print(f"Creating worktree at {worktree_path} on {spec.branch}...")
            try:
                create_fresh_worktree(source_path, worktree_path, spec.branch)
            except RuntimeError as e:
                print(f"ERROR: {e}")
                log.warning("Target %s: worktree creation failed: %s", spec.branch, e)
                results.append(
                    TargetResult(
                        target_branch=spec.branch,
                        issue_id=target_config.issue_id,
                        outcome="worktree_error",
                        duration_s=round(time.time() - target_start, 1),
                        cost_usd=0.0,
                        dossier_path="",
                        tracker_path="",
                        error=str(e),
                    )
                )
                continue
            worktree_created = True
            target_config.repo_path = worktree_path
            # Repoint build_dir at the worktree: every path the pipeline
            # derives from it (verification cwd, build-output guard) must
            # describe the checkout that is actually being built.
            target_config.build_dir = os.path.join(worktree_path, build_subdir)
            print("Worktree created successfully")

            # --- Pipeline ---
            try:
                dossier, run_tracker = run_pipeline(
                    target_config, claude_config, output_dir=target_run_dir
                )
                # The tracker may have downgraded a clean finish (e.g. to
                # partial_success for an incomplete non-bugfix port).
                outcome = (
                    run_tracker.outcome
                    if run_tracker.outcome != "in_progress"
                    else "success"
                )
            except PipelineStop as e:
                dossier = None
                outcome = "pipeline_stop"
                error_msg = str(e)
                print(f"PIPELINE STOP: {e}")
            except PipelineEscalation as e:
                dossier = None
                outcome = "pipeline_escalation"
                error_msg = str(e)
                print(f"PIPELINE ESCALATION: {e}")
            except Exception as e:
                dossier = None
                outcome = "error"
                error_msg = f"{type(e).__name__}: {e}"
                print(f"PIPELINE ERROR: {error_msg}")

            # --- Dossier write (separate from outcome) ---
            if dossier is not None:
                try:
                    dossier_text = format_dossier(dossier)
                    dp = os.path.join(target_run_dir, DOSSIER_FILE)
                    with open(dp, "w", encoding="utf-8") as f:
                        f.write(dossier_text)
                    dossier_path = os.path.join(sanitized, DOSSIER_FILE)
                    candidate_patch = (
                        PATCH_FILE
                        if os.path.exists(os.path.join(target_run_dir, PATCH_FILE))
                        else ""
                    )
                    human_text = format_dossier_human(
                        dossier,
                        outcome=outcome,
                        gates=_tracker_gates(run_tracker),
                        dossier_name=DOSSIER_FILE,
                        candidate_patch=candidate_patch,
                    )
                    hp = os.path.join(target_run_dir, DOSSIER_HUMAN_FILE)
                    with open(hp, "w", encoding="utf-8") as f:
                        f.write(human_text)
                    human_dossier_path = os.path.join(sanitized, DOSSIER_HUMAN_FILE)
                    print(f"Dossier written to {dp}")
                    print(f"Human dossier written to {hp}")
                except Exception as e:
                    log.warning("Failed to write dossier: %s", e)

            # --- Cost and mode retrieval (unified, both paths) ---
            cost_usd, tracker_json, modes = _read_tracker_info(
                target_run_dir, target_config.issue_id
            )
            tracker_rel = (
                os.path.join(sanitized, os.path.basename(tracker_json))
                if tracker_json
                else ""
            )

            if not dossier_path:
                dp = os.path.join(target_run_dir, DOSSIER_FILE)
                if os.path.exists(dp):
                    dossier_path = os.path.join(sanitized, DOSSIER_FILE)

            duration = round(time.time() - target_start, 1)
            pre_red_mode = modes["pre_red_mode"] or (
                "legacy" if not target_config.fused_pre_red else ""
            )
            # No gate means no fused session ran (e.g. a clean cherry-pick);
            # do not label that as fused.
            resolution_mode = modes["resolution_mode"] or (
                "legacy" if not target_config.fused_resolution else ""
            )
            results.append(
                TargetResult(
                    target_branch=spec.branch,
                    issue_id=target_config.issue_id,
                    outcome=outcome,
                    duration_s=duration,
                    cost_usd=cost_usd,
                    dossier_path=dossier_path,
                    dossier_human_path=human_dossier_path,
                    tracker_path=tracker_rel,
                    error=error_msg,
                    pre_red_mode=pre_red_mode,
                    resolution_mode=resolution_mode,
                )
            )
            evidence = []
            if resolution_mode == "fused":
                evidence.append("fused resolution, self-reviewed")
            elif resolution_mode == "fused_fallback":
                evidence.append("fused fallback → per-chunk resolver")
            if pre_red_mode == "fused":
                evidence.append("fused pre-RED")
            elif pre_red_mode == "fused_fallback":
                evidence.append("fused pre-RED fallback")
            suffix = f" ({', '.join(evidence)})" if evidence else ""
            print(
                f"FINISHED target {spec.branch}: outcome={outcome}{suffix}, "
                f"duration={duration}s, cost=${cost_usd:.4f}"
            )

            # Preserve partial and unverified backports too — an incomplete or
            # unverified port is exactly what a human needs to inspect and
            # finish.
            if (
                outcome in ("success", "partial_success", "unverified")
                and worktree_created
            ):
                try:
                    head_sha = git_rev_parse(worktree_path, "HEAD")
                    slug = _sanitize_branch_slug(
                        target_config.issue_id
                        or f"{target_config.source_fix_commit[:12]}-to-{sanitized}"
                    )
                    branch_name = f"amalgamator/{slug}"
                    if len(targets) > 1:
                        branch_name += f"/{sanitized}"
                    result = subprocess.run(
                        ["git", "branch", "-f", branch_name, head_sha],
                        cwd=source_path,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    if result.returncode == 0:
                        log.info("Commits preserved on branch %s", branch_name)
                    else:
                        log.warning("git branch failed: %s", result.stderr.strip())
                except Exception as e:
                    log.warning("Failed to create branch: %s", e)

        finally:
            sys.stdout = saved_stdout
            target_log_file.close()
            if worktree_created:
                restored = _restore_target_baseline(
                    source_path,
                    worktree_path,
                    spec.branch,
                    target_config.frozen_target_sha,
                )
                if restored:
                    run_warnings.append(
                        f"{spec.branch}: target branch not confirmed at the "
                        f"frozen baseline — {restored}"
                    )
                cleanup_worktree(source_path, worktree_path)

    _write_summary(results, parent_run_dir, warnings=run_warnings)

    log.info("=== Multi-target summary ===")
    for r in results:
        status = "OK" if r.outcome == "success" else f"FAILED ({r.outcome})"
        log.info(
            "  %s [%s]: %s  (%.1fs, $%.4f)",
            r.issue_id,
            r.target_branch,
            status,
            r.duration_s,
            r.cost_usd,
        )

    return results


def main(argv=None) -> int:
    import argparse

    from common.model_registry import RegistryError

    parser = argparse.ArgumentParser(
        description="Port a bug fix using a pipeline configuration."
    )
    parser.add_argument("config", help="Pipeline YAML/JSON configuration")
    parser.add_argument(
        "--models", metavar="PATH", help="Explicit model registry (overrides discovery)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        targets, base_config, claude_config, workdir, source_path = (
            load_multi_target_config(
                args.config,
                models_path=args.models,
            )
        )
    except (ConfigError, RegistryError, OSError) as e:
        parser.error(str(e))

    yaml_basename = os.path.splitext(os.path.basename(args.config))[0]
    run_timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    parent_run_dir = os.path.join("runs", f"{yaml_basename}_{run_timestamp}")
    os.makedirs(parent_run_dir, exist_ok=True)

    log_path = os.path.join(parent_run_dir, "run_log.txt")
    log_file = open(  # noqa: SIM115 (tee target, closed at end of main)
        log_path, "w", encoding="utf-8"
    )
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_file)

    try:
        print(f"Run directory: {parent_run_dir}")
        print("Fetching latest refs from origin...")
        fetch_result = subprocess.run(
            ["git", "fetch", "--all", "--quiet"],
            cwd=source_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        fetch_warning = ""
        if fetch_result.returncode != 0:
            fetch_warning = (
                f"git fetch --all failed (exit {fetch_result.returncode}): "
                f"{(fetch_result.stderr or '').strip()[:500]}"
            )
            log.warning(fetch_warning)
            print(f"WARNING: {fetch_warning} — continuing with local refs")
        build_subdir = os.path.relpath(base_config.build_dir, base_config.repo_path)
        run_warnings = [fetch_warning] if fetch_warning else []

        if base_config.fix_patch:
            print(f"Phase -1: ingesting patch {base_config.fix_patch}...")
            ingest_result = ingest_patch(
                source_path,
                base_config.fix_patch,
                base_config.source_branch,
                base_config.issue_id,
                base_config.bug_description,
                workdir,
            )
            base_config.source_fix_commit = ingest_result.synthetic_commit
            print(
                f"Patch ingested as {ingest_result.synthetic_commit[:12]} "
                f"(method={ingest_result.method}, base={ingest_result.base_sha[:12]})"
            )
            ingest_path = os.path.join(parent_run_dir, "ingest.json")
            with open(ingest_path, "w") as f:
                json.dump(
                    {
                        "synthetic_commit": ingest_result.synthetic_commit,
                        "base_ref": ingest_result.base_ref,
                        "base_sha": ingest_result.base_sha,
                        "method": ingest_result.method,
                        "patch_sha256": ingest_result.patch_sha256,
                        "patch_path": base_config.fix_patch,
                        "warnings": ingest_result.warnings,
                        "timestamp": datetime.now(UTC).isoformat(),
                    },
                    f,
                    indent=2,
                )
            run_warnings.extend(ingest_result.warnings)

        results = run_targets(
            targets,
            base_config,
            claude_config,
            source_path,
            workdir,
            parent_run_dir,
            build_subdir,
            run_warnings=run_warnings,
        )
    except IngestError as e:
        print(f"INGEST ERROR: {e}")
        return 1
    finally:
        sys.stdout = original_stdout
        log_file.close()

    return 0 if all(r.outcome == "success" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
