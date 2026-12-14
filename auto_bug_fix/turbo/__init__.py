# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Turbo, deterministic-first conflict resolution helpers.

The package is deliberately independent from the full pipeline: it parses
``diff3`` conflicts into structured hunks, relocates drifted hunks, and can
resolve the remaining local conflicts with small, validated model calls.
"""

from auto_bug_fix.turbo.conflict import (
    Conflict,
    ConflictParseError,
    ResolutionCheck,
    apply_resolutions,
    check_resolution,
    contains_conflict_markers,
    normalize_resolution,
    parse_conflicts,
)
from auto_bug_fix.turbo.locator import (
    LocateResult,
    PatchHunk,
    PatchParseError,
    locate_and_apply,
    parse_patch,
)
from auto_bug_fix.turbo.resolver import (
    HunkResolution,
    ResolutionApplyError,
    ResolutionParseError,
    apply_resolution_batch,
    build_prompt,
    extract_resolution,
    output_token_cap,
    resolve_conflict,
    resolve_conflicts,
)
from auto_bug_fix.turbo.runner import (
    FileOutcome,
    TurboRun,
    resolve_after_pick,
    resolve_repository,
    unmerged_paths,
)

__all__ = [
    "Conflict",
    "ConflictParseError",
    "FileOutcome",
    "HunkResolution",
    "LocateResult",
    "PatchHunk",
    "PatchParseError",
    "ResolutionApplyError",
    "ResolutionCheck",
    "ResolutionParseError",
    "TurboRun",
    "apply_resolution_batch",
    "apply_resolutions",
    "build_prompt",
    "check_resolution",
    "contains_conflict_markers",
    "extract_resolution",
    "locate_and_apply",
    "normalize_resolution",
    "output_token_cap",
    "parse_conflicts",
    "parse_patch",
    "resolve_after_pick",
    "resolve_conflict",
    "resolve_conflicts",
    "resolve_repository",
    "unmerged_paths",
]
