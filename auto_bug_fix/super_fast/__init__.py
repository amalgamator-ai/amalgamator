# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fast, deterministic-first conflict resolution helpers.

The package is deliberately independent from the full pipeline: it parses
``diff3`` conflicts into structured hunks, relocates drifted hunks, and can
resolve the remaining local conflicts with small, validated model calls.
"""

from auto_bug_fix.super_fast.conflict import (
    Conflict,
    ConflictParseError,
    ResolutionCheck,
    apply_resolutions,
    check_resolution,
    parse_conflicts,
)
from auto_bug_fix.super_fast.locator import (
    LocateResult,
    PatchHunk,
    PatchParseError,
    locate_and_apply,
    parse_patch,
)
from auto_bug_fix.super_fast.resolver import (
    HunkResolution,
    ResolutionApplyError,
    ResolutionParseError,
    apply_resolution_batch,
    build_prompt,
    extract_resolution,
    resolve_conflict,
    resolve_conflicts,
)

__all__ = [
    "Conflict",
    "ConflictParseError",
    "HunkResolution",
    "LocateResult",
    "PatchHunk",
    "PatchParseError",
    "ResolutionApplyError",
    "ResolutionCheck",
    "ResolutionParseError",
    "apply_resolution_batch",
    "apply_resolutions",
    "build_prompt",
    "check_resolution",
    "extract_resolution",
    "locate_and_apply",
    "parse_conflicts",
    "parse_patch",
    "resolve_conflict",
    "resolve_conflicts",
]
