# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Named behaviour profiles for the git-first backport pipeline.

A profile is a preset for the ``advanced:`` knobs that control mechanisms and
session budgets. Explicit ``advanced:`` keys always override the preset, so an
experiment can start from a named profile and change one value.

Both profiles reproduce RED, run the build and test commands, and verify the
result. They differ in how much independent review and retry headroom a run
buys: ``quick`` skips the blind review for small conflict sets and retries
less; ``full`` reviews every resolution, allows more resolution retries and
gives the run-and-fix loop a longer budget.
"""

from __future__ import annotations

from typing import Any

PROFILE_VERSION = 1
PROFILE_NAMES = ("quick", "full")

# Keys here are read by ``config_loader.parse_bug_fix_config`` with the same
# names they have under ``advanced:``.
PROFILES: dict[str, dict[str, Any]] = {
    "quick": {
        # Mechanisms. The deterministic pre-RED lane and fused sessions are
        # correctness-neutral: RED is still reproduced and Phase 1 validates
        # it, so they are shared by both profiles.
        "fused_pre_red": True,
        "fused_resolution": True,
        "fused_compact_prompts": True,
        "pre_red_fast_tests": True,
        "wall_optimizations": True,
        "mechanical_resolution": True,
        "snapback": True,
        "evidence_checks": True,
        "post_resolution_check": True,
        "blind_review": True,
        # Quality trade-off: review only when the conflict set is large —
        # many files, or one file carrying a substantial adaptation.
        "review_min_conflicts": 5,
        "review_min_resolved_hunks": 25,
        "cache_test_results": False,
        # Fewer retries; tight session budgets.
        "max_build_test_retries": 3,
        "max_resolution_retries": 1,
        "pre_red_attempts": 2,
        "pre_red_wall_minutes": 25,
        "triage_wall_minutes": 25,
        "triage_max_iterations": 80,
        "resolution_wall_minutes": 90,
        "review_wall_minutes": 20,
        "phase_4b_wall_minutes": 90,
        "aux_wall_minutes": 25,
        "phase_4b_max_iterations": 450,
        "phase_4b_wrapup_at": 400,
        "resolution_effort": "",
    },
    "full": {
        # Same mechanisms as quick.
        "fused_pre_red": True,
        "fused_resolution": True,
        "fused_compact_prompts": True,
        "pre_red_fast_tests": True,
        "wall_optimizations": True,
        "mechanical_resolution": True,
        "snapback": True,
        "evidence_checks": True,
        "post_resolution_check": True,
        "blind_review": True,
        # Quality first: always review every resolution.
        "review_min_conflicts": 0,
        "cache_test_results": False,
        # More retries and looser session budgets.
        "max_build_test_retries": 3,
        "max_resolution_retries": 3,
        "pre_red_attempts": 2,
        "pre_red_wall_minutes": 30,
        "triage_wall_minutes": 30,
        "triage_max_iterations": 100,
        "resolution_wall_minutes": 120,
        "review_wall_minutes": 30,
        "phase_4b_wall_minutes": 120,
        "aux_wall_minutes": 30,
        "phase_4b_max_iterations": 600,
        "phase_4b_wrapup_at": 540,
        "resolution_effort": "",
    },
}


class ProfileError(ValueError):
    """An ``advanced.profile`` value that names no supported preset."""


def parse_profile(value: Any) -> tuple[str, int]:
    """Return ``(name, version)`` for ``profile``; ``("", 0)`` when unset.

    Accepted forms are ``quick``, ``full`` and the versioned synonyms
    ``quick/1`` and ``full/1``. The version is part of the resolved
    configuration so a run record explains which preset values it used.
    """
    if value is None:
        return "", 0
    if not isinstance(value, str):
        raise ProfileError(
            "advanced.profile must be " + ", ".join(PROFILE_NAMES) + f" (got {value!r})"
        )
    raw = value.strip()
    if not raw:
        return "", 0

    name, sep, version_text = raw.partition("/")
    if name not in PROFILES:
        raise ProfileError(
            f"advanced.profile must be one of {', '.join(PROFILE_NAMES)} "
            f"(got {value!r})"
        )
    version = PROFILE_VERSION
    if sep:
        if not version_text.isdigit():
            raise ProfileError(
                f"advanced.profile version must be a number (got {value!r})"
            )
        version = int(version_text)
    if version != PROFILE_VERSION:
        raise ProfileError(
            f"advanced.profile version {version} is not supported; "
            f"supported version: {PROFILE_VERSION}"
        )
    return name, version


def apply_profile(advanced: dict[str, Any]) -> tuple[str, int, dict[str, Any]]:
    """Resolve ``advanced.profile`` into effective ``advanced`` settings.

    Explicit keys win over the preset, so ``profile: quick`` plus
    ``review_min_conflicts: 0`` means "quick, but review every resolution".
    """
    name, version = parse_profile(advanced.get("profile"))
    if not name:
        return "", 0, advanced
    resolved = dict(PROFILES[name])
    resolved.update(advanced)
    return name, version, resolved
