# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Named behaviour profiles (``advanced.profile``) for the backport pipeline.

Both profiles reproduce RED, run build/test and verify the result; they differ
in review depth, retries and session budgets. Explicit ``advanced:`` keys
override the preset.
"""

from __future__ import annotations

from typing import Any

# Bump when any preset value changes, so a recorded profile/version pair
# keeps explaining the numbers a run used.
PROFILE_VERSION = 1
PROFILE_NAMES = ("quick", "full")

# Shared mechanisms: the deterministic pre-RED lane and fused sessions are
# correctness-neutral (RED is still reproduced and validated), so both
# profiles use them.
_COMMON: dict[str, Any] = {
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
    "max_build_test_retries": 3,
    "pre_red_attempts": 2,
    "resolution_effort": "",
}

PROFILES: dict[str, dict[str, Any]] = {
    # quick: tight budgets, one resolution retry, review only above
    # 5 conflicted files or 25 resolved hunks.
    "quick": {
        **_COMMON,
        "review_min_conflicts": 5,
        "review_min_resolved_hunks": 25,
        "max_resolution_retries": 1,
        "pre_red_wall_minutes": 25,
        "triage_wall_minutes": 25,
        "triage_max_iterations": 80,
        "resolution_wall_minutes": 90,
        "review_wall_minutes": 20,
        "phase_4b_wall_minutes": 90,
        "aux_wall_minutes": 25,
        "phase_4b_max_iterations": 450,
        "phase_4b_wrapup_at": 400,
    },
    # full: quality first — review every resolution, three retries,
    # looser budgets, and the deterministic pre-RED lane restricted to
    # verbatim ports (byte-identical production paths only).
    "full": {
        **_COMMON,
        "pre_red_fast_tests": False,
        "review_min_conflicts": 0,
        "review_min_resolved_hunks": 0,
        "max_resolution_retries": 3,
        "pre_red_wall_minutes": 30,
        "triage_wall_minutes": 30,
        "triage_max_iterations": 100,
        "resolution_wall_minutes": 120,
        "review_wall_minutes": 30,
        "phase_4b_wall_minutes": 120,
        "aux_wall_minutes": 30,
        "phase_4b_max_iterations": 600,
        "phase_4b_wrapup_at": 540,
    },
}


class ProfileError(ValueError):
    """An ``advanced.profile`` value that names no supported preset."""


def parse_profile(value: Any) -> tuple[str, int]:
    """Return ``(name, version)`` for ``profile``; ``("", 0)`` when unset."""
    if value is None:
        return "", 0
    if not isinstance(value, str):
        raise ProfileError(
            f"advanced.profile must be {', '.join(PROFILE_NAMES)} (got {value!r})"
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
    """Resolve ``advanced.profile`` into effective settings; explicit keys win."""
    name, version = parse_profile(advanced.get("profile"))
    if not name:
        return "", 0, advanced
    resolved = dict(PROFILES[name])
    resolved.update(advanced)
    return name, version, resolved
