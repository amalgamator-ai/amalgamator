# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Small, validated per-hunk resolution for the super-fast path.

A resolver receives one conflict's preserved code and incoming patch, asks a
model for the final patched code, and validates that the response kept the
surrounding context byte-for-byte.  Invalid responses never reach the working
tree; they return a failed :class:`HunkResolution` for the caller to escalate.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from auto_bug_fix.super_fast.conflict import (
    Conflict,
    ResolutionCheck,
    apply_resolutions,
)

PATCH_START = "<|patch|>"
PATCH_END = "<|/patch|>"
CODE_START = "<|code|>"
CODE_END = "<|/code|>"
RESULT_START = "<|patched_code|>"
RESULT_END = "<|/patched_code|>"

CompleteFn = Callable[[str], str]

_RESULT_RE = re.compile(
    re.escape(RESULT_START) + r"(?P<body>.*?)" + re.escape(RESULT_END),
    re.DOTALL,
)


class ResolutionParseError(ValueError):
    """Raised when a model response does not follow the result contract."""


class ResolutionApplyError(ValueError):
    """Raised when not every conflict has a valid resolution to apply."""


@dataclass(frozen=True)
class HunkResolution:
    """One conflict's proposed replacement plus its validation result."""

    conflict: Conflict
    resolved: str
    raw_response: str
    model: str
    check: ResolutionCheck
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and self.check.ok


def _ensure_newline(text: str) -> str:
    return text if text.endswith("\n") else text + "\n"


def _context_instruction(conflict: Conflict) -> str:
    head = len(conflict.head_context.splitlines())
    tail = len(conflict.tail_context.splitlines())
    if head and tail:
        return (
            f"\nRewrite the {head} line(s) before {CODE_START} and the "
            f"{tail} line(s) after {CODE_END} exactly the same, including "
            "empty lines."
        )
    if head:
        return (
            f"\nRewrite the {head} line(s) before {CODE_START} exactly the "
            "same, including empty lines."
        )
    if tail:
        return (
            f"\nRewrite the {tail} line(s) after {CODE_END} exactly the same, "
            "including empty lines."
        )
    return ""


def build_prompt(conflict: Conflict) -> str:
    """Build the strict apply-patch-to-code instruction for one conflict."""

    patch = _ensure_newline(conflict.patch)
    code = _ensure_newline(conflict.code)
    return (
        "Apply the PATCH to the CODE and return the final patched code.\n\n"
        f"PATCH:\n{PATCH_START}\n{patch}{PATCH_END}\n\n"
        f"CODE:\n{CODE_START}\n{code}{CODE_END}\n\n"
        f"Return only the final PATCHED CODE between {RESULT_START} and "
        f"{RESULT_END}. Do not return a patch, a diff, or an explanation."
        f"{_context_instruction(conflict)}\n"
    )


def extract_resolution(response: str) -> str:
    """Extract the patched code from a response.

    Exactly one result block is required.  The block may be surrounded by
    prose or a markdown fence; the text between the result markers is kept
    exactly as returned, apart from one leading newline.
    """

    matches = list(_RESULT_RE.finditer(response))
    if len(matches) != 1:
        raise ResolutionParseError(
            f"expected exactly one {RESULT_START} block, found {len(matches)}"
        )
    body = matches[0].group("body")
    if body.startswith("\r\n"):
        body = body[2:]
    elif body.startswith("\n"):
        body = body[1:]
    if not body.strip():
        raise ResolutionParseError("resolution block is empty")
    return _ensure_newline(body)


def resolve_conflict(
    conflict: Conflict,
    complete: CompleteFn,
    *,
    model: str = "",
) -> HunkResolution:
    """Resolve one conflict and validate the response."""

    prompt = build_prompt(conflict)
    try:
        raw = complete(prompt)
    except Exception as exc:  # noqa: BLE001 - surfaced as a failed resolution
        return HunkResolution(
            conflict=conflict,
            resolved="",
            raw_response="",
            model=model,
            check=ResolutionCheck(False, f"model call failed: {exc}"),
            error=str(exc),
        )
    try:
        resolved = extract_resolution(raw)
    except ResolutionParseError as exc:
        return HunkResolution(
            conflict=conflict,
            resolved="",
            raw_response=raw,
            model=model,
            check=ResolutionCheck(False, str(exc)),
            error=str(exc),
        )
    check = conflict.check_resolution(resolved)
    return HunkResolution(
        conflict=conflict,
        resolved=resolved,
        raw_response=raw,
        model=model,
        check=check,
        error="" if check.ok else check.reason,
    )


def resolve_conflicts(
    conflicts: Sequence[Conflict],
    complete: CompleteFn,
    *,
    model: str = "",
) -> list[HunkResolution]:
    """Resolve every conflict independently; failures are not raised."""

    return [
        resolve_conflict(conflict, complete, model=model) for conflict in conflicts
    ]


def apply_resolution_batch(
    text: str,
    resolutions: Sequence[HunkResolution],
) -> str:
    """Apply a complete, all-valid resolution batch to *text*.

    A partial batch is rejected: writing some conflicts while leaving others
    unresolved produces a tree that is neither conflicted nor resolved.
    """

    failed = [item for item in resolutions if not item.ok]
    if failed:
        details = "; ".join(
            f"{item.conflict.path}:{item.conflict.start_line}: "
            f"{item.error or item.check.reason}"
            for item in failed
        )
        raise ResolutionApplyError(f"cannot apply failed resolutions: {details}")
    mapping = {
        item.conflict.start_line: item.resolved for item in resolutions
    }
    conflicts = [item.conflict for item in resolutions]
    return apply_resolutions(text, conflicts, mapping)
