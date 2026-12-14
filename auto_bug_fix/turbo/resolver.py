# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Small, validated per-hunk resolution for the turbo path.

A resolver receives one conflict's preserved code and incoming patch, asks a
model for the final patched code, and validates that the response kept the
surrounding context byte-for-byte.  Invalid responses never reach the working
tree; they return a failed :class:`HunkResolution` for the caller to escalate.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from auto_bug_fix.turbo.conflict import (
    Conflict,
    ResolutionCheck,
    apply_resolutions,
    normalize_resolution,
)

PATCH_START = "<|patch|>"
PATCH_END = "<|/patch|>"
CODE_START = "<|code|>"
CODE_END = "<|/code|>"
RESULT_START = "<|patched_code|>"
RESULT_END = "<|/patched_code|>"

TURBO_OUTPUT_MIN_TOKENS = 8192
TURBO_OUTPUT_MAX_TOKENS = 32768

CompleteFn = Callable[[str], str]


def output_token_cap(prompt: str) -> int:
    """Return a size-aware output cap for one turbo conflict replacement.

    A fixed 8K cap can truncate a large conflict block and force a fallback.
    The replacement is at most the size of the disputed code, so a quarter of
    the prompt bytes is a conservative token estimate.  The floor keeps small
    conflicts at the old budget; the ceiling matches the model profile.
    """

    return min(
        TURBO_OUTPUT_MAX_TOKENS,
        max(TURBO_OUTPUT_MIN_TOKENS, len(prompt) // 4),
    )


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
            f"\nKeep the first {head} line(s) of CODE and the last {tail} "
            "line(s) of CODE exactly the same, including empty lines."
        )
    if head:
        return (
            f"\nKeep the first {head} line(s) of CODE exactly the same, "
            "including empty lines."
        )
    if tail:
        return (
            f"\nKeep the last {tail} line(s) of CODE exactly the same, "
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

    The block may be surrounded by prose; a sentence that merely repeats the
    marker names is not a second result.  When several blocks are present, the
    longest one wins, but a second block of comparable size is ambiguous and
    rejected.  The text between the result markers is kept exactly as
    returned, apart from one leading newline.
    """

    matches = list(_RESULT_RE.finditer(response))
    if not matches:
        raise ResolutionParseError(f"expected one {RESULT_START} block, found 0")
    bodies = [match.group("body") for match in matches]
    if len(bodies) > 1:
        ordered = sorted(bodies, key=len, reverse=True)
        if len(ordered[1].strip()) * 2 > len(ordered[0].strip()):
            raise ResolutionParseError(
                f"expected one {RESULT_START} block, found {len(matches)} "
                "comparable blocks"
            )
        body = ordered[0]
    else:
        body = bodies[0]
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
    resolved = normalize_resolution(conflict, resolved)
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

    return [resolve_conflict(conflict, complete, model=model) for conflict in conflicts]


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
    mapping = {item.conflict.start_line: item.resolved for item in resolutions}
    conflicts = [item.conflict for item in resolutions]
    return apply_resolutions(text, conflicts, mapping)
