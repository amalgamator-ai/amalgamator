# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Locate and apply a unified patch when its context has moved.

The turbo resolver starts from Git's conflict state, but a patch's context can
be displaced by unrelated changes on the target branch.  This module finds the
one exact, byte-for-byte location of each hunk and splices only the lines the
patch changes.  Target lines the fix does not touch are copied from the target
text, never from the incoming side.

The rung is deliberately conservative: a hunk whose context is not an exact
match is reported instead of guessed.  A fuzzy match could silently overwrite a
target-branch hardening (for example ``strnlen`` -> ``strlen``) merely because
the surrounding lines are similar, so no fuzzy matching is used.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

_HUNK_RE = re.compile(
    r"^@@ -(?P<base_start>\d+)(?:,(?P<base_len>\d+))? "
    r"\+(?P<remote_start>\d+)(?:,(?P<remote_len>\d+))? @@"
)


class PatchParseError(ValueError):
    """Raised when a unified patch cannot be parsed."""


@dataclass(frozen=True)
class PatchHunk:
    """One unified-diff hunk."""

    header: str
    base_start: int
    base_len: int
    remote_start: int
    remote_len: int
    body: tuple[str, ...]

    @property
    def base_lines(self) -> list[str]:
        """Lines removed from or preserved in the base side."""

        return [
            line[1:] for line in self.body if line[:1] in (" ", "-") and line[:1] != ""
        ]

    @property
    def remote_lines(self) -> list[str]:
        """Lines preserved in or added to the incoming side."""

        return [
            line[1:] for line in self.body if line[:1] in (" ", "+") and line[:1] != ""
        ]


@dataclass(frozen=True)
class LocatedHunk:
    """A hunk matched at a zero-based line index in the target text."""

    hunk: PatchHunk
    start: int
    score: float
    ambiguous: bool


@dataclass(frozen=True)
class LocateResult:
    """Outcome of locating and applying a patch to a target text."""

    applied: bool
    text: str
    matches: tuple[LocatedHunk, ...] = ()
    reason: str = ""


def _parse_header(line: str) -> tuple[int, int, int, int] | None:
    match = _HUNK_RE.match(line)
    if not match:
        return None
    return (
        int(match.group("base_start")),
        int(match.group("base_len") or "1"),
        int(match.group("remote_start")),
        int(match.group("remote_len") or "1"),
    )


def parse_patch(patch: str) -> list[PatchHunk]:
    """Parse a unified diff into validated hunks.

    File headers and ``\\ No newline at end of file`` markers are ignored.
    """

    hunks: list[PatchHunk] = []
    header = ""
    base_start = base_len = remote_start = remote_len = 0
    body: list[str] = []

    def finish() -> None:
        nonlocal header, body
        if not header:
            return
        hunk = PatchHunk(
            header=header,
            base_start=base_start,
            base_len=base_len,
            remote_start=remote_start,
            remote_len=remote_len,
            body=tuple(body),
        )
        _validate_hunk(hunk)
        hunks.append(hunk)
        body = []

    for line in patch.splitlines(keepends=True):
        parsed = _parse_header(line)
        if parsed is not None:
            finish()
            base_start, base_len, remote_start, remote_len = parsed
            header = line.rstrip("\r\n")
            continue
        if not header:
            continue
        if line.startswith("\\ No newline at end of file"):
            continue
        if line[:1] in (" ", "+", "-"):
            body.append(line)
            continue
        # A new file header or unrelated text ends the current hunk.
        finish()
        header = ""
    finish()

    if not hunks:
        raise PatchParseError("patch contains no hunks")
    return hunks


def _validate_hunk(hunk: PatchHunk) -> None:
    base_count = sum(1 for line in hunk.body if line[:1] in (" ", "-"))
    remote_count = sum(1 for line in hunk.body if line[:1] in (" ", "+"))
    if base_count != hunk.base_len:
        raise PatchParseError(
            f"hunk base count mismatch: expected {hunk.base_len}, got {base_count}"
        )
    if remote_count != hunk.remote_len:
        raise PatchParseError(
            "hunk remote count mismatch: "
            f"expected {hunk.remote_len}, got {remote_count}"
        )


def _exact_window(target_lines: list[str], hunk: PatchHunk) -> tuple[int, bool, str]:
    """Find the one exact occurrence of the hunk's base window.

    Returns ``(start, ambiguous, reason)``.  A hunk with no base context has
    no anchor and is rejected rather than inserted at a guessed position.
    """

    if hunk.base_len == 0:
        return 0, False, "hunk has no base context to anchor relocation"
    if hunk.base_len > len(target_lines):
        return 0, False, "hunk base context is longer than the target text"

    base = hunk.base_lines
    starts = [
        start
        for start in range(len(target_lines) - hunk.base_len + 1)
        if target_lines[start : start + hunk.base_len] == base
    ]
    if not starts:
        return 0, False, "no exact context match"
    if len(starts) > 1:
        return 0, True, "ambiguous exact context"
    return starts[0], False, ""


def _apply_hunk(target_lines: list[str], hunk: PatchHunk, start: int) -> list[str]:
    """Splice the hunk's changed lines, preserving target bytes on equal lines.

    The caller has already proved that the base window matches the target
    exactly, so every ``equal`` opcode can be copied from the target text.
    Only the patch's replace/insert/delete opcodes take bytes from the incoming
    side.
    """

    base = hunk.base_lines
    remote = hunk.remote_lines
    matcher = difflib.SequenceMatcher(None, base, remote, autojunk=False)
    result: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            result.extend(target_lines[start + i1 : start + i2])
        elif tag in ("replace", "insert"):
            result.extend(remote[j1:j2])
        # "delete": the incoming side removes these base lines.
    return result


def locate_and_apply(target_text: str, patch: str) -> LocateResult:
    """Find each hunk in *target_text* and apply it bottom-up.

    Returns ``applied=False`` when a hunk has no exact context match, two
    candidate locations are identical, or two hunks would overlap.  No partial
    result is returned.
    """

    target_lines = target_text.splitlines(keepends=True)
    matches: list[LocatedHunk] = []
    for hunk in parse_patch(patch):
        start, ambiguous, reason = _exact_window(target_lines, hunk)
        if ambiguous:
            return LocateResult(
                False,
                target_text,
                tuple(matches),
                f"ambiguous exact context for hunk {hunk.header}",
            )
        if reason:
            return LocateResult(
                False,
                target_text,
                tuple(matches),
                f"{reason} for hunk {hunk.header}",
            )
        matches.append(LocatedHunk(hunk, start, 1.0, False))

    ordered = sorted(matches, key=lambda match: match.start)
    for previous, current in zip(ordered, ordered[1:], strict=False):
        previous_end = previous.start + previous.hunk.base_len
        if previous_end > current.start:
            return LocateResult(
                False,
                target_text,
                tuple(matches),
                "patch hunks overlap after relocation",
            )

    updated = list(target_lines)
    for match in sorted(matches, key=lambda item: item.start, reverse=True):
        replacement = _apply_hunk(updated, match.hunk, match.start)
        updated[match.start : match.start + match.hunk.base_len] = replacement
    return LocateResult(True, "".join(updated), tuple(matches))
