# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Locate and apply a unified patch when context has drifted or moved.

The full resolver starts from Git's conflict state, but a patch's context
can be displaced by unrelated changes on the target branch.  This module
finds the best matching window for each hunk, rejects ambiguous matches, and
splices the incoming side in place.  It is deliberately conservative: a
low-confidence or ambiguous hunk is reported instead of being guessed.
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
            line[1:]
            for line in self.body
            if line[:1] in (" ", "-") and line[:1] != ""
        ]

    @property
    def remote_lines(self) -> list[str]:
        """Lines preserved in or added to the incoming side."""

        return [
            line[1:]
            for line in self.body
            if line[:1] in (" ", "+") and line[:1] != ""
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


def _normalized(line: str) -> str:
    return " ".join(line.split())


def _best_window(
    target_lines: list[str], hunk: PatchHunk, ambiguity_margin: float
) -> tuple[int, float, bool]:
    if hunk.base_len == 0:
        position = min(max(hunk.base_start - 1, 0), len(target_lines))
        return position, 1.0, False
    if hunk.base_len > len(target_lines):
        return 0, 0.0, False

    base_keys = [_normalized(line) for line in hunk.base_lines]
    best_score = -1.0
    second_score = -1.0
    best_start = 0
    for start in range(0, len(target_lines) - hunk.base_len + 1):
        window = [
            _normalized(line)
            for line in target_lines[start : start + hunk.base_len]
        ]
        score = difflib.SequenceMatcher(None, base_keys, window).ratio()
        if score > best_score:
            second_score = best_score
            best_score = score
            best_start = start
        elif score > second_score:
            second_score = score
    ambiguous = second_score >= 0 and (best_score - second_score) < ambiguity_margin
    return best_start, best_score, ambiguous


def locate_and_apply(
    target_text: str,
    patch: str,
    *,
    min_similarity: float = 0.6,
    ambiguity_margin: float = 0.02,
) -> LocateResult:
    """Find each hunk in *target_text* and apply it bottom-up.

    Returns ``applied=False`` when a hunk is below *min_similarity*, two
    candidate locations are too close to distinguish, or two hunks would
    overlap.  No partial result is returned.
    """

    target_lines = target_text.splitlines(keepends=True)
    matches: list[LocatedHunk] = []
    for hunk in parse_patch(patch):
        start, score, ambiguous = _best_window(
            target_lines, hunk, ambiguity_margin
        )
        if ambiguous:
            return LocateResult(
                False,
                target_text,
                tuple(matches),
                f"ambiguous context for hunk {hunk.header}",
            )
        if score < min_similarity:
            return LocateResult(
                False,
                target_text,
                tuple(matches),
                f"context similarity {score:.2f} below {min_similarity:.2f} "
                f"for hunk {hunk.header}",
            )
        matches.append(LocatedHunk(hunk, start, score, False))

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
        updated[match.start : match.start + match.hunk.base_len] = (
            match.hunk.remote_lines
        )
    return LocateResult(True, "".join(updated), tuple(matches))
