# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Structured ``diff3`` conflict parsing for the fast resolution path.

Git's ``diff3`` style exposes three sides of a conflict:

* ``ours``: the current branch's content,
* ``base``: the common ancestor,
* ``theirs``: the incoming change.

The parser turns those marker blocks into immutable :class:`Conflict`
objects.  Each object carries the three sides, the surrounding context that
must be preserved byte-for-byte, and the incoming patch (``base`` ->
``theirs``) that a resolver is asked to apply.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

_MARKER_START = "<"
_MARKER_BASE = "|"
_MARKER_SEPARATOR = "="
_MARKER_END = ">"
_MIN_MARKER_SIZE = 7
_PATCH_HEADER_RE = re.compile(r"^(?P<header>@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@)")
_PATCH_LIKE_PREFIXES = ("diff --git ", "--- ", "+++ ")


class ConflictParseError(ValueError):
    """Raised when a conflict block is missing a required ``diff3`` section."""


@dataclass(frozen=True)
class ResolutionCheck:
    """Result of validating a resolver's proposed replacement."""

    ok: bool
    reason: str = ""


@dataclass(frozen=True)
class Conflict:
    """One ``diff3`` conflict block and the context around it.

    ``start_line`` and ``end_line`` are one-based line numbers of the opening
    and closing markers in the original file.  ``replace_start`` and
    ``replace_end`` are zero-based, half-open indexes of the region a
    resolution replaces; the region includes the preserved head and tail
    context.
    """

    path: str
    marker_size: int
    start_line: int
    end_line: int
    head_context: str
    ours: str
    base: str
    theirs: str
    tail_context: str
    replace_start: int
    replace_end: int

    @property
    def code(self) -> str:
        """The code passed to a resolver: head context, ours, tail context."""

        return self.head_context + self.ours + self.tail_context

    @property
    def patch(self) -> str:
        """Unified patch for the incoming side of this conflict."""

        return unified_patch(self.path, self.base, self.theirs)

    def check_resolution(self, resolved: str) -> ResolutionCheck:
        """Validate a proposed replacement against this conflict's contract."""

        return check_resolution(self, resolved)


@dataclass(frozen=True)
class _Block:
    start: int
    end: int
    ours: str
    base: str
    theirs: str
    marker_size: int


def _line_text(line: str) -> str:
    """Strip the line terminator while preserving all other bytes."""

    return line.rstrip("\r\n")


def _marker_kind(line: str) -> tuple[str, int] | None:
    """Return ``(marker character, size)`` for a conflict marker line.

    Conflict markers may be indented when the conflict is inside a function or
    another nested block; the indentation belongs to the surrounding code, not
    to the marker itself.
    """

    stripped = _line_text(line).lstrip()
    if not stripped or stripped[0] not in "<|=>":
        return None
    marker = stripped[0]
    size = 0
    while size < len(stripped) and stripped[size] == marker:
        size += 1
    if size < _MIN_MARKER_SIZE:
        return None
    return marker, size


def _marker_line(line: str, marker: str, size: int) -> bool:
    kind = _marker_kind(line)
    if kind is None:
        return False
    found, found_size = kind
    return found == marker and found_size == size


def _find_marker(lines: list[str], start: int, marker: str, size: int) -> int:
    for index in range(start, len(lines)):
        if _marker_line(lines[index], marker, size):
            return index
    raise ConflictParseError(f"missing {marker * size} marker")


def _parse_blocks(path: str, lines: list[str]) -> tuple[int, list[_Block]]:
    blocks: list[_Block] = []
    marker_size: int | None = None
    index = 0
    while index < len(lines):
        kind = _marker_kind(lines[index])
        if kind is None or kind[0] != _MARKER_START:
            index += 1
            continue
        size = kind[1]
        if marker_size is None:
            marker_size = size
        elif marker_size != size:
            raise ConflictParseError(
                f"{path}: inconsistent conflict marker sizes "
                f"({marker_size} and {size})"
            )
        base_index = _find_marker(lines, index + 1, _MARKER_BASE, size)
        separator_index = _find_marker(lines, base_index + 1, _MARKER_SEPARATOR, size)
        end_index = _find_marker(lines, separator_index + 1, _MARKER_END, size)
        blocks.append(
            _Block(
                start=index,
                end=end_index,
                ours="".join(lines[index + 1 : base_index]),
                base="".join(lines[base_index + 1 : separator_index]),
                theirs="".join(lines[separator_index + 1 : end_index]),
                marker_size=size,
            )
        )
        index = end_index + 1
    if blocks and marker_size is None:  # pragma: no cover - defensive
        raise ConflictParseError(f"{path}: could not determine marker size")
    return marker_size or _MIN_MARKER_SIZE, blocks


def _context_bounds(
    lines: list[str], blocks: list[_Block], context_lines: int
) -> list[tuple[int, int]]:
    """Return non-overlapping replacement ranges including preserved context.

    A line between two conflicts belongs to the earlier conflict's tail
    context, never to both sides.  This keeps a bottom-up replacement from
    duplicating shared lines when conflicts are closer than the requested
    context width.
    """

    bounds: list[tuple[int, int]] = []
    previous_end = 0
    for index, block in enumerate(blocks):
        next_start = blocks[index + 1].start if index + 1 < len(blocks) else len(lines)
        start = max(previous_end, block.start - context_lines)
        end = min(next_start, block.end + 1 + context_lines)
        bounds.append((start, end))
        previous_end = end
    return bounds


def parse_conflicts(
    path: str,
    text: str,
    *,
    context_lines: int = 3,
    marker_size: int | None = None,
) -> list[Conflict]:
    """Parse every ``diff3`` conflict block in *text*.

    ``context_lines`` controls how many surrounding lines are preserved on
    each side of a conflict.  Adjacent conflict blocks never share context:
    the ranges are clamped to the neighbouring block boundaries.

    An empty list means the file contains no conflict markers.
    """

    if context_lines < 0:
        raise ValueError("context_lines must be non-negative")
    lines = text.splitlines(keepends=True)
    inferred_size, blocks = _parse_blocks(path, lines)
    if marker_size is not None and marker_size < _MIN_MARKER_SIZE:
        raise ValueError("marker_size must be at least 7")
    if not blocks:
        return []
    if marker_size is not None and inferred_size != marker_size:
        raise ConflictParseError(
            f"{path}: expected {marker_size}-character markers, found {inferred_size}"
        )

    conflicts: list[Conflict] = []
    for block, (replace_start, replace_end) in zip(
        blocks, _context_bounds(lines, blocks, context_lines), strict=True
    ):
        conflicts.append(
            Conflict(
                path=path,
                marker_size=block.marker_size,
                start_line=block.start + 1,
                end_line=block.end + 1,
                head_context="".join(lines[replace_start : block.start]),
                ours=block.ours,
                base=block.base,
                theirs=block.theirs,
                tail_context="".join(lines[block.end + 1 : replace_end]),
                replace_start=replace_start,
                replace_end=replace_end,
            )
        )
    return conflicts


def unified_patch(path: str, base: str, theirs: str) -> str:
    """Return a unified diff from *base* to *theirs* for one file."""

    base_lines = base.splitlines(keepends=True)
    theirs_lines = theirs.splitlines(keepends=True)
    diff = difflib.unified_diff(
        base_lines,
        theirs_lines,
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        n=3,
    )
    text = "".join(diff)
    if text and not text.endswith("\n"):
        text += "\n"
    return text


def _looks_like_patch(text: str) -> bool:
    stripped = text.lstrip()
    if stripped.startswith(_PATCH_LIKE_PREFIXES):
        return True
    return any(_PATCH_HEADER_RE.match(line) for line in text.splitlines())


def check_resolution(conflict: Conflict, resolved: str) -> ResolutionCheck:
    """Check that *resolved* honours the conflict's context contract.

    A valid replacement:

    * is non-empty,
    * starts with the preserved head context when there is one,
    * ends with the preserved tail context when there is one,
    * is not the incoming patch itself,
    * is not the unchanged ``ours`` side,
    * does not contain committed conflict markers.
    """

    if not resolved.strip():
        return ResolutionCheck(False, "resolution is empty")
    if _looks_like_patch(resolved):
        return ResolutionCheck(False, "resolution looks like a patch, not patched code")
    if conflict.head_context and not resolved.startswith(conflict.head_context):
        return ResolutionCheck(False, "resolution does not start with head context")
    if conflict.tail_context and not resolved.endswith(conflict.tail_context):
        return ResolutionCheck(False, "resolution does not end with tail context")
    if resolved == conflict.code:
        return ResolutionCheck(False, "resolution did not change the conflicted code")
    for marker in ("<<<<<<<", "|||||||", ">>>>>>>"):
        if marker in resolved:
            return ResolutionCheck(False, "resolution still contains conflict markers")
    return ResolutionCheck(True)


def apply_resolutions(
    text: str,
    conflicts: list[Conflict],
    resolutions: dict[int, str],
) -> str:
    """Replace each conflict's context range with its validated resolution.

    *resolutions* maps a conflict's ``start_line`` to the replacement text.
    Replacement happens bottom-up so earlier line numbers stay valid.
    """

    lines = text.splitlines(keepends=True)
    for conflict in sorted(
        conflicts, key=lambda item: item.replace_start, reverse=True
    ):
        if conflict.start_line not in resolutions:
            raise KeyError(
                f"missing resolution for {conflict.path}:{conflict.start_line}"
            )
        replacement = resolutions[conflict.start_line]
        if not replacement.endswith("\n"):
            replacement += "\n"
        lines[conflict.replace_start : conflict.replace_end] = replacement.splitlines(
            keepends=True
        )
    return "".join(lines)
