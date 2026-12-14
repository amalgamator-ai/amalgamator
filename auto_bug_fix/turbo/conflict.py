# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Structured ``diff3`` conflict parsing for the turbo resolution path.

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
from collections import Counter
from dataclasses import dataclass

_MARKER_START = "<"
_MARKER_BASE = "|"
_MARKER_SEPARATOR = "="
_MARKER_END = ">"
_MIN_MARKER_SIZE = 7
_PATCH_HEADER_RE = re.compile(r"^(?P<header>@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@)")
_PATCH_LIKE_PREFIXES = ("diff --git ", "--- ", "+++ ")
_CONFLICT_MARKER_RE = re.compile(
    r"^[ \t]*(?:<{7,}|\|{7,}|>{7,})(?:[ \t]|$)", re.MULTILINE
)


def contains_conflict_markers(text: str) -> bool:
    """True when *text* contains a line-anchored conflict marker.

    Leading indentation is accepted to match ``_marker_kind``/``parse_conflicts``,
    which treat an indented marker as a nested conflict.  Substring mentions
    inside prose, a string, or a comment are still rejected.
    """

    return bool(_CONFLICT_MARKER_RE.search(text))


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


def _strip_code_fence(text: str) -> str:
    """Remove one fence the model wrapped around the whole result."""

    lines = text.splitlines(keepends=True)
    if not lines:
        return text
    first = lines[0].strip()
    if not (first.startswith("```") or first.startswith("~~~")):
        return text
    fence = first[:3]
    last = len(lines) - 1
    while last > 0 and not lines[last].strip():
        last -= 1
    if last <= 0 or not lines[last].strip().startswith(fence):
        return text
    return "".join(lines[1:last] + lines[last + 1 :])


def _normalize_line_endings(code: str, text: str) -> str:
    normalized = text.replace("\r\n", "\n")
    if "\r\n" in code:
        normalized = normalized.replace("\n", "\r\n")
    return normalized


def _trim_trailing_blank_lines(tail_context: str, text: str) -> str:
    if not tail_context:
        return text
    index = text.rfind(tail_context)
    if index == -1:
        return text
    after = text[index + len(tail_context) :]
    if not after.strip():
        return text[: index + len(tail_context)]
    return text


def normalize_resolution(conflict: Conflict, resolved: str) -> str:
    """Normalize formatting the model is allowed to drift on.

    The result must still satisfy the context contract; this only removes a
    wrapping code fence, matches the file's line endings, and drops trailing
    blank lines after the preserved tail context.
    """

    normalized = _normalize_line_endings(conflict.code, resolved)
    normalized = _strip_code_fence(normalized)
    normalized = _trim_trailing_blank_lines(conflict.tail_context, normalized)
    # A final tail-context line without a terminator is part of the preserved
    # byte contract; appending a newline here would silently change the file.
    tail_unterminated = bool(
        conflict.tail_context and not conflict.tail_context.endswith(("\n", "\r"))
    )
    if normalized and not normalized.endswith(("\n", "\r")) and not tail_unterminated:
        normalized += "\r\n" if "\r\n" in conflict.code else "\n"
    return normalized


def _line_delta(before: str, after: str) -> tuple[Counter[str], Counter[str]]:
    """Line counts added and removed between two texts."""

    before_lines = before.splitlines()
    after_lines = after.splitlines()
    added: Counter[str] = Counter()
    removed: Counter[str] = Counter()
    matcher = difflib.SequenceMatcher(None, before_lines, after_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            removed.update(before_lines[i1:i2])
        if tag in ("replace", "insert"):
            added.update(after_lines[j1:j2])
    return added, removed


def _without_comments(text: str, path: str) -> str:
    """Best-effort comment removal for the fix-applied check."""

    if path.endswith((".py", ".sh", ".rb", ".pl", ".yml", ".yaml", ".mk")):
        return re.sub(r"#[^\n]*", "", text)
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.DOTALL)


def _code_shape(text: str, path: str) -> str:
    """Whitespace-insensitive code shape with comments removed."""

    without = _without_comments(text, path)
    return "\n".join(" ".join(line.split()) for line in without.splitlines())


def _target_only_changes(
    conflict: Conflict,
    fix_added: Counter[str],
    fix_removed: Counter[str],
) -> tuple[Counter[str], Counter[str]]:
    """Target changes that do not overlap the fix's own edited lines.

    A target edit on the same line the fix changes is a semantic conflict the
    model must decide.  An edit outside the fix's changed lines is hardening or
    another target-only change; silently replacing it with the fix's context is
    the failure this check exists to prevent.
    """

    base = conflict.base.splitlines()
    ours = conflict.ours.splitlines()
    added: Counter[str] = Counter()
    removed: Counter[str] = Counter()
    matcher = difflib.SequenceMatcher(None, base, ours, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        base_segment = base[i1:i2]
        ours_segment = ours[j1:j2]
        if tag == "replace" and len(base_segment) == len(ours_segment):
            for base_line, ours_line in zip(base_segment, ours_segment, strict=True):
                if base_line in fix_removed or ours_line in fix_added:
                    continue
                if ours_line.strip():
                    added[ours_line] += 1
                if base_line.strip():
                    removed[base_line] += 1
            continue
        if any(
            line in fix_removed or line in fix_added
            for line in base_segment + ours_segment
        ):
            continue
        for line in ours_segment:
            if line.strip():
                added[line] += 1
        for line in base_segment:
            if line.strip():
                removed[line] += 1
    return added, removed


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
    if contains_conflict_markers(resolved):
        return ResolutionCheck(False, "resolution still contains conflict markers")

    body = resolved
    if conflict.head_context:
        body = body[len(conflict.head_context) :]
    if conflict.tail_context and body.endswith(conflict.tail_context):
        body = body[: -len(conflict.tail_context)]
    if body == conflict.theirs and body.strip():
        return ResolutionCheck(
            False,
            "resolution is the incoming side verbatim; target changes may be lost",
        )

    fix_added, fix_removed = _line_delta(conflict.base, conflict.theirs)
    target_added, target_removed = _target_only_changes(
        conflict, fix_added, fix_removed
    )
    # Count only the conflict body.  Head/tail context is preserved separately
    # and must not satisfy a target-preservation or fix-applied check: a line
    # the target added in the body can also appear in the surrounding context.
    body_counts = Counter(line.strip() for line in body.splitlines() if line.strip())
    base_counts = Counter(
        line.strip() for line in conflict.base.splitlines() if line.strip()
    )
    target_added_counts = Counter(
        line.strip() for line in target_added.elements() if line.strip()
    )
    target_removed_counts = Counter(
        line.strip() for line in target_removed.elements() if line.strip()
    )
    fix_added_counts = Counter(
        line.strip() for line in fix_added.elements() if line.strip()
    )
    fix_removed_counts = Counter(
        line.strip() for line in fix_removed.elements() if line.strip()
    )
    target_added_keys = set(target_added_counts)

    dropped_target = sorted(
        line for line, count in target_added_counts.items() if body_counts[line] < count
    )
    if dropped_target:
        return ResolutionCheck(
            False,
            f"resolution drops target change: {dropped_target[0]!r}",
        )
    # A fix may legitimately re-add the same line (or add a new occurrence)
    # after the target removed one.  Compare expected counts, not presence.
    reintroduced = []
    for line, removed in target_removed_counts.items():
        expected = (
            max(0, base_counts[line] - removed)
            + target_added_counts[line]
            + fix_added_counts[line]
        )
        if body_counts[line] > expected:
            reintroduced.append(line)
    if reintroduced:
        return ResolutionCheck(
            False,
            f"resolution reintroduces target-removed line: {reintroduced[0]!r}",
        )

    if _code_shape(body, conflict.path) == _code_shape(conflict.ours, conflict.path):
        return ResolutionCheck(
            False,
            "resolution only adds comments to the target side; fix not applied",
        )

    # Comment-stripped body for the fix-applied check.  This keeps C
    # preprocessor lines and pointer assignments (``#include``, ``*p = ...``)
    # as code; the old line-prefix heuristic misclassified both as comments.
    # Strip comments from the base too, or a commented base line looks novel.
    body_code = _without_comments(body, conflict.path)
    base_code = _without_comments(conflict.base, conflict.path)
    resolved_added, _resolved_removed = _line_delta(base_code, body_code)
    resolved_added_counts = Counter(
        line.strip() for line in resolved_added.elements() if line.strip()
    )
    novel_added = {
        line for line in resolved_added_counts if line not in target_added_keys
    }
    fix_added_keys = set(fix_added_counts)
    body_keys = set(body_counts)
    if fix_added_keys and not (fix_added_keys & body_keys) and not novel_added:
        return ResolutionCheck(
            False,
            "fix not applied: resolution only reproduces the target side",
        )
    # A move removes and re-adds the same line; the fix's own addition and a
    # target re-add are legitimate occurrences.  Compare expected counts.
    kept_removed = []
    for line, removed in fix_removed_counts.items():
        expected = (
            max(0, base_counts[line] - removed)
            + fix_added_counts[line]
            + target_added_counts[line]
        )
        if body_counts[line] > expected:
            kept_removed.append(line)
    if kept_removed:
        return ResolutionCheck(
            False,
            f"fix-removed line still present: {kept_removed[0]!r}",
        )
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
        tail_unterminated = bool(
            conflict.tail_context and not conflict.tail_context.endswith(("\n", "\r"))
        )
        if not replacement.endswith("\n") and not tail_unterminated:
            replacement += "\n"
        lines[conflict.replace_start : conflict.replace_end] = replacement.splitlines(
            keepends=True
        )
    return "".join(lines)
