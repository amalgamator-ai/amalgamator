# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

import difflib

from auto_bug_fix.super_fast.locator import (
    PatchParseError,
    locate_and_apply,
    parse_patch,
)

BASE = "line1\nline2\nold\nline3\nline4\n"
REMOTE = "line1\nline2\nnew\nline3\nline4\n"


def _patch(base: str = BASE, remote: str = REMOTE) -> str:
    return "".join(
        difflib.unified_diff(
            base.splitlines(keepends=True),
            remote.splitlines(keepends=True),
            fromfile="a/f.c",
            tofile="b/f.c",
        )
    )


def test_parse_patch_reads_hunk_counts_and_body():
    hunks = parse_patch(_patch())

    assert len(hunks) == 1
    hunk = hunks[0]
    assert hunk.base_start == 1
    assert hunk.base_len == 5
    assert hunk.remote_len == 5
    assert hunk.base_lines == BASE.splitlines(keepends=True)
    assert hunk.remote_lines == REMOTE.splitlines(keepends=True)


def test_locate_applies_when_context_moved():
    target = "prefix\n" + BASE + "suffix\n"

    result = locate_and_apply(target, _patch())

    assert result.applied
    assert result.matches[0].start == 1
    assert result.matches[0].score == 1.0
    assert result.text == "prefix\n" + REMOTE + "suffix\n"


def test_locate_rejects_ambiguous_context():
    target = BASE + "separator\n" + BASE

    result = locate_and_apply(target, _patch())

    assert not result.applied
    assert "ambiguous" in result.reason


def test_locate_rejects_changed_context():
    target = "line1\nline2\nOLD\nline3\nline4\n"

    result = locate_and_apply(target, _patch())

    assert not result.applied
    assert "exact context" in result.reason


def test_locate_rejects_changed_whitespace():
    target = "line1\nline2\n old \nline3\nline4\n"

    result = locate_and_apply(target, _patch())

    assert not result.applied
    assert "exact context" in result.reason


def test_locate_rejects_a_hunk_without_base_context():
    patch = "--- a/f.c\n+++ b/f.c\n@@ -1,0 +2,1 @@\n+inserted\n"

    result = locate_and_apply("a\n", patch)

    assert not result.applied
    assert "no base context" in result.reason


def test_parse_patch_rejects_bad_hunk_counts():
    bad = "--- a/f.c\n+++ b/f.c\n@@ -1,5 +1,5 @@\n line1\n-line2\n+line2-new\n"

    try:
        parse_patch(bad)
    except PatchParseError as exc:
        assert "count mismatch" in str(exc)
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("expected PatchParseError")


def test_locate_applies_multiple_hunks_bottom_up():
    base = "a\nb\nc\nd\ne\n"
    remote = "a\nB\nc\nD\ne\n"
    patch = _patch(base, remote)
    target = "prefix\n" + base

    result = locate_and_apply(target, patch)

    assert result.applied
    assert result.text == "prefix\n" + remote
