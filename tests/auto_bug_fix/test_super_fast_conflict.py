# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

from auto_bug_fix.super_fast.conflict import (
    ConflictParseError,
    apply_resolutions,
    check_resolution,
    parse_conflicts,
)

SINGLE = """def f():
    before = 1
    <<<<<<< HEAD
    ours = 2
    ||||||| base
    base = 2
    =======
    theirs = 2
    >>>>>>> fix
    after = 3
"""

DOUBLE = """first
    <<<<<<< HEAD
ours-a
    ||||||| base
base-a
    =======
theirs-a
    >>>>>>> fix
middle
    <<<<<<< HEAD
ours-b
    ||||||| base
base-b
    =======
theirs-b
    >>>>>>> fix
last
"""


def test_parse_single_conflict_with_context():
    conflicts = parse_conflicts("f.c", SINGLE, context_lines=1)

    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert conflict.path == "f.c"
    assert conflict.marker_size == 7
    assert conflict.start_line == 3
    assert conflict.end_line == 9
    assert conflict.head_context == "    before = 1\n"
    assert conflict.ours == "    ours = 2\n"
    assert conflict.base == "    base = 2\n"
    assert conflict.theirs == "    theirs = 2\n"
    assert conflict.tail_context == "    after = 3\n"
    assert conflict.replace_start == 1
    assert conflict.replace_end == 10
    assert conflict.code == ("    before = 1\n    ours = 2\n    after = 3\n")


def test_conflict_patch_is_base_to_theirs():
    conflict = parse_conflicts("f.c", SINGLE, context_lines=1)[0]

    assert "--- a/f.c\n" in conflict.patch
    assert "+++ b/f.c\n" in conflict.patch
    assert "-    base = 2\n" in conflict.patch
    assert "+    theirs = 2\n" in conflict.patch


def test_adjacent_conflicts_do_not_share_context():
    conflicts = parse_conflicts("f.c", DOUBLE, context_lines=3)

    assert len(conflicts) == 2
    first, second = conflicts
    assert first.tail_context == "middle\n"
    assert second.head_context == ""
    assert first.replace_end == second.replace_start
    assert "middle\n" not in second.head_context


def test_parse_rejects_missing_base_section():
    text = """    <<<<<<< HEAD
ours
    =======
theirs
    >>>>>>> fix
"""

    try:
        parse_conflicts("f.c", text)
    except ConflictParseError as exc:
        assert "|||||||" in str(exc)
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("expected ConflictParseError")


def test_parse_accepts_eight_character_markers():
    text = """<<<<<<<< HEAD
ours
|||||||| base
base
========
theirs
>>>>>>>> fix
"""

    conflicts = parse_conflicts("f.c", text, marker_size=8)

    assert len(conflicts) == 1
    assert conflicts[0].marker_size == 8


def test_apply_resolutions_replaces_markers_and_context():
    conflict = parse_conflicts("f.c", SINGLE, context_lines=1)[0]
    resolved = "    before = 1\n    theirs = 2\n    after = 3\n"

    updated = apply_resolutions(SINGLE, [conflict], {conflict.start_line: resolved})

    assert updated == "def f():\n" + resolved


def test_check_resolution_accepts_preserved_context():
    conflict = parse_conflicts("f.c", SINGLE, context_lines=1)[0]
    resolved = "    before = 1\n    merged = 2\n    after = 3\n"

    assert check_resolution(conflict, resolved).ok


def test_check_resolution_rejects_incoming_side_verbatim():
    conflict = parse_conflicts("f.c", SINGLE, context_lines=1)[0]
    resolved = "    before = 1\n    theirs = 2\n    after = 3\n"

    result = check_resolution(conflict, resolved)

    assert not result.ok
    assert "incoming side verbatim" in result.reason


def test_check_resolution_rejects_target_side_plus_comment():
    conflict = parse_conflicts("f.c", SINGLE, context_lines=1)[0]
    resolved = "    before = 1\n    ours = 2 /* fixed */\n    after = 3\n"

    result = check_resolution(conflict, resolved)

    assert not result.ok
    assert "comments" in result.reason or "fix not applied" in result.reason


def test_check_resolution_rejects_dropped_target_change_outside_fix_edit():
    text = (
        "int f(void) {\n"
        "    size_t n;\n"
        "    if (!src)\n"
        "<<<<<<< HEAD\n"
        "        return -1;\n"
        "    n = strnlen(src, NAME_MAX);\n"
        "||||||| base\n"
        "        return -1;\n"
        "    n = strlen(src);\n"
        "=======\n"
        "        return -EINVAL;\n"
        "    n = strlen(src);\n"
        ">>>>>>> fix\n"
        "    return 0;\n"
        "}\n"
    )
    conflict = parse_conflicts("f.c", text, context_lines=2)[0]
    # Applies the fix but silently restores the target's strnlen hardening.
    resolved = (
        conflict.head_context
        + "        return -EINVAL;\n"
        + "    n = strlen(src);\n"
        + "    /* applied */\n"
        + conflict.tail_context
    )

    result = check_resolution(conflict, resolved)

    assert not result.ok
    assert "drops target change" in result.reason


def test_check_resolution_rejects_unchanged_ours():
    conflict = parse_conflicts("f.c", SINGLE, context_lines=1)[0]

    result = check_resolution(conflict, conflict.code)

    assert not result.ok
    assert "did not change" in result.reason


def test_check_resolution_rejects_patch_text():
    conflict = parse_conflicts("f.c", SINGLE, context_lines=1)[0]

    result = check_resolution(conflict, conflict.patch)

    assert not result.ok
    assert "patch" in result.reason
