# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

from auto_bug_fix.turbo.conflict import (
    ConflictParseError,
    apply_resolutions,
    check_resolution,
    contains_conflict_markers,
    normalize_resolution,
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


def test_parse_accepts_indented_markers():
    indented = (
        "\n".join(
            (
                "    " + line
                if line.startswith(("<<<<<<<", "|||||||", "=======", ">>>>>>>"))
                else line
            )
            for line in SINGLE.splitlines()
        )
        + "\n"
    )

    conflict = parse_conflicts("f.c", indented, context_lines=1)[0]

    assert conflict.ours == "    ours = 2\n"
    assert conflict.head_context == "    before = 1\n"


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


def test_check_resolution_counts_target_lines_in_the_body_only():
    text = (
        "int f(void)\n"
        "{\n"
        "    int a = 0;\n"
        "<<<<<<< HEAD\n"
        "    int hardened = 1;\n"
        "    return a;\n"
        "||||||| base\n"
        "    return a;\n"
        "=======\n"
        "    return a + 1;\n"
        ">>>>>>> fix\n"
        "    int hardened = 1;\n"
        "}\n"
    )
    conflict = parse_conflicts("f.c", text, context_lines=1)[0]
    # Applies the fix but drops the target's hardened line from the body.  The
    # same line still appears in the tail context, which must not count.
    resolved = (
        conflict.head_context
        + "    return a + 1;\n"
        + "    /* adapted */\n"
        + conflict.tail_context
    )

    result = check_resolution(conflict, resolved)

    assert not result.ok
    assert "drops target change" in result.reason


def test_check_resolution_does_not_count_head_context_as_fix_removed():
    text = (
        "int f(int x)\n"
        "{\n"
        "    if (x < 0)\n"
        "        return -1;\n"
        "<<<<<<< HEAD\n"
        "    int guard = 1;\n"
        "    return -1;\n"
        "||||||| base\n"
        "    return -1;\n"
        "=======\n"
        "    return -EINVAL;\n"
        ">>>>>>> fix\n"
        "}\n"
    )
    conflict = parse_conflicts("f.c", text, context_lines=2)[0]
    # The fix-removed return -1 also occurs in the preserved head context.
    resolved = (
        conflict.head_context
        + "    int guard = 1;\n"
        + "    return -EINVAL;\n"
        + conflict.tail_context
    )

    assert check_resolution(conflict, resolved).ok


def test_check_resolution_treats_preprocessor_as_code_not_comment():
    text = (
        "int y;\n"
        "<<<<<<< HEAD\n"
        "long x;\n"
        "||||||| base\n"
        "int x;\n"
        "=======\n"
        "#include <stdint.h>\n"
        "int x;\n"
        ">>>>>>> fix\n"
        "int z;\n"
    )
    conflict = parse_conflicts("f.c", text, context_lines=1)[0]
    # The model adapted the include (a novel code line) and kept the target's
    # type change.  '#' must not be treated as a comment here.
    resolved = (
        conflict.head_context
        + "#include <inttypes.h>\n"
        + "long x;\n"
        + conflict.tail_context
    )

    assert check_resolution(conflict, resolved).ok


def test_contains_conflict_markers_is_line_anchored_and_accepts_indentation():
    assert not contains_conflict_markers(
        "This documentation mentions <<<<<<< HEAD as an example.\n"
    )
    assert not contains_conflict_markers("Title\n=======\nbody\n")
    assert contains_conflict_markers(
        "<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> fix\n"
    )
    # Match parse_conflicts/_marker_kind: nested conflicts may be indented.
    assert contains_conflict_markers(
        "    <<<<<<< HEAD\nours\n    =======\ntheirs\n    >>>>>>> fix\n"
    )


def test_check_resolution_accepts_marker_text_inside_a_comment():
    text = (
        "int a;\n"
        "<<<<<<< HEAD\n"
        "int b = 1;\n"
        "||||||| base\n"
        "int b = 0;\n"
        "=======\n"
        "int b = 2;\n"
        ">>>>>>> fix\n"
        "int c;\n"
    )
    conflict = parse_conflicts("f.c", text, context_lines=1)[0]
    resolved = (
        conflict.head_context
        + "int b = 3; /* <<<<<<< is just text here */\n"
        + conflict.tail_context
    )

    assert check_resolution(conflict, resolved).ok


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


def test_check_resolution_accepts_a_fix_readding_a_target_removed_line():
    # D': the target changed return -1; to return -ERANGE;, while the fix adds
    # a new check that returns -1.  The correct merge has one return -1; and
    # must not be rejected as "reintroduces target-removed line".
    text = (
        "int f(int total, int a)\n"
        "{\n"
        "<<<<<<< HEAD\n"
        "    if (a < 0)\n"
        "        return -ERANGE;\n"
        "    return 0;\n"
        "||||||| base\n"
        "    if (a < 0)\n"
        "        return -1;\n"
        "    return 0;\n"
        "=======\n"
        "    if (a < 0)\n"
        "        return -1;\n"
        "    if (total > LIM - a)\n"
        "        return -1;\n"
        "    return 0;\n"
        ">>>>>>> fix\n"
        "}\n"
    )
    conflict = parse_conflicts("f.c", text, context_lines=1)[0]
    resolved = (
        conflict.head_context
        + "    if (a < 0)\n"
        + "        return -ERANGE;\n"
        + "    if (total > LIM - a)\n"
        + "        return -1;\n"
        + "    return 0;\n"
        + conflict.tail_context
    )

    result = check_resolution(conflict, resolved)

    assert result.ok, result.reason


def test_check_resolution_accepts_a_fix_moving_a_line():
    # The fix removes int moved; and re-adds it after the target's rename.
    # A presence check would reject the correct merge because the line is
    # still in the body; the expected count is one.
    text = (
        "int a;\n"
        "<<<<<<< HEAD\n"
        "int a;\n"
        "int moved;\n"
        "int b2;\n"
        "||||||| base\n"
        "int a;\n"
        "int moved;\n"
        "int b;\n"
        "=======\n"
        "int a;\n"
        "int b;\n"
        "int moved;\n"
        ">>>>>>> fix\n"
        "int c;\n"
    )
    conflict = parse_conflicts("f.c", text, context_lines=1)[0]
    resolved = (
        conflict.head_context
        + "int a;\n"
        + "int b2;\n"
        + "int moved;\n"
        + conflict.tail_context
    )

    result = check_resolution(conflict, resolved)

    assert result.ok, result.reason


def test_check_resolution_accepts_an_empty_delete_block():
    # Git splits a move into a delete block plus a cleanly merged re-add.
    # Deleting the block (empty body) is the correct answer, even though it
    # equals the empty incoming side.
    text = (
        "int a;\n"
        "<<<<<<< HEAD\n"
        "int moved;\n"
        "||||||| base\n"
        "int moved;\n"
        "=======\n"
        ">>>>>>> fix\n"
        "int b;\n"
    )
    conflict = parse_conflicts("f.c", text, context_lines=1)[0]
    resolved = conflict.head_context + conflict.tail_context

    result = check_resolution(conflict, resolved)

    assert result.ok, result.reason


def test_unterminated_tail_context_stays_unterminated():
    text = (
        "def f():\n"
        "    before = 1\n"
        "<<<<<<< HEAD\n"
        "    ours = 2\n"
        "||||||| base\n"
        "    base = 2\n"
        "=======\n"
        "    theirs = 2\n"
        ">>>>>>> fix\n"
        "    after = 3"
    )
    conflict = parse_conflicts("f.py", text, context_lines=1)[0]
    resolved = conflict.head_context + "    merged = 2\n" + conflict.tail_context

    normalized = normalize_resolution(conflict, resolved)

    assert normalized == resolved
    assert normalized.endswith("    after = 3")
    assert not normalized.endswith("\n")
    assert check_resolution(conflict, normalized).ok
    updated = apply_resolutions(text, [conflict], {conflict.start_line: normalized})
    assert updated.endswith("    after = 3")
    assert not updated.endswith("\n")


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
