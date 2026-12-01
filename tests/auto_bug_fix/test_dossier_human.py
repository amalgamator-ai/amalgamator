# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the deterministic human-oriented dossier view."""

from __future__ import annotations

import json

from auto_bug_fix.dossier import (
    Dossier,
    format_dossier,
    format_dossier_human,
    parse_dossier_markdown,
)

PATCH = """diff --git a/foo.c b/foo.c
--- a/foo.c
+++ b/foo.c
@@ -1,2 +1,3 @@
 line
-old
+new
+added
diff --git a/new.c b/new.c
new file mode 100644
--- /dev/null
+++ b/new.c
@@ -0,0 +1,2 @@
+a
+b
"""


def _dossier() -> Dossier:
    dossier = Dossier(
        issue_id="RHEL-1",
        source_branch="origin/master",
        target_branch="abc123",
        fix_commit="fix123",
        bug_description="CVE-2026-0001",
        cherry_pick_path="resolved",
    )
    dossier.add(
        "Semantic triage",
        json.dumps(
            {
                "estimated_difficulty": "HARD",
                "recommendation": "PROCEED_WITH_CAUTION",
                "mode": "commit_series_deterministic",
                "commit_type": "bug-fix",
                "files_to_skip": ["vendor/generated.c"],
                "test_files": ["tests/test_a.c"],
                "clusters": [
                    {
                        "id": "core",
                        "commits": ["a", "b"],
                        "intent": "core fix",
                        "kind": "fix",
                    }
                ],
                "prerequisites": [
                    {
                        "symbol": "foo",
                        "portable": False,
                        "reason": "target already provides foo",
                    }
                ],
            }
        ),
        "Phase 0.5",
    )
    dossier.add(
        "Triage result",
        json.dumps({"forward_patch_id": "not_found"}),
        "Phase 0",
    )
    dossier.add("Test port", "Ported tests/test_a.c", "Phase 0.5c")
    dossier.add(
        "Baseline (clean target branch)",
        "Build PASS; tests skipped in series mode",
        "Phase 1",
    )
    dossier.add(
        "Cluster core",
        json.dumps(
            {
                "cluster": "core",
                "actions": [
                    {
                        "symbol": "foo",
                        "action": "translate",
                        "verify": "grep -q foo file.c",
                    }
                ],
                "risks": ["foo may have a different signature"],
            }
        ),
        "Phase 2.5",
    )
    dossier.add(
        "Fused resolution session report",
        "## A. Resolve\nTook the fix bytes.\n\n## B. Complete\nNothing else.",
        "Phase 2+3a",
    )
    dossier.add("Semantic equivalence", "unmatched", "Phase 4.5")
    dossier.add(
        "Range-diff (upstream vs backport)",
        "range-diff text",
        "Phase 4.5",
    )
    dossier.add("Candidate patch", PATCH, "Phase 5")
    dossier.add("Allowlist conformance", "ok", "Phase 4")
    dossier.add_strategy("default", "clean")
    dossier.add_strategy("patience", "conflict (1 files)")
    dossier.trailers = {
        "AutoBugFix-Phase": "fused",
        "AutoBugFix-Model": "test-model",
    }
    return dossier


def test_human_dossier_is_review_oriented():
    text = format_dossier_human(
        _dossier(),
        outcome="success",
        gates={
            "verify": "passed",
            "completeness": "complete",
            "semantic_equivalence": "unmatched",
            "fused_relatedness": "advisory",
        },
    )

    assert "# Bug-Fix Porting Review: RHEL-1" in text
    assert "| Outcome | **success** |" in text
    assert "| Build / test | passed |" in text
    assert "Semantic equivalence is `unmatched`" in text
    assert "Fused relatedness is `advisory`" in text
    assert "`vendor/generated.c`" in text
    assert "2 files, +4/−1" in text
    assert "| `foo.c` | modified | 2 | 1 |" in text
    assert "| `new.c` | added | 2 | 0 |" in text
    assert "| default | clean | 1 |" in text
    assert "| patience | conflict (1 files) | 1 |" in text
    assert "#### A. Resolve" in text
    assert "diff --git a/foo.c" not in text
    assert "[`dossier.md`](dossier.md)" in text
    assert "candidate.patch" in text


def test_parse_dossier_markdown_roundtrip():
    original = _dossier()
    parsed = parse_dossier_markdown(format_dossier(original))

    assert parsed.issue_id == original.issue_id
    assert parsed.bug_description == original.bug_description
    assert parsed.source_branch == original.source_branch
    assert parsed.target_branch == original.target_branch
    assert parsed.fix_commit == original.fix_commit
    assert parsed.cherry_pick_path == original.cherry_pick_path
    assert [item.label for item in parsed.items] == [
        item.label for item in original.items
    ]
    assert [(s.strategy, s.outcome) for s in parsed.strategies] == [
        (s.strategy, s.outcome) for s in original.strategies
    ]
    assert parsed.trailers == original.trailers


def test_human_dossier_handles_malformed_and_empty_evidence():
    dossier = Dossier(issue_id="RHEL-2")
    dossier.add("Semantic triage", "{not json", "Phase 0.5")
    text = format_dossier_human(dossier)

    assert "# Bug-Fix Porting Review: RHEL-2" in text
    assert "| Outcome | **not recorded** |" in text
    assert "_Not recorded._" in text
    assert "not json" in text


def test_human_dossier_collapses_repeated_records():
    dossier = Dossier(issue_id="RHEL-3")
    for _ in range(4):
        dossier.add("Repeated note", "Same content.", "Phase 9")
    dossier.add("Repeated note", "Different content.", "Phase 9")
    text = format_dossier_human(dossier)

    assert text.count("Same content.") == 1
    assert "(×4 identical records)" in text
    assert "Different content." in text
    assert "| Repeated note | Phase 9 | 5 |" in text


def test_human_dossier_renders_python_literal_gates_as_table():
    dossier = Dossier(issue_id="RHEL-4")
    dossier.add(
        "Triage result",
        "{'forward_patch_id': 'not_found', 'ancestry': 'seed_files_only'}",
        "Phase 0",
    )
    text = format_dossier_human(dossier)

    assert "| forward_patch_id | not_found |" in text
    assert "| ancestry | seed_files_only |" in text
    assert "{'forward_patch_id'" not in text


def test_patch_stats_survive_form_feed_in_added_line():
    """``str.splitlines()`` halves ``+\\x0c``; the count must stay correct."""
    patch = (
        "diff --git a/COPYING b/COPYING\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/COPYING\n"
        "@@ -0,0 +1,4 @@\n"
        "+line1\n"
        "+\x0c\n"
        "+line3\n"
        "+line4\n"
    )
    dossier = Dossier(issue_id="RHEL-5")
    dossier.add("Candidate patch", patch, "Phase 5")

    text = format_dossier_human(dossier)

    assert "1 files, +4/−0" in text
    assert "| `COPYING` | added | 4 | 0 |" in text


def test_binary_patch_is_marked():
    patch = (
        "diff --git a/aarch64/pkg.rpm b/aarch64/pkg.rpm\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "Binary files /dev/null and b/aarch64/pkg.rpm differ\n"
    )
    dossier = Dossier(issue_id="RHEL-6")
    dossier.add("Candidate patch", patch, "Phase 5")

    text = format_dossier_human(dossier)

    assert "1 files, +0/−0, 1 binary" in text
    assert "| `aarch64/pkg.rpm` | binary | — | — |" in text


def test_modified_equivalence_is_not_review_focus():
    text = format_dossier_human(
        _dossier(), outcome="success", gates={"semantic_equivalence": "modified"}
    )

    assert "Semantic equivalence is `modified`" not in text
    assert "| Semantic equivalence | modified |" in text


def test_parse_round_trip_survives_inner_code_fence():
    content = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,2 +1,4 @@\n"
        "+```bash\n"
        "+echo hi\n"
        "+```\n"
        " context\n"
    )
    dossier = Dossier(issue_id="RHEL-7")
    dossier.add("Candidate patch", content, "Phase 5")

    rendered = format_dossier(dossier)
    parsed = parse_dossier_markdown(rendered)

    assert "````" in rendered
    assert parsed.items[0].content == content


def test_unknown_labels_are_kept_in_other_evidence():
    dossier = Dossier(issue_id="RHEL-8")
    dossier.add("Renamed evidence", "still here", "Phase X")

    text = format_dossier_human(dossier)

    assert "## Other evidence" in text
    assert "still here" in text


def test_cli_warns_when_no_tracker(tmp_path, capsys):
    from auto_bug_fix import dossier_human

    path = tmp_path / "dossier.md"
    path.write_text(format_dossier(_dossier()), encoding="utf-8")

    assert dossier_human.main([str(path)]) == 0

    captured = capsys.readouterr()
    assert "No tracker JSON found" in captured.err
    output = tmp_path / "dossier_human.md"
    assert output.exists()
    assert "RHEL-1" in output.read_text(encoding="utf-8")


def test_cli_warns_on_malformed_tracker(tmp_path, capsys):
    from auto_bug_fix import dossier_human

    path = tmp_path / "dossier.md"
    path.write_text(format_dossier(_dossier()), encoding="utf-8")
    (tmp_path / "RHEL-1_20260101.json").write_text("{not json", encoding="utf-8")

    assert dossier_human.main([str(path)]) == 0

    captured = capsys.readouterr()
    assert "Could not read tracker JSON" in captured.err
    output = tmp_path / "dossier_human.md"
    assert "| Outcome | **not recorded** |" in output.read_text(encoding="utf-8")


def test_cli_warns_on_structurally_invalid_tracker(tmp_path, capsys):
    from auto_bug_fix import dossier_human

    path = tmp_path / "dossier.md"
    path.write_text(format_dossier(_dossier()), encoding="utf-8")
    (tmp_path / "RHEL-1_20260101.json").write_text(
        json.dumps({"phases": "not-a-list"}), encoding="utf-8"
    )

    assert dossier_human.main([str(path)]) == 0

    captured = capsys.readouterr()
    assert "tracker JSON 'phases' is not a list" in captured.err
    output = tmp_path / "dossier_human.md"
    assert "| Outcome | **not recorded** |" in output.read_text(encoding="utf-8")


def test_large_test_file_list_is_summarized_and_collapsible():
    dossier = Dossier(issue_id="RHEL-9")
    test_files = [f"tests/test_{index}.c" for index in range(250)]
    dossier.add(
        "Semantic triage",
        json.dumps({"test_files": test_files}),
        "Phase 0.5",
    )

    text = format_dossier_human(dossier)

    assert "- **Test files ported:** 250" in text
    assert "<summary>Test files ported</summary>" in text
    assert "`tests/test_249.c`" in text


def test_large_patch_table_is_capped_to_largest_churn():
    blocks = []
    for index in range(60):
        added = "+add\n" * (100 if index == 59 else 1)
        blocks.append(
            f"diff --git a/f{index:02d}.c b/f{index:02d}.c\n"
            f"--- a/f{index:02d}.c\n"
            f"+++ b/f{index:02d}.c\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            f"{added}"
        )
    dossier = Dossier(issue_id="RHEL-10")
    dossier.add("Candidate patch", "".join(blocks), "Phase 5")

    text = format_dossier_human(dossier)

    rows = [line for line in text.splitlines() if line.startswith("| `f")]
    assert len(rows) == 50
    assert "| `f59.c` | modified | 100 | 1 |" in text
    assert (
        "_Showing the 50 files with the largest churn; 10 more in `dossier.md`._"
        in text
    )


def test_quoted_diff_path_is_unquoted():
    patch = (
        'diff --git "a/foo bar.c" "b/foo bar.c"\n'
        '--- "a/foo bar.c"\n'
        '+++ "b/foo bar.c"\n'
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    dossier = Dossier(issue_id="RHEL-11")
    dossier.add("Candidate patch", patch, "Phase 5")

    text = format_dossier_human(dossier)

    assert "| `foo bar.c` | modified | 1 | 1 |" in text
    assert '"a/foo bar.c"' not in text


def test_parse_old_format_keeps_sections_after_inner_fence():
    """Old dossiers use 3-backtick fences; an inner block must not truncate."""
    text = (
        "# Bug-Fix Porting Dossier: RHEL-OLD\n"
        "\n"
        "**CVE-2026-0002**\n"
        "\n"
        "- **Source branch**: main\n"
        "- **Target branch**: target\n"
        "- **Fix commit**: abc\n"
        "- **Cherry-pick path**: resolved\n"
        "- **Generated**: 2026-01-01T00:00:00+00:00\n"
        "\n"
        "---\n"
        "\n"
        "## Fused resolution session report\n"
        "\n"
        "**Source**: Phase 2+3a\n"
        "\n"
        "```\n"
        "## A. Resolve\n"
        "Took the fix bytes.\n"
        "\n"
        "```bash\n"
        "echo hi\n"
        "```\n"
        "\n"
        "## C. Build & test\n"
        "PASS\n"
        "\n"
        "## D. Checks & regeneration\n"
        "OK\n"
        "\n"
        "## F. Commit\n"
        "committed\n"
        "```\n"
        "\n"
        "## Candidate patch\n"
        "\n"
        "**Source**: Phase 5\n"
        "\n"
        "```\n"
        "diff --git a/foo.c b/foo.c\n"
        "--- a/foo.c\n"
        "+++ b/foo.c\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
        "```\n"
    )

    parsed = parse_dossier_markdown(text)

    assert [item.label for item in parsed.items] == [
        "Fused resolution session report",
        "Candidate patch",
    ]
    report = parsed.items[0].content
    assert "```bash" in report
    for heading in (
        "## C. Build & test",
        "## D. Checks & regeneration",
        "## F. Commit",
    ):
        assert heading in report

    human = format_dossier_human(parsed)
    assert "#### C. Build & test" in human
    assert "#### F. Commit" in human
