# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Path confinement for the generic loop's file tools.

``read_file``, ``write_file``, ``edit_file`` and ``apply_patch`` may only
touch the session worktree (the session cwd) plus paths a phase declared
explicitly through ``PathConfinement.extra_paths``. ``bash`` is deliberately
out of scope: it is the granted command channel, bounded separately.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from common import agent_runner
from common.agent_runner import (
    PathConfinement,
    _execute_tool,
    _tool_apply_patch,
    _tool_batch,
    _tool_edit_file,
    _tool_read_file,
    _tool_run_checks,
    _tool_write_file,
)


def _worktree(tmp_path: Path) -> Path:
    root = tmp_path / "worktree"
    root.mkdir()
    (root / "src.c").write_text("int x;\n")
    return root


def _outside_file(tmp_path: Path, name: str = "secret.txt") -> Path:
    target = tmp_path / "outside" / name
    target.parent.mkdir(exist_ok=True)
    target.write_text("secret\n")
    return target


def test_read_and_write_inside_the_root_round_trip(tmp_path) -> None:
    root = _worktree(tmp_path)
    assert _tool_read_file("src.c", str(root)) == "int x;\n"

    out = _tool_write_file("nested/dir/new.c", "int y;\n", str(root))
    assert out.startswith("Successfully wrote")
    assert (root / "nested" / "dir" / "new.c").read_text() == "int y;\n"


def test_absolute_path_inside_the_root_is_allowed(tmp_path) -> None:
    root = _worktree(tmp_path)
    absolute = root / "src.c"
    assert _tool_read_file(str(absolute), str(root)) == "int x;\n"
    out = _tool_write_file(str(root / "abs.c"), "1\n", str(root))
    assert out.startswith("Successfully wrote")
    assert (root / "abs.c").exists()


def test_read_rejects_traversal_and_absolute_escapes(tmp_path) -> None:
    root = _worktree(tmp_path)
    outside = tmp_path / "outside" / "credentials.txt"
    outside.parent.mkdir()
    outside.write_text("TOP-SECRET-CONTENT\n")

    traversal = _tool_read_file("../outside/credentials.txt", str(root))
    assert traversal.startswith("Error:")
    assert "outside the session worktree" in traversal

    absolute = _tool_read_file(str(outside), str(root))
    assert absolute.startswith("Error:")
    assert "TOP-SECRET-CONTENT" not in absolute


def test_write_rejects_traversal_and_absolute_escapes(tmp_path) -> None:
    root = _worktree(tmp_path)
    outside = _outside_file(tmp_path)

    assert _tool_write_file("../outside/evil.c", "x", str(root)).startswith("Error:")
    assert _tool_write_file(str(outside), "x", str(root)).startswith("Error:")
    assert not (root / "../outside/evil.c").exists()
    assert outside.read_text() == "secret\n"


def test_write_refuses_git_metadata_but_read_is_allowed(tmp_path) -> None:
    root = _worktree(tmp_path)
    git_dir = root / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("[core]\n")
    hooks = git_dir / "hooks"
    hooks.mkdir()

    for target in (".git/hooks/pre-commit", "sub/.git/objects/x", ".git"):
        out = _tool_write_file(target, "#!/bin/sh\n", str(root))
        assert out.startswith("Error:")
        assert ".git" in out
    assert not (hooks / "pre-commit").exists()

    # Reading git metadata stays possible: it is not an execution channel
    # and lives inside the tree the session already owns.
    assert "[core]" in _tool_read_file(".git/config", str(root))


def test_symlink_escapes_are_rejected_for_read_and_write(tmp_path) -> None:
    root = _worktree(tmp_path)
    outside = _outside_file(tmp_path)
    (root / "link").symlink_to(outside)
    linked_dir = root / "linkdir"
    linked_dir.symlink_to(outside.parent)

    assert _tool_read_file("link", str(root)).startswith("Error:")
    assert _tool_write_file("link", "x", str(root)).startswith("Error:")
    assert _tool_write_file("linkdir/evil.c", "x", str(root)).startswith("Error:")
    assert outside.read_text() == "secret\n"
    assert not (outside.parent / "evil.c").exists()


def test_session_root_reached_through_a_symlink_still_works(tmp_path) -> None:
    """The root itself may sit behind a symlink (macOS ``/tmp``); resolve it."""
    real = _worktree(tmp_path)
    link = tmp_path / "linked-worktree"
    link.symlink_to(real)

    out = _tool_write_file("new.c", "int z;\n", str(link))
    assert out.startswith("Successfully wrote")
    assert (real / "new.c").read_text() == "int z;\n"
    assert _tool_read_file("new.c", str(link)) == "int z;\n"


def test_declared_extra_paths_are_writable_but_siblings_are_not(tmp_path) -> None:
    root = _worktree(tmp_path)
    report = tmp_path / "artifacts" / "fused_report.md"
    report.parent.mkdir()
    confinement = PathConfinement(
        root=root.resolve(), extra_paths=frozenset({report.resolve()})
    )

    out = _tool_write_file(
        str(report), "# report\n", str(root), confinement=confinement
    )
    assert out.startswith("Successfully wrote")
    assert report.read_text() == "# report\n"

    sibling = report.parent / "other.md"
    denied = _tool_write_file(str(sibling), "x", str(root), confinement=confinement)
    assert denied.startswith("Error:")
    assert "declared artifact" in denied
    assert not sibling.exists()


def test_edit_file_is_confined(tmp_path) -> None:
    root = _worktree(tmp_path)
    outside = _outside_file(tmp_path)

    denied = _tool_edit_file(str(outside), "secret", "stolen", str(root))
    assert denied.startswith("Error:")
    assert outside.read_text() == "secret\n"

    ok = _tool_edit_file("src.c", "int x;", "int y;", str(root))
    assert ok.startswith("Edited")
    assert (root / "src.c").read_text() == "int y;\n"


def test_apply_patch_rejects_escaping_paths(tmp_path) -> None:
    root = _worktree(tmp_path)
    outside = _outside_file(tmp_path)
    before = outside.read_text()

    escaping = (
        "--- a/../../outside/secret.txt\n"
        "+++ b/../../outside/secret.txt\n"
        "@@ -1 +1 @@\n"
        "-secret\n"
        "+stolen\n"
    )
    out = _tool_apply_patch(escaping, str(root))
    assert out.startswith("Error:")
    assert "outside the session worktree" in out
    assert outside.read_text() == before

    absolute = f"--- {outside}\n+++ {outside}\n@@ -1 +1 @@\n-secret\n+stolen\n"
    assert _tool_apply_patch(absolute, str(root)).startswith("Error:")
    assert outside.read_text() == before


def test_apply_patch_still_applies_in_tree_patches(tmp_path) -> None:
    root = _worktree(tmp_path)
    patch = "--- a/src.c\n+++ b/src.c\n@@ -1 +1 @@\n-int x;\n+int y;\n"
    out = _tool_apply_patch(patch, str(root))
    assert out.startswith("Patch applied")
    assert (root / "src.c").read_text() == "int y;\n"


def test_disabled_confinement_restores_legacy_resolution(tmp_path) -> None:
    root = _worktree(tmp_path)
    outside = _outside_file(tmp_path)
    confinement = PathConfinement(root=root.resolve(), enabled=False)

    out = _tool_write_file(str(outside), "legacy\n", str(root), confinement=confinement)
    assert out.startswith("Successfully wrote")
    assert outside.read_text() == "legacy\n"
    assert "legacy" in _tool_read_file(str(outside), str(root), confinement=confinement)


def test_execute_tool_confinement_is_the_default(tmp_path) -> None:
    """No confinement argument must mean the safe default, not legacy."""
    root = _worktree(tmp_path)
    outside = _outside_file(tmp_path)

    denied = _execute_tool(
        "write_file",
        {"path": str(outside), "content": "x"},
        str(root),
    )
    assert denied.startswith("Error:")
    assert outside.read_text() == "secret\n"

    ok = _execute_tool(
        "read_file", {"path": "src.c"}, str(root), wall_optimizations=True
    )
    assert ok == "int x;\n"


def test_batch_forwards_confinement_to_actions(tmp_path) -> None:
    root = _worktree(tmp_path)
    outside = _outside_file(tmp_path)

    out = _tool_batch(
        [
            {"tool": "read_file", "args": {"path": "src.c"}},
            {"tool": "write_file", "args": {"path": str(outside), "content": "x"}},
        ],
        str(root),
    )
    assert "int x;" in out
    assert "outside the session worktree" in out
    assert outside.read_text() == "secret\n"


def test_confinement_error_names_the_boundary(tmp_path) -> None:
    root = _worktree(tmp_path)
    _outside_file(tmp_path)

    error = _tool_read_file("../outside/secret.txt", str(root))
    assert str(root.resolve()) in error
    assert "Use a path relative to the worktree" in error


def test_write_refuses_git_metadata_case_insensitively(tmp_path) -> None:
    """`.GIT` folds to `.git` on macOS/Windows; the refusal must too."""
    root = _worktree(tmp_path)
    git_dir = root / ".git"
    (git_dir / "hooks").mkdir(parents=True)

    out = _tool_write_file(".GIT/hooks/pre-commit", "#!/bin/sh\n", str(root))
    assert out.startswith("Error:")
    assert ".git" in out
    assert not (git_dir / "hooks" / "pre-commit").exists()


def test_apply_patch_refuses_git_metadata(tmp_path) -> None:
    root = _worktree(tmp_path)
    (root / ".git").mkdir()
    patch = "--- a/.git/config\n+++ b/.git/config\n@@ -0,0 +1 @@\n+x\n"
    out = _tool_apply_patch(patch, str(root))
    assert out.startswith("Error:")
    assert ".git" in out


def test_malformed_octal_escape_is_an_error_not_a_crash(tmp_path) -> None:
    root = _worktree(tmp_path)
    patch = '--- "a/\\999"\n+++ "b/\\999"\n@@ -1 +1 @@\n-x\n+y\n'
    out = _tool_apply_patch(patch, str(root))
    assert out.startswith("Error:")


def test_execute_tool_returns_an_error_when_a_tool_raises(
    monkeypatch, tmp_path
) -> None:
    root = _worktree(tmp_path)

    def boom(*_args, **_kwargs):
        raise ValueError("unexpected")

    monkeypatch.setattr(agent_runner, "_tool_apply_patch", boom)
    out = _execute_tool(
        "apply_patch", {"patch": "x"}, str(root), wall_optimizations=True
    )
    assert out.startswith("Error:")
    assert "unexpected" in out


def test_apply_patch_ignores_header_lookalikes_inside_hunks(tmp_path) -> None:
    """An added line may itself start with `++ `; that is not a header."""
    root = _worktree(tmp_path)
    (root / "doc.txt").write_text("alpha\n")
    patch = (
        "diff --git a/doc.txt b/doc.txt\n"
        "--- a/doc.txt\n"
        "+++ b/doc.txt\n"
        "@@ -1 +1,2 @@\n"
        " alpha\n"
        "+++ /etc/passwd\n"
    )
    out = _tool_apply_patch(patch, str(root))
    assert out.startswith("Patch applied")
    assert (root / "doc.txt").read_text() == "alpha\n++ /etc/passwd\n"


def test_run_checks_logs_are_readable_under_confinement(tmp_path) -> None:
    root = _worktree(tmp_path)
    out = _tool_run_checks(["echo hello"], str(root))
    match = re.search(r"full log: (\S+)", out)
    assert match, out
    log_path = Path(match.group(1))
    assert log_path.resolve().is_relative_to(root.resolve())
    assert "hello" in _tool_read_file(str(log_path), str(root))


@pytest.mark.parametrize(
    "token,expected",
    [
        ('"a/\\377"', "a/ÿ"),
        ('"a/\\8"', "a/\\8"),
        ('"a/\\r"', "a/\r"),
    ],
)
def test_unquote_diff_path_handles_escapes(token: str, expected: str) -> None:
    assert agent_runner._unquote_diff_path(token) == expected


def _symlink_patch(link: str, target: str) -> str:
    return (
        f"diff --git a/{link} b/{link}\n"
        "new file mode 120000\n"
        "index 0000000..e69de29\n"
        "--- /dev/null\n"
        f"+++ b/{link}\n"
        "@@ -0,0 +1 @@\n"
        f"+{target}\n"
        "\\ No newline at end of file\n"
    )


def test_apply_patch_refuses_escaping_symlink_target(tmp_path) -> None:
    root = _worktree(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n")

    for target in (str(outside), "/etc/passwd"):
        out = _tool_apply_patch(_symlink_patch("evil_link", target), str(root))
        assert out.startswith("Error:")
        assert "symlink" in out
        assert not (root / "evil_link").exists()

    out = _tool_apply_patch(
        _symlink_patch("sub/evil_link", "../../outside.txt"), str(root)
    )
    assert out.startswith("Error:")
    assert "symlink" in out


def test_apply_patch_refuses_symlink_into_git(tmp_path) -> None:
    root = _worktree(tmp_path)
    (root / ".git").mkdir()

    out = _tool_apply_patch(_symlink_patch("link", ".git/config"), str(root))
    assert out.startswith("Error:")
    assert "symlink" in out


@pytest.mark.skipif(
    sys.platform == "win32", reason="symlink creation needs extra privileges"
)
def test_apply_patch_allows_in_tree_symlink_target(tmp_path) -> None:
    root = _worktree(tmp_path)

    out = _tool_apply_patch(_symlink_patch("good_link", "src.c"), str(root))
    assert out.startswith("Patch applied")
    link = root / "good_link"
    assert link.is_symlink()
    assert link.resolve() == (root / "src.c").resolve()


@pytest.mark.skipif(
    sys.platform == "win32", reason="symlink creation needs extra privileges"
)
def test_apply_patch_refuses_modified_symlink_target(tmp_path) -> None:
    """A modified link carries its mode on the index line, not new mode."""
    root = _worktree(tmp_path)
    (root / "README").write_text("readme\n")
    link = root / "link"
    link.symlink_to("README")

    patch = (
        "diff --git a/link b/link\n"
        "index 100b938..3594e94 120000\n"
        "--- a/link\n"
        "+++ b/link\n"
        "@@ -1 +1 @@\n"
        "-README\n"
        "+/etc/passwd\n"
    )
    out = _tool_apply_patch(patch, str(root))
    assert out.startswith("Error:")
    assert "symlink" in out
    assert link.readlink() == Path("README")


@pytest.mark.skipif(
    sys.platform == "win32", reason="symlink creation needs extra privileges"
)
def test_apply_patch_refuses_modified_symlink_without_mode_header(tmp_path) -> None:
    """An existing symlink at the path is enough when no mode line is present."""
    root = _worktree(tmp_path)
    (root / "README").write_text("readme\n")
    link = root / "link"
    link.symlink_to("README")

    patch = (
        "diff --git a/link b/link\n"
        "--- a/link\n+++ b/link\n@@ -1 +1 @@\n-README\n+/etc/passwd\n"
    )
    out = _tool_apply_patch(patch, str(root))
    assert out.startswith("Error:")
    assert "symlink" in out
    assert link.readlink() == Path("README")


@pytest.mark.skipif(
    sys.platform == "win32", reason="symlink creation needs extra privileges"
)
def test_apply_patch_allows_modified_in_tree_symlink(tmp_path) -> None:
    root = _worktree(tmp_path)
    (root / "README").write_text("readme\n")
    (root / "OTHER").write_text("other\n")
    for args in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "t@t"],
        ["git", "config", "user.name", "t"],
    ):
        subprocess.run(args, cwd=root, check=True, capture_output=True)
    link = root / "link"
    link.symlink_to("README")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-qm", "base"], cwd=root, check=True, capture_output=True
    )

    link.unlink()
    link.symlink_to("OTHER")
    patch = subprocess.run(
        ["git", "diff"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    link.unlink()
    link.symlink_to("README")

    out = _tool_apply_patch(patch, str(root))
    assert out.startswith("Patch applied")
    assert link.readlink() == Path("OTHER")
