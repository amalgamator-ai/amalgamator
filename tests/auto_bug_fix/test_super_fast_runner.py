# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

from auto_bug_fix.super_fast.runner import resolve_repository, unmerged_paths

GOOD_RESPONSE = '<|patched_code|>\nvalue = "resolved"\n<|/patched_code|>\n'


def _git(repo: Path, *args: str, check: bool = True):
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=check,
        capture_output=True,
        text=True,
    )


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "merge.conflictStyle", "diff3")
    (repo / "value.txt").write_text('value = "base"\n', encoding="utf-8")
    _git(repo, "add", "value.txt")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "incoming")
    (repo / "value.txt").write_text('value = "theirs"\n', encoding="utf-8")
    _git(repo, "commit", "-am", "incoming")
    _git(repo, "checkout", "main")
    (repo / "value.txt").write_text('value = "ours"\n', encoding="utf-8")
    _git(repo, "commit", "-am", "ours")
    _git(repo, "merge", "incoming", check=False)
    return repo


def test_unmerged_paths_reports_conflict(tmp_path):
    repo = _init_repo(tmp_path)

    assert unmerged_paths(str(repo)) == ["value.txt"]


def test_resolve_repository_writes_validated_resolution(tmp_path):
    repo = _init_repo(tmp_path)

    run = resolve_repository(
        str(repo),
        lambda _prompt: GOOD_RESPONSE,
        model="fake",
        context_lines=0,
        write=True,
        use_locator=False,
        use_mechanical=False,
    )

    assert run.ok
    assert run.files[0].status == "resolved"
    assert (repo / "value.txt").read_text(encoding="utf-8") == 'value = "resolved"\n'
    assert unmerged_paths(str(repo)) == []


def test_resolve_repository_keeps_conflict_when_model_output_is_invalid(tmp_path):
    repo = _init_repo(tmp_path)
    original = (repo / "value.txt").read_text(encoding="utf-8")

    run = resolve_repository(
        str(repo),
        lambda _prompt: "not a result block",
        model="fake",
        context_lines=0,
        write=True,
        use_locator=False,
        use_mechanical=False,
    )

    assert not run.ok
    assert run.files[0].status == "failed"
    assert "block" in run.files[0].error
    assert (repo / "value.txt").read_text(encoding="utf-8") == original
    assert unmerged_paths(str(repo)) == ["value.txt"]


def test_resolve_repository_dry_run_does_not_write(tmp_path):
    repo = _init_repo(tmp_path)
    original = (repo / "value.txt").read_text(encoding="utf-8")

    run = resolve_repository(
        str(repo),
        lambda _prompt: GOOD_RESPONSE,
        model="fake",
        context_lines=0,
        write=False,
        use_locator=False,
        use_mechanical=False,
    )

    assert run.ok
    assert run.dry_run
    assert (repo / "value.txt").read_text(encoding="utf-8") == original
    assert unmerged_paths(str(repo)) == ["value.txt"]


def test_resolve_repository_reports_clean_pick(tmp_path):
    repo = _init_repo(tmp_path)
    _git(repo, "merge", "--abort")
    _git(repo, "checkout", "-b", "clean-fix", "main")
    (repo / "other.txt").write_text("other\n", encoding="utf-8")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-m", "clean fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "incoming")

    run = resolve_repository(
        str(repo),
        lambda _prompt: GOOD_RESPONSE,
        fix=fix,
        model="fake",
        write=False,
    )

    assert run.ok
    assert run.clean
    assert run.files == []
