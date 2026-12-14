# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

from auto_bug_fix.git_tools import GitResult
from auto_bug_fix.turbo import runner
from auto_bug_fix.turbo.runner import resolve_repository, unmerged_paths

GOOD_RESPONSE = '<|patched_code|>\nvalue = "resolved"\n<|/patched_code|>\n'


def _git(repo: Path, *args: str, check: bool = True):
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=check,
        capture_output=True,
        text=True,
    )


def _init_repo(tmp_path: Path, *, conflict_style: str | None = "diff3") -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    if conflict_style:
        _git(repo, "config", "merge.conflictStyle", conflict_style)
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


def test_prepare_fix_ignores_untracked_scratch(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    (repo / "tracked.txt").write_text("fixed\n", encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    (repo / "scratch.txt").write_text("local scratch\n", encoding="utf-8")

    result = runner._prepare_fix(str(repo), fix)

    assert result.clean
    assert (repo / "scratch.txt").read_text(encoding="utf-8") == "local scratch\n"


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


def test_resolve_repository_handles_git_default_conflict_style(tmp_path):
    repo = _init_repo(tmp_path, conflict_style=None)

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
    assert (repo / "value.txt").read_text(encoding="utf-8") == 'value = "resolved"\n'
    assert unmerged_paths(str(repo)) == []


def test_resolve_repository_dry_run_handles_default_style_without_writing(tmp_path):
    repo = _init_repo(tmp_path, conflict_style=None)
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
    assert (repo / "value.txt").read_text(encoding="utf-8") == original
    assert unmerged_paths(str(repo)) == ["value.txt"]


def _conflict_repo(
    tmp_path: Path,
    filename: str,
    base: str,
    ours: str,
    theirs: str,
    *,
    conflict_style: str | None = "diff3",
) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    if conflict_style:
        _git(repo, "config", "merge.conflictStyle", conflict_style)
    path = repo / filename
    path.write_text(base, encoding="utf-8")
    _git(repo, "add", filename)
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    path.write_text(theirs, encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    path.write_text(ours, encoding="utf-8")
    _git(repo, "commit", "-am", "ours")
    pick = _git(repo, "cherry-pick", fix, check=False)
    assert pick.returncode != 0
    assert unmerged_paths(str(repo)) == [filename]
    return repo


def test_locator_never_overwrites_a_target_hardening(tmp_path):
    repo = _conflict_repo(
        tmp_path,
        "f.c",
        base=(
            "int copy_name(char *dst, const char *src) {\n"
            "    size_t n;\n"
            "    if (!src)\n"
            "        return -1;\n"
            "    n = strlen(src);\n"
            "    memcpy(dst, src, n);\n"
            "    return 0;\n"
            "}\n"
        ),
        ours=(
            "int copy_name(char *dst, const char *src) {\n"
            "    size_t n;\n"
            "    if (!src)\n"
            "        return -1;\n"
            "    n = strnlen(src, NAME_MAX);\n"
            "    memcpy(dst, src, n);\n"
            "    return 0;\n"
            "}\n"
        ),
        theirs=(
            "int copy_name(char *dst, const char *src) {\n"
            "    size_t n;\n"
            "    if (!src || !dst)\n"
            "        return -EINVAL;\n"
            "    n = strlen(src);\n"
            "    memmove(dst, src, n);\n"
            "    return 0;\n"
            "}\n"
        ),
    )

    def no_model(_prompt: str) -> str:
        raise RuntimeError("model must not be called by the locator")

    run = resolve_repository(
        str(repo),
        no_model,
        model="fake",
        write=True,
        use_locator=True,
        use_mechanical=False,
    )

    assert not run.ok
    assert "strnlen(src, NAME_MAX)" in (repo / "f.c").read_text(encoding="utf-8")


def test_locator_does_not_dedent_a_target_lock_block(tmp_path):
    repo = _conflict_repo(
        tmp_path,
        "f.py",
        base=(
            "def update(self, item):\n"
            "    self.check(item)\n"
            "    self.items.append(item)\n"
            "    self.count += 1\n"
            "    return True\n"
        ),
        ours=(
            "def update(self, item):\n"
            "    with self.lock:\n"
            "        self.check(item)\n"
            "        self.items.append(item)\n"
            "        self.count += 1\n"
            "    return True\n"
        ),
        theirs=(
            "def update(self, item):\n"
            "    self.check(item)\n"
            "    self.items.append(self.validate(item))\n"
            "    self.count += 1\n"
            "    return True\n"
        ),
    )

    def no_model(_prompt: str) -> str:
        raise RuntimeError("model must not be called by the locator")

    run = resolve_repository(
        str(repo),
        no_model,
        model="fake",
        write=True,
        use_locator=True,
        use_mechanical=False,
    )

    assert not run.ok
    assert "with self.lock:" in (repo / "f.py").read_text(encoding="utf-8")


def test_manual_resolution_is_not_overwritten(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    # Git's default merge style: no ||||||| base section, so turbo must rebuild
    # diff3 markers before parsing.
    _git(repo, "config", "merge.conflictStyle", "merge")
    base = (
        "int fa(void)\n"
        "{\n"
        "    return 0;\n"
        "}\n"
        "\n"
        "int middle1 = 0;\n"
        "int middle2 = 0;\n"
        "int middle3 = 0;\n"
        "\n"
        "int fb(void)\n"
        "{\n"
        "    return 0;\n"
        "}\n"
    )
    (repo / "f.c").write_text(base, encoding="utf-8")
    _git(repo, "add", "f.c")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    (repo / "f.c").write_text(base.replace("return 0;", "return 1;"), encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    (repo / "f.c").write_text(base.replace("return 0;", "return 2;"), encoding="utf-8")
    _git(repo, "commit", "-am", "ours")
    _git(repo, "cherry-pick", fix, check=False)

    path = repo / "f.c"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    first = next(i for i, line in enumerate(lines) if line.startswith("<<<<<<<"))
    last = next(
        i for i, line in enumerate(lines[first:], first) if line.startswith(">>>>>>>")
    )
    lines[first : last + 1] = [
        "int fa(void)\n",
        "{\n",
        "    return 42;\n",
        "}\n",
    ]
    manual = "".join(lines)
    path.write_text(manual, encoding="utf-8")

    calls = 0

    def complete(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return GOOD_RESPONSE

    run = resolve_repository(
        str(repo),
        complete,
        model="fake",
        write=True,
        use_locator=False,
        use_mechanical=False,
    )

    assert calls == 0
    assert not run.ok
    assert run.files[0].status == "failed"
    assert "manual conflict edits" in run.files[0].error
    current = path.read_text(encoding="utf-8")
    assert "return 42;" in current
    assert "<<<<<<<" in current


def test_split_conflict_blocks_are_not_mistaken_for_manual_edits(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "merge.conflictStyle", "merge")
    base = (
        "int fa(void) { return 0; }\n"
        "}\n"
        "}\n"
        "}\n"
        "\n"
        "int fb(void) { return 0; }\n"
    )
    (repo / "f.c").write_text(base, encoding="utf-8")
    _git(repo, "add", "f.c")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    (repo / "f.c").write_text(base.replace("return 0;", "return 1;"), encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    (repo / "f.c").write_text(base.replace("return 0;", "return 2;"), encoding="utf-8")
    _git(repo, "commit", "-am", "ours")
    _git(repo, "cherry-pick", fix, check=False)

    calls = 0

    def complete(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        raise RuntimeError("model called")

    run = resolve_repository(
        str(repo),
        complete,
        model="fake",
        context_lines=0,
        write=False,
        use_locator=False,
        use_mechanical=False,
    )

    assert calls > 0
    assert "manual conflict edits" not in run.files[0].error


def test_add_add_conflict_is_handled(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "merge.conflictStyle", "merge")
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "base.txt")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    (repo / "f.c").write_text("value = theirs\n", encoding="utf-8")
    _git(repo, "add", "f.c")
    _git(repo, "commit", "-m", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    (repo / "f.c").write_text("value = ours\n", encoding="utf-8")
    _git(repo, "add", "f.c")
    _git(repo, "commit", "-m", "ours")
    _git(repo, "cherry-pick", fix, check=False)

    run = resolve_repository(
        str(repo),
        lambda _prompt: (
            "<|patched_code|>\nvalue = ours\nvalue = theirs\n<|/patched_code|>\n"
        ),
        model="fake",
        context_lines=0,
        write=True,
        use_locator=False,
        use_mechanical=False,
    )

    assert run.ok
    assert (repo / "f.c").read_text(encoding="utf-8") == (
        "value = ours\nvalue = theirs\n"
    )
    assert unmerged_paths(str(repo)) == []


def test_git_add_failure_is_reported(tmp_path, mocker):
    repo = _init_repo(tmp_path)
    real_run_git = runner._run_git

    def fail_add(repo_path: str, args: list[str]):
        if args[:2] == ["add", "--"]:
            return GitResult(1, "", "simulated add failure")
        return real_run_git(repo_path, args)

    mocker.patch("auto_bug_fix.turbo.runner._run_git", side_effect=fail_add)

    run = resolve_repository(
        str(repo),
        lambda _prompt: GOOD_RESPONSE,
        model="fake",
        context_lines=0,
        write=True,
        use_locator=False,
        use_mechanical=False,
    )

    assert not run.ok
    assert "git add failed" in run.files[0].error


def test_merge_commit_fix_uses_the_first_parent(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "value.txt").write_text('value = "base"\n', encoding="utf-8")
    _git(repo, "add", "value.txt")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "topic")
    (repo / "value.txt").write_text('value = "theirs"\n', encoding="utf-8")
    _git(repo, "commit", "-am", "topic fix")
    _git(repo, "checkout", "main")
    (repo / "other.txt").write_text("other\n", encoding="utf-8")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-m", "main work")
    _git(repo, "merge", "--no-ff", "topic", "-m", "merge fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-b", "target", "main~2")

    run = resolve_repository(
        str(repo),
        lambda _prompt: GOOD_RESPONSE,
        fix=fix,
        model="fake",
        write=True,
    )

    assert run.ok
    assert run.clean


def test_non_textual_conflict_is_skipped_and_text_conflict_still_resolved(
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "merge.conflictStyle", "diff3")
    (repo / "keep.txt").write_text("value = base\n", encoding="utf-8")
    (repo / "deleted.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    (repo / "keep.txt").write_text("value = theirs\n", encoding="utf-8")
    (repo / "deleted.txt").write_text("fix\n", encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    (repo / "keep.txt").write_text("value = ours\n", encoding="utf-8")
    (repo / "deleted.txt").unlink()
    _git(repo, "commit", "-am", "ours")
    _git(repo, "cherry-pick", fix, check=False)

    calls = 0

    def complete(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "<|patched_code|>\nvalue = merged\n<|/patched_code|>\n"

    run = resolve_repository(
        str(repo),
        complete,
        model="fake",
        context_lines=0,
        write=True,
        use_locator=False,
        use_mechanical=False,
        stop_on_failure=True,
    )

    statuses = {item.path: item.status for item in run.files}
    assert statuses["deleted.txt"] == "skipped"
    assert statuses["keep.txt"] == "resolved"
    assert calls == 1
    assert not run.ok
    assert (repo / "keep.txt").read_text(encoding="utf-8") == "value = merged\n"


def test_require_all_text_falls_back_before_model_calls(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "merge.conflictStyle", "diff3")
    (repo / "keep.txt").write_text("value = base\n", encoding="utf-8")
    (repo / "deleted.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    (repo / "keep.txt").write_text("value = theirs\n", encoding="utf-8")
    (repo / "deleted.txt").write_text("fix\n", encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    (repo / "keep.txt").write_text("value = ours\n", encoding="utf-8")
    (repo / "deleted.txt").unlink()
    _git(repo, "commit", "-am", "ours")
    _git(repo, "cherry-pick", fix, check=False)

    calls = 0

    def complete(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "<|patched_code|>\nvalue = merged\n<|/patched_code|>\n"

    run = resolve_repository(
        str(repo),
        complete,
        model="fake",
        context_lines=0,
        write=True,
        use_locator=False,
        use_mechanical=False,
        stop_on_failure=True,
        require_all_text=True,
    )

    assert calls == 0
    assert not run.ok
    assert any(item.path == "deleted.txt" for item in run.files)
    assert "value = ours" in (repo / "keep.txt").read_text(encoding="utf-8")
    assert "<<<<<<<" in (repo / "keep.txt").read_text(encoding="utf-8")


def test_stop_on_failure_does_not_call_the_model_for_remaining_files(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "merge.conflictStyle", "diff3")
    for name in ("a.txt", "b.txt"):
        (repo / name).write_text("base\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "fix")
    for name in ("a.txt", "b.txt"):
        (repo / name).write_text("theirs\n", encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "main")
    for name in ("a.txt", "b.txt"):
        (repo / name).write_text("ours\n", encoding="utf-8")
    _git(repo, "commit", "-am", "ours")
    _git(repo, "cherry-pick", fix, check=False)

    calls = 0

    def complete(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "not a result block"

    run = resolve_repository(
        str(repo),
        complete,
        model="fake",
        write=True,
        use_locator=False,
        use_mechanical=False,
        stop_on_failure=True,
    )

    assert not run.ok
    assert calls == 1
