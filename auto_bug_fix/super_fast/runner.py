# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Orchestration for the fast, validated conflict path.

The runner assumes a repository that is already in a conflicted state, or is
given a commit to cherry-pick first.  It tries deterministic relocation, then
one small model call per remaining conflict, and writes a file only when every
conflict in it has a validated replacement.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from auto_bug_fix.git_tools import _run_git
from auto_bug_fix.mechanical import try_resolve_file
from auto_bug_fix.super_fast.conflict import (
    Conflict,
    ConflictParseError,
    parse_conflicts,
)
from auto_bug_fix.super_fast.locator import locate_and_apply
from auto_bug_fix.super_fast.resolver import (
    CompleteFn,
    HunkResolution,
    apply_resolution_batch,
    resolve_conflict,
)


@dataclass
class FileOutcome:
    """What happened to one conflicted file."""

    path: str
    status: str
    conflicts: int = 0
    mechanical_rung: str = ""
    error: str = ""


@dataclass
class SuperFastRun:
    """Summary of one fast-path invocation."""

    repo: str
    fix: str = ""
    model: str = ""
    dry_run: bool = True
    clean: bool = False
    files: list[FileOutcome] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        if self.error:
            return False
        if self.clean:
            return True
        return bool(self.files) and all(
            item.status in {"resolved", "mechanical"} for item in self.files
        )

    def as_dict(self) -> dict:
        return {
            "repo": self.repo,
            "fix": self.fix,
            "model": self.model,
            "dry_run": self.dry_run,
            "clean": self.clean,
            "ok": self.ok,
            "error": self.error,
            "files": [
                {
                    "path": item.path,
                    "status": item.status,
                    "conflicts": item.conflicts,
                    "mechanical_rung": item.mechanical_rung,
                    "error": item.error,
                }
                for item in self.files
            ],
        }


@dataclass(frozen=True)
class _PrepareResult:
    clean: bool
    error: str = ""


def unmerged_paths(repo: str) -> list[str]:
    """Return paths Git currently reports as unmerged."""

    result = _run_git(repo, ["diff", "--name-only", "--diff-filter=U"])
    if not result.success:
        return []
    return [line for line in result.stdout.splitlines() if line.strip()]


def _worktree_is_dirty(repo: str) -> bool:
    result = _run_git(repo, ["status", "--porcelain"])
    return bool(result.stdout.strip())


def _prepare_fix(repo: str, fix: str) -> _PrepareResult:
    if _worktree_is_dirty(repo):
        return _PrepareResult(
            False, "repository has local changes; commit or stash first"
        )
    result = _run_git(repo, ["cherry-pick", "-x", fix])
    if result.success:
        return _PrepareResult(True)
    if unmerged_paths(repo):
        return _PrepareResult(False)
    return _PrepareResult(
        False,
        f"cherry-pick failed without conflicts: {result.stderr.strip() or result.stdout.strip()}",
    )


def _read_text(path: str) -> str | None:
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:8192]:
        return None
    return data.decode("utf-8", "surrogateescape")


def _write_text(path: str, text: str) -> None:
    Path(path).write_bytes(text.encode("utf-8", "surrogateescape"))


def _located_resolution(
    conflict: Conflict, *, min_similarity: float
) -> HunkResolution | None:
    """Try to apply the incoming patch to the local side without a model."""

    result = locate_and_apply(
        conflict.code,
        conflict.patch,
        min_similarity=min_similarity,
    )
    if not result.applied:
        return None
    check = conflict.check_resolution(result.text)
    if not check.ok:
        return None
    return HunkResolution(
        conflict=conflict,
        resolved=result.text,
        raw_response="",
        model="locator",
        check=check,
    )


def _resolve_file(
    repo: str,
    path: str,
    complete: CompleteFn,
    *,
    context_lines: int,
    min_similarity: float,
    model: str,
    use_locator: bool,
    write: bool,
) -> FileOutcome:
    abs_path = os.path.join(repo, path)
    text = _read_text(abs_path)
    if text is None:
        return FileOutcome(path, "skipped", error="binary or unreadable file")
    try:
        conflicts = parse_conflicts(path, text, context_lines=context_lines)
    except ConflictParseError as exc:
        return FileOutcome(path, "failed", error=str(exc))
    if not conflicts:
        return FileOutcome(path, "failed", error="no conflict markers found")

    resolutions: list[HunkResolution] = []
    for conflict in conflicts:
        located = (
            _located_resolution(conflict, min_similarity=min_similarity)
            if use_locator
            else None
        )
        resolutions.append(
            located
            if located is not None
            else resolve_conflict(conflict, complete, model=model)
        )

    failed = [item for item in resolutions if not item.ok]
    if failed:
        details = "; ".join(
            f"{item.conflict.start_line}: {item.error or item.check.reason}"
            for item in failed
        )
        return FileOutcome(path, "failed", conflicts=len(conflicts), error=details)

    updated = apply_resolution_batch(text, resolutions)
    if write:
        _write_text(abs_path, updated)
        _run_git(repo, ["add", "--", path])
    return FileOutcome(
        path,
        "resolved",
        conflicts=len(conflicts),
    )


def resolve_repository(
    repo: str,
    complete: CompleteFn,
    *,
    fix: str = "",
    model: str = "",
    context_lines: int = 3,
    min_similarity: float = 0.6,
    write: bool = False,
    use_locator: bool = True,
    use_mechanical: bool = True,
) -> SuperFastRun:
    """Resolve conflicts in *repo* with the fast path.

    When ``fix`` is supplied the commit is cherry-picked first.  A clean pick
    returns a successful run without invoking the model.  Each remaining file
    is only written when every conflict in it produced a valid resolution.
    """

    repo = os.path.abspath(os.path.expanduser(repo))
    run = SuperFastRun(repo=repo, fix=fix, model=model, dry_run=not write)
    status = _run_git(repo, ["rev-parse", "--git-dir"])
    if not status.success:
        run.error = f"not a git repository: {repo}"
        return run

    if fix:
        prepared = _prepare_fix(repo, fix)
        if prepared.error:
            run.error = prepared.error
            return run
        if prepared.clean:
            run.clean = True
            return run

    paths = unmerged_paths(repo)
    if not paths:
        run.clean = True
        return run

    for path in paths:
        if fix and use_mechanical:
            rung = try_resolve_file(repo, fix, path)
            if rung:
                run.files.append(FileOutcome(path, "mechanical", mechanical_rung=rung))
                continue
        run.files.append(
            _resolve_file(
                repo,
                path,
                complete,
                context_lines=context_lines,
                min_similarity=min_similarity,
                model=model,
                use_locator=use_locator,
                write=write,
            )
        )
    return run


def resolve_after_pick(
    repo: str,
    fix: str,
    complete: CompleteFn,
    **kwargs,
) -> SuperFastRun:
    """Convenience wrapper for the common apply-then-resolve flow."""

    return resolve_repository(repo, complete, fix=fix, **kwargs)
