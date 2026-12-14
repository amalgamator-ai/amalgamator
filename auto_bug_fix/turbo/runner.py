# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Orchestration for the turbo conflict path.

The runner assumes a repository that is already in a conflicted state, or is
given a commit to cherry-pick first.  It normalizes conflicts to Git's
``diff3`` style, tries deterministic relocation, then one small model call per
remaining conflict, and writes a file only when every conflict in it has a
validated replacement.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from auto_bug_fix.git_tools import _run_git, git_cherry_pick
from auto_bug_fix.mechanical import try_resolve_file
from auto_bug_fix.turbo.conflict import (
    Conflict,
    ConflictParseError,
    contains_conflict_markers,
    parse_conflicts,
)
from auto_bug_fix.turbo.locator import locate_and_apply
from auto_bug_fix.turbo.resolver import (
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
    provenance: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)


@dataclass
class TurboRun:
    """Summary of one turbo-path invocation."""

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
                    "provenance": list(item.provenance),
                    "diagnostics": list(item.diagnostics),
                }
                for item in self.files
            ],
        }


@dataclass(frozen=True)
class _PrepareResult:
    clean: bool
    error: str = ""


class ManualResolutionError(RuntimeError):
    """The conflicted file contains edits that are not Git's own merge output."""


def unmerged_paths(repo: str) -> list[str]:
    """Return paths Git currently reports as unmerged."""

    result = _run_git(repo, ["diff", "--name-only", "--diff-filter=U"])
    if not result.success:
        return []
    return [line for line in result.stdout.splitlines() if line.strip()]


def _worktree_is_dirty(repo: str) -> bool:
    """True when tracked files have staged or unstaged changes.

    Untracked scratch files do not block ``--fix``; if the cherry-pick would
    overwrite one, Git reports that itself.
    """

    result = _run_git(repo, ["status", "--porcelain", "--untracked-files=no"])
    return bool(result.stdout.strip())


def _prepare_fix(repo: str, fix: str) -> _PrepareResult:
    if _worktree_is_dirty(repo):
        return _PrepareResult(
            False, "repository has local changes; commit or stash first"
        )
    result = git_cherry_pick(repo, fix)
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


def _has_conflict_markers(text: str) -> bool:
    return contains_conflict_markers(text)


_MARKER_LINE_RE = re.compile(r"^(?:<{7,}|={7,}|>{7,})(?:[ \t]|$)", re.MULTILINE)


def _without_marker_lines(text: str) -> str:
    """Conflict content with marker-label lines removed."""

    return "\n".join(
        line for line in text.splitlines() if not _MARKER_LINE_RE.match(line)
    )


def _checkout_conflict_text(repo: str, path: str, style: str) -> str | None:
    """Materialize Git's own conflict text from the index in a scratch tree.

    ``git checkout --conflict=<style>`` uses the same merge machinery as
    cherry-pick/checkout, unlike ``git merge-file`` (which can join conflict
    blocks Git kept separate, and needs a base stage add/add does not have).
    """

    with tempfile.TemporaryDirectory(prefix="turbo-checkout-") as temp_dir:
        target = os.path.join(temp_dir, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        result = subprocess.run(
            [
                "git",
                f"--work-tree={temp_dir}",
                "checkout",
                f"--conflict={style}",
                "--",
                path,
            ],
            cwd=repo,
            capture_output=True,
        )
        if result.returncode != 0:
            return None
        try:
            data = Path(target).read_bytes()
        except OSError:
            return None
    if b"\x00" in data[:8192]:
        return None
    return data.decode("utf-8", "surrogateescape")


def _ensure_diff3(
    repo: str,
    path: str,
    text: str,
    *,
    write: bool,
    guard_manual_edits: bool = True,
) -> str:
    """Return *text* with ``diff3`` conflict markers.

    Git's default conflict style omits the base section the resolver needs.
    Rebuilding it from the index would discard any hand resolution, so only do
    that when the current content matches Git's own merge-style output.  A
    dry run rebuilds the same markers in a scratch tree and leaves the real
    worktree untouched.  Pipeline mode owns its worktree and skips the guard.
    """

    try:
        parse_conflicts(path, text)
        return text
    except ConflictParseError:
        pass
    if not _has_conflict_markers(text):
        return text

    if guard_manual_edits:
        expected = _checkout_conflict_text(repo, path, "merge")
        if expected is None:
            raise ManualResolutionError(
                f"{path}: cannot verify Git's merge-style conflict text; "
                "refusing to rebuild diff3 markers"
            )
        if _without_marker_lines(text) != _without_marker_lines(expected):
            raise ManualResolutionError(
                f"{path}: file contains manual conflict edits; "
                "refusing to rebuild diff3 markers without discarding them"
            )

    rebuilt = _checkout_conflict_text(repo, path, "diff3")
    if rebuilt is None:
        raise ManualResolutionError(
            f"{path}: could not rebuild diff3 markers from the index"
        )
    if write:
        _write_text(os.path.join(repo, path), rebuilt)
    return rebuilt


def _located_resolution(conflict: Conflict) -> HunkResolution | None:
    """Try to apply the incoming patch to the local side without a model."""

    result = locate_and_apply(conflict.code, conflict.patch)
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


def _failed_diagnostics(resolutions: list[HunkResolution]) -> list[str]:
    diagnostics: list[str] = []
    for item in resolutions:
        if item.ok:
            continue
        detail = (
            f"{item.conflict.path}:{item.conflict.start_line}: "
            f"{item.error or item.check.reason}"
        )
        if item.raw_response:
            raw = item.raw_response.strip()
            if len(raw) > 2000:
                raw = raw[:2000] + "\n[TRUNCATED]"
            detail += f"\nraw response:\n{raw}"
        diagnostics.append(detail)
    return diagnostics


def _preflight_conflicts(
    repo: str,
    paths: list[str],
    *,
    context_lines: int,
    guard_manual_edits: bool,
) -> list[FileOutcome]:
    """Report paths turbo cannot resolve before any model call.

    The integrated path falls back on any issue, so checking the unmerged set
    first avoids resolving and staging text files that would be discarded.
    """

    issues: list[FileOutcome] = []
    for path in paths:
        text = _read_text(os.path.join(repo, path))
        if text is None:
            issues.append(
                FileOutcome(path, "skipped", error="binary or unreadable file")
            )
            continue
        if not _has_conflict_markers(text):
            issues.append(
                FileOutcome(
                    path,
                    "skipped",
                    error="no conflict markers found (non-textual conflict)",
                )
            )
            continue
        try:
            ensured = _ensure_diff3(
                repo,
                path,
                text,
                write=False,
                guard_manual_edits=guard_manual_edits,
            )
        except ManualResolutionError as exc:
            issues.append(FileOutcome(path, "failed", error=str(exc)))
            continue
        try:
            parse_conflicts(path, ensured, context_lines=context_lines)
        except ConflictParseError as exc:
            issues.append(FileOutcome(path, "failed", error=str(exc)))
    return issues


def _resolve_file(
    repo: str,
    path: str,
    complete: CompleteFn,
    *,
    context_lines: int,
    model: str,
    use_locator: bool,
    write: bool,
    guard_manual_edits: bool,
) -> FileOutcome:
    abs_path = os.path.join(repo, path)
    text = _read_text(abs_path)
    if text is None:
        return FileOutcome(path, "skipped", error="binary or unreadable file")
    try:
        text = _ensure_diff3(
            repo,
            path,
            text,
            write=write,
            guard_manual_edits=guard_manual_edits,
        )
    except ManualResolutionError as exc:
        return FileOutcome(path, "failed", error=str(exc))
    try:
        conflicts = parse_conflicts(path, text, context_lines=context_lines)
    except ConflictParseError as exc:
        return FileOutcome(path, "failed", error=str(exc))
    if not conflicts:
        # Modify/delete, mode, and binary conflicts are unmerged but have no
        # text markers to resolve.  They are not a turbo failure by themselves:
        # skip them and keep trying the textual files, then let the pipeline
        # fall back for the non-textual remainder.
        return FileOutcome(
            path,
            "skipped",
            error="no conflict markers found (non-textual conflict)",
        )

    resolutions: list[HunkResolution] = []
    for conflict in conflicts:
        located = _located_resolution(conflict) if use_locator else None
        resolutions.append(
            located
            if located is not None
            else resolve_conflict(conflict, complete, model=model)
        )

    failed = [item for item in resolutions if not item.ok]
    if failed:
        return FileOutcome(
            path,
            "failed",
            conflicts=len(conflicts),
            error="; ".join(
                f"{item.conflict.start_line}: {item.error or item.check.reason}"
                for item in failed
            ),
            provenance=[
                f"{item.conflict.start_line}:{item.model or 'model'}"
                for item in resolutions
            ],
            diagnostics=_failed_diagnostics(resolutions),
        )

    updated = apply_resolution_batch(text, resolutions)
    if _has_conflict_markers(updated):
        return FileOutcome(
            path,
            "failed",
            conflicts=len(conflicts),
            error="resolved text still contains conflict markers",
        )
    if write:
        _write_text(abs_path, updated)
        staged = _run_git(repo, ["add", "--", path])
        if not staged.success:
            return FileOutcome(
                path,
                "failed",
                conflicts=len(conflicts),
                error=f"git add failed: {staged.stderr.strip()}",
                provenance=[
                    f"{item.conflict.start_line}:{item.model or 'model'}"
                    for item in resolutions
                ],
            )
    return FileOutcome(
        path,
        "resolved",
        conflicts=len(conflicts),
        provenance=[
            f"{item.conflict.start_line}:{item.model or 'model'}"
            for item in resolutions
        ],
    )


def resolve_repository(
    repo: str,
    complete: CompleteFn,
    *,
    fix: str = "",
    model: str = "",
    context_lines: int = 3,
    write: bool = False,
    use_locator: bool = True,
    use_mechanical: bool = True,
    stop_on_failure: bool = False,
    require_all_text: bool = False,
    guard_manual_edits: bool = True,
) -> TurboRun:
    """Resolve conflicts in *repo* with the turbo path.

    When ``fix`` is supplied the commit is cherry-picked first.  A clean pick
    returns a successful run without invoking the model.  Each remaining file
    is only written when every conflict in it produced a valid resolution.

    ``stop_on_failure`` stops after the first file that cannot be resolved.
    The pipeline uses it because any failure triggers the established resolver,
    so sending every remaining file to the model would only spend tokens.
    ``require_all_text`` preflights the unmerged set and returns before any
    model call when a non-textual or manually edited conflict is present.
    """

    repo = os.path.abspath(os.path.expanduser(repo))
    run = TurboRun(repo=repo, fix=fix, model=model, dry_run=not write)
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

    if require_all_text:
        issues = _preflight_conflicts(
            repo,
            paths,
            context_lines=context_lines,
            guard_manual_edits=guard_manual_edits,
        )
        if issues:
            run.files.extend(issues)
            run.error = (
                "turbo cannot resolve the full unmerged set; "
                "the established resolver is required"
            )
            return run

    for path in paths:
        if fix and use_mechanical:
            rung = try_resolve_file(repo, fix, path)
            if rung:
                run.files.append(FileOutcome(path, "mechanical", mechanical_rung=rung))
                continue
        outcome = _resolve_file(
            repo,
            path,
            complete,
            context_lines=context_lines,
            model=model,
            use_locator=use_locator,
            write=write,
            guard_manual_edits=guard_manual_edits,
        )
        run.files.append(outcome)
        if stop_on_failure and outcome.status == "failed":
            break
    return run


def resolve_after_pick(
    repo: str,
    fix: str,
    complete: CompleteFn,
    **kwargs,
) -> TurboRun:
    """Convenience wrapper for the common apply-then-resolve flow."""

    return resolve_repository(repo, complete, fix=fix, **kwargs)
