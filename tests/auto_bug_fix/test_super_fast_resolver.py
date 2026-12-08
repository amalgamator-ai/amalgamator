# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_bug_fix.super_fast.conflict import parse_conflicts
from auto_bug_fix.super_fast.resolver import (
    CODE_START,
    PATCH_START,
    RESULT_END,
    RESULT_START,
    ResolutionApplyError,
    ResolutionParseError,
    apply_resolution_batch,
    build_prompt,
    extract_resolution,
    resolve_conflict,
    resolve_conflicts,
)

TEXT = """def f():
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

VALID = "    before = 1\n    theirs = 2\n    after = 3\n"


def _conflict():
    return parse_conflicts("f.c", TEXT, context_lines=1)[0]


def _response(body: str) -> str:
    return f"thinking...\n{RESULT_START}\n{body}{RESULT_END}\n"


def test_build_prompt_contains_patch_code_and_result_contract():
    conflict = _conflict()

    prompt = build_prompt(conflict)

    assert conflict.patch.strip() in prompt
    assert conflict.code.strip() in prompt
    assert PATCH_START in prompt
    assert CODE_START in prompt
    assert RESULT_START in prompt
    assert "Rewrite the 1 line(s) before" in prompt
    assert "1 line(s) after" in prompt


def test_extract_resolution_keeps_context():
    assert extract_resolution(_response(VALID)) == VALID


def test_extract_resolution_rejects_missing_markers():
    with pytest.raises(ResolutionParseError):
        extract_resolution(VALID)


def test_resolve_conflict_accepts_valid_response():
    conflict = _conflict()

    result = resolve_conflict(conflict, lambda _prompt: _response(VALID), model="m")

    assert result.ok
    assert result.resolved == VALID
    assert result.model == "m"


def test_resolve_conflict_rejects_rewritten_context():
    conflict = _conflict()
    bad = "    before = 999\n    theirs = 2\n    after = 3\n"

    result = resolve_conflict(conflict, lambda _prompt: _response(bad))

    assert not result.ok
    assert "head context" in result.error


def test_resolve_conflict_reports_model_failure():
    conflict = _conflict()

    def fail(_prompt: str) -> str:
        raise RuntimeError("boom")

    result = resolve_conflict(conflict, fail)

    assert not result.ok
    assert "boom" in result.error


def test_resolve_conflicts_keeps_failures_isolated():
    conflicts = parse_conflicts("f.c", TEXT, context_lines=1)
    calls = 0

    def complete(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return _response(VALID)

    results = resolve_conflicts(conflicts, complete)

    assert calls == 1
    assert len(results) == 1
    assert results[0].ok


def test_apply_resolution_batch_requires_all_valid():
    conflict = _conflict()
    good = resolve_conflict(conflict, lambda _prompt: _response(VALID))

    with pytest.raises(ResolutionApplyError):
        apply_resolution_batch(
            TEXT,
            [
                good,
                resolve_conflict(conflict, lambda _prompt: "not a result"),
            ],
        )


def test_apply_resolution_batch_replaces_conflict():
    conflict = _conflict()
    good = resolve_conflict(conflict, lambda _prompt: _response(VALID))

    updated = apply_resolution_batch(TEXT, [good])

    assert updated == "def f():\n" + VALID
