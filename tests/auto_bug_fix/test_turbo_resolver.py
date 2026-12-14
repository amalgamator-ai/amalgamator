# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_bug_fix.turbo.conflict import parse_conflicts
from auto_bug_fix.turbo.resolver import (
    CODE_START,
    PATCH_START,
    RESULT_END,
    RESULT_START,
    ResolutionApplyError,
    ResolutionParseError,
    apply_resolution_batch,
    build_prompt,
    extract_resolution,
    output_token_cap,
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

VALID = "    before = 1\n    merged = 2\n    after = 3\n"


def _conflict():
    return parse_conflicts("f.c", TEXT, context_lines=1)[0]


def _response(body: str) -> str:
    return f"thinking...\n{RESULT_START}\n{body}{RESULT_END}\n"


def test_output_token_cap_scales_with_prompt_size():
    assert output_token_cap("x" * 1000) == 8192
    assert output_token_cap("x" * 80_000) == 20_000
    assert output_token_cap("x" * 400_000) == 32768


def test_build_prompt_contains_patch_code_and_result_contract():
    conflict = _conflict()

    prompt = build_prompt(conflict)

    assert conflict.patch.strip() in prompt
    assert conflict.code.strip() in prompt
    assert PATCH_START in prompt
    assert CODE_START in prompt
    assert RESULT_START in prompt
    assert "Keep the first 1 line(s) of CODE" in prompt
    assert "the last 1 line(s) of CODE" in prompt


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


def test_resolve_conflict_accepts_one_trailing_blank_line():
    conflict = _conflict()

    result = resolve_conflict(conflict, lambda _prompt: _response(VALID + "\n"))

    assert result.ok
    assert result.resolved == VALID


def test_resolve_conflict_unwraps_a_markdown_fence():
    conflict = _conflict()

    result = resolve_conflict(
        conflict, lambda _prompt: _response("```c\n" + VALID + "```\n")
    )

    assert result.ok
    assert result.resolved == VALID


def test_resolve_conflict_ignores_prose_that_repeats_the_markers():
    conflict = _conflict()
    response = (
        "I will return the code between <|patched_code|> and "
        "<|/patched_code|>.\n" + _response(VALID)
    )

    result = resolve_conflict(conflict, lambda _prompt: response)

    assert result.ok
    assert result.resolved == VALID


def test_resolve_conflict_matches_crlf_line_endings():
    crlf_text = TEXT.replace("\n", "\r\n")
    conflict = parse_conflicts("f.c", crlf_text, context_lines=1)[0]

    result = resolve_conflict(conflict, lambda _prompt: _response(VALID))

    assert result.ok
    assert result.resolved == VALID.replace("\n", "\r\n")


def test_resolve_conflict_rejects_incoming_side_verbatim():
    conflict = _conflict()
    incoming = "    before = 1\n    theirs = 2\n    after = 3\n"

    result = resolve_conflict(conflict, lambda _prompt: _response(incoming))

    assert not result.ok
    assert "incoming side verbatim" in result.error


def test_resolve_conflict_rejects_target_side_plus_comment():
    conflict = _conflict()
    target = "    before = 1\n    ours = 2 /* ok */\n    after = 3\n"

    result = resolve_conflict(conflict, lambda _prompt: _response(target))

    assert not result.ok
    assert "comments" in result.error or "fix not applied" in result.error
