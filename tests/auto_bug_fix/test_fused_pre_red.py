# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the fused pre-RED session (triage + prerequisites + test port)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from auto_bug_fix.bug_fix_config import BugFixConfig
from auto_bug_fix.claude_utils import BugFixClaudeConfig
from auto_bug_fix.dossier import Dossier
from auto_bug_fix.run_bug_fix import PipelineState, _run_fused_pre_red
from auto_bug_fix.tracker import Tracker


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _sha(cwd):
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True
    ).stdout.strip()


def _repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "base.c").write_text("int x = 1;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    (repo / "base.c").write_text("int x = 2;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "fix")
    fix = _sha(rp)
    _git(rp, "branch", "target", base)
    _git(rp, "checkout", "-q", "target")
    return rp, fix


def _config(rp, fix, **kwargs):
    return BugFixConfig(
        repo_path=rp,
        build_dir=rp,
        source_branch="main",
        target_branch="target",
        source_fix_commit=fix,
        bug_description="test",
        issue_id="TEST-1",
        test_command="make test",
        **kwargs,
    )


def _state():
    state = PipelineState()
    state.seed = ["base.c", "base_test.c"]
    state.dossier = Dossier(
        issue_id="TEST-1",
        source_branch="main",
        target_branch="target",
        fix_commit="x",
        bug_description="test",
    )
    return state


def _claude(rp):
    return BugFixClaudeConfig(
        model="test-model",
        allowed_tools=["Read", "Write", "Bash"],
        perm_mode="acceptEdits",
        cwd=rp,
    )


def _tracker(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return run_dir, Tracker(
        issue_id="TEST-1", config_dict={}, model="test-model", output_dir=str(run_dir)
    )


def _write_result(run_dir: Path, **overrides) -> dict:
    triage = {
        "commit_type": "bug-fix",
        "files_to_skip": [],
        "regeneration_commands": [],
        "lint_commands": [],
        "verification_commands": [],
        "estimated_difficulty": "EASY",
        "recommendation": "PROCEED",
        "priority_files": ["base.c"],
        "reasoning": "small fix",
    }
    triage.update(overrides.pop("triage", {}))
    result = {
        "triage": triage,
        "test_files": ["base_test.c"],
        "tests_ported": [],
        "prerequisites": [],
        "build": {"command": "make", "exit_code": 1},
    }
    result.update(overrides)
    (run_dir / "pre_red_result.json").write_text(json.dumps(result))
    return result


def _run_session(
    tmp_path, action=None, write_result=True, setup=None, calls=None, **result
):
    """Run one fused pre-RED session; *action* edits the repo first."""
    rp, fix = _repo(tmp_path)
    if setup:
        setup(rp, fix)
    state = _state()
    run_dir, tracker = _tracker(tmp_path)

    async def fake(claude_config, prompts, tracker=None):
        if calls is not None:
            calls.append(1)
        if action:
            action(rp, fix)
        if write_result:
            _write_result(
                run_dir,
                **{k: v(fix) if callable(v) else v for k, v in result.items()},
            )
        return []

    with patch("auto_bug_fix.run_bug_fix.claude_run", side_effect=fake):
        outcome = _run_fused_pre_red(_config(rp, fix), _claude(rp), state, tracker)
    return outcome, rp, fix, state


def test_fused_pre_red_reads_result_and_commits_session(tmp_path):
    def act(rp, _fix):
        (Path(rp) / "base_test.c").write_text("int t;\n")
        (Path(rp) / ".gocache").mkdir()
        (Path(rp) / ".gocache" / "x").write_text("cache\n")
        _git(rp, "add", "-A")
        _git(rp, "commit", "-m", "test-port: TEST-1")

    outcome, rp, _, state = _run_session(
        tmp_path,
        act,
        tests_ported=["base_test.c"],
        prerequisites=[
            {
                "symbol": "ext",
                "introduced_by": "0" * 40,
                "carried_by_fix": False,
                "decision": "failed",
                "evidence": "external commit",
            }
        ],
    )

    assert outcome is not None and outcome["commit_type"] == "bug-fix"
    assert outcome["test_files"] == ["base_test.c"]
    assert outcome["prerequisites"][0]["decision"] == "failed"
    assert state.triage_assessment is outcome
    assert state.ported_test_files == ["base_test.c"]
    assert state.failed_prerequisites == ["ext"]
    tracked = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD"],
        cwd=rp,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert "base_test.c" in tracked and ".gocache/x" not in tracked
    assert "pre_red_result.json" not in tracked


def test_fused_session_declares_report_paths_as_writable(tmp_path):
    """Path confinement must allow exactly the session's artifact paths.

    The fused prompt sends the agent to absolute result/report paths outside
    the worktree; the session config must declare them so the confined file
    tools can write them (and nothing else outside the worktree).
    """
    rp, fix = _repo(tmp_path)
    state = _state()
    run_dir, tracker = _tracker(tmp_path)
    seen: dict[str, list] = {}

    async def fake(claude_config, prompts, tracker=None):
        seen.setdefault("configs", []).append(claude_config)
        (Path(rp) / "base_test.c").write_text("int t;\n")
        _git(rp, "add", "-A")
        _git(rp, "commit", "-m", "test-port: TEST-1")
        _write_result(run_dir)
        return []

    with patch("auto_bug_fix.run_bug_fix.claude_run", side_effect=fake):
        outcome = _run_fused_pre_red(_config(rp, fix), _claude(rp), state, tracker)

    assert outcome is not None and outcome["commit_type"] == "bug-fix"
    configs = seen["configs"]
    assert configs, "the fused session must have run"
    extras = {Path(p).resolve() for p in (configs[0].tool_extra_paths or [])}
    assert (run_dir / "pre_red_result.json").resolve() in extras
    assert (run_dir / "fused_pre_red_report.md").resolve() in extras
    assert configs[0].tool_path_confinement is True


def _dirty_fix(rp, _fix):
    (Path(rp) / "base.c").write_text("int x = 2;\n")


def test_fused_pre_red_accepts_dist_git_test_patch(tmp_path):
    """A dist-git test port lives in a spec patch, not a test path."""
    patch = """\
diff --git a/tests/base_test.c b/tests/base_test.c
new file mode 100644
--- /dev/null
+++ b/tests/base_test.c
@@ -0,0 +1 @@
+int test_base(void) { return 0; }
"""

    def act(rp, _fix):
        (Path(rp) / "base-tests.patch").write_text(patch)
        (Path(rp) / "pkg.spec").write_text("Name: test\nPatch1: base-tests.patch\n")
        _git(rp, "add", "-A")
        _git(rp, "commit", "-m", "test-port: TEST-1")

    outcome, _rp, _fix, state = _run_session(tmp_path, act)

    assert outcome is not None
    assert state.ported_test_files == ["tests/base_test.c"]
    assert any(
        item.label == "Packaging-carried pre-RED change" for item in state.dossier.items
    )


def _cherry_pick_fix(rp, fix):
    _git(rp, "cherry-pick", fix)


def _stray_commit(rp, _fix):
    (Path(rp) / "base.c").write_text("int x = 3;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "implement the fix")


def _carried_prereq(rp, fix):
    (Path(rp) / "prereq.c").write_text("int p;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", f"prereq: {fix} x")


@pytest.mark.parametrize(
    "action,result",
    [
        (_dirty_fix, {"triage": {"test_files": []}, "tests_ported": []}),
        (_cherry_pick_fix, {}),
        (_stray_commit, {}),
        (
            _carried_prereq,
            {
                "prerequisites": lambda fix: [
                    {
                        "symbol": "x",
                        "introduced_by": fix,
                        "carried_by_fix": True,
                        "decision": "ported",
                        "evidence": "cherry-picked",
                    }
                ]
            },
        ),
    ],
    ids=["dirty-fix", "applied-fix", "stray-commit", "carried-prereq"],
)
def test_fused_pre_red_rejects_bad_session(action, result, tmp_path):
    outcome, rp, *_ = _run_session(tmp_path, action, **result)
    assert outcome is None
    target = subprocess.run(
        ["git", "rev-parse", "target"], cwd=rp, capture_output=True, text=True
    ).stdout.strip()
    assert _sha(rp) == target


def test_fused_pre_red_floor_and_adaptation(tmp_path):
    outcome, *_ = _run_session(tmp_path, tests_ported=[])
    assert outcome is None

    adapted = tmp_path / "adapted"
    adapted.mkdir()

    def act(rp, _fix):
        path = Path(rp) / "tests" / "test_adapted.py"
        path.parent.mkdir()
        path.write_text("def test_x():\n    pass\n")
        _git(rp, "add", "-A")
        _git(rp, "commit", "-m", "test-port: TEST-1")

    outcome, _, _, state = _run_session(
        adapted, act, tests_ported=["tests/test_adapted.py"]
    )
    assert outcome is not None
    assert state.ported_test_files == ["tests/test_adapted.py"]

    deleted = tmp_path / "deleted"
    deleted.mkdir()

    def setup(rp, _fix):
        (Path(rp) / "base_test.c").write_text("int t;\n")
        _git(rp, "add", "-A")
        _git(rp, "commit", "-m", "target test")

    def del_act(rp, _fix):
        (Path(rp) / "base_test.c").unlink()
        _git(rp, "add", "-A")
        _git(rp, "commit", "-m", "test-port: TEST-1")

    outcome, *_ = _run_session(deleted, del_act, setup=setup, tests_ported=[])
    assert outcome is None


def test_fused_pre_red_falls_back_without_result(tmp_path):
    def act(rp, _fix):
        (Path(rp) / "base.c").write_text("int x = 99;\n")
        _git(rp, "add", "-A")
        _git(rp, "commit", "-m", "prereq: oops")

    calls: list[int] = []
    outcome, rp, *_ = _run_session(tmp_path, act, write_result=False, calls=calls)
    assert len(calls) == 2  # one retry before the legacy fallback
    target = subprocess.run(
        ["git", "rev-parse", "target"], cwd=rp, capture_output=True, text=True
    ).stdout.strip()
    assert outcome is None and _sha(rp) == target


def _merge_repo(tmp_path):
    """mainline M1 + side S1 merged as fix F: F^1 = M1, S1 is carried by F."""
    repo = tmp_path / "merge-repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "base.c").write_text("base\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    (repo / "mainline.c").write_text("mainline\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "mainline")
    mainline = _sha(rp)
    _git(rp, "checkout", "-q", "-b", "side", base)
    (repo / "side.c").write_text("side\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "side")
    side = _sha(rp)
    _git(rp, "checkout", "-q", "main")
    _git(rp, "merge", "--no-ff", "-m", "fix", "side")
    fix = _sha(rp)
    _git(rp, "branch", "target", base)
    _git(rp, "checkout", "-q", "target")
    return rp, fix, mainline, side


def test_fused_pre_red_allows_mainline_prereq_rejects_carried_one(tmp_path):
    from auto_bug_fix.run_bug_fix import _validate_fused_pre_red

    rp, fix, mainline, side = _merge_repo(tmp_path)
    config = _config(rp, fix)
    base = _sha(rp)
    (Path(rp) / "mainline_port.c").write_text("m\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", f"prereq: {mainline} mainline")
    # Ancestor of both the fix and its first parent: mainline, may be ported.
    assert _validate_fused_pre_red(config, base) == []
    # Reachable from the fix but not from fix^1: carried by the fix diff.
    (Path(rp) / "side_port.c").write_text("s\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", f"prereq: {side} side")
    problems = _validate_fused_pre_red(config, base)
    assert any(side[:12] in p for p in problems)

    # A prereq commit may not delete production outside the prereq's diff.
    _git(rp, "reset", "--hard", base)
    (Path(rp) / "base.c").unlink()
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", f"prereq: {mainline} delete")
    problems = _validate_fused_pre_red(config, base)
    assert any("outside its diff" in p for p in problems)


def test_restore_protected_refs_undoes_branch_move(tmp_path):
    from auto_bug_fix.run_bug_fix import _protected_refs, _restore_protected_refs

    rp, fix = _repo(tmp_path)  # HEAD is attached to the target branch
    state = _state()
    state.protected_refs = _protected_refs(rp, ("target",))
    assert state.protected_refs
    original = subprocess.run(
        ["git", "rev-parse", "target"], cwd=rp, capture_output=True, text=True
    ).stdout.strip()

    (Path(rp) / "session.c").write_text("session\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "session commit")
    moved = _sha(rp)
    assert moved != original

    _restore_protected_refs(_config(rp, fix), state)

    restored = subprocess.run(
        ["git", "rev-parse", "target"], cwd=rp, capture_output=True, text=True
    ).stdout.strip()
    assert restored == original
    # HEAD keeps the session's commit, detached, with the work preserved.
    assert _sha(rp) == moved
    assert (Path(rp) / "session.c").exists()


def test_strip_session_scratch(tmp_path):
    from auto_bug_fix.run_bug_fix import _strip_session_scratch

    rp, _fix = _repo(tmp_path)
    base = _sha(rp)
    for rel in (
        "regression.diffs",
        "contrib/fuzzystrmatch/regression.out",
        "pkg/__pycache__/mod.pyc",
        "web/.nyc_output/out.json",
        ".gocache/x",
    ):
        path = Path(rp) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("out\n")
    (Path(rp) / "expected.diffs").write_text("golden\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "session")

    dropped = _strip_session_scratch(rp, base, keep={"expected.diffs"})

    assert dropped is not None
    assert set(dropped) == {
        "regression.diffs",
        "contrib/fuzzystrmatch/regression.out",
        "pkg/__pycache__/mod.pyc",
        "web/.nyc_output/out.json",
        ".gocache/x",
    }
    files = subprocess.run(
        ["git", "diff", "--name-only", base, "HEAD"],
        cwd=rp,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert files == ["expected.diffs"]
    assert not (Path(rp) / "regression.diffs").exists()
    assert (Path(rp) / "expected.diffs").exists()


def _scratch_commit(rp):
    (Path(rp) / ".gocache").mkdir()
    (Path(rp) / ".gocache" / "x").write_text("cache\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "session")


def test_strip_session_scratch_fails_closed(tmp_path):
    from auto_bug_fix import run_bug_fix as rbf

    for needle in (["reset", "--soft"], ["commit", "--no-verify"]):
        sub = tmp_path / needle[0].replace("--", "")
        sub.mkdir()
        rp, _fix = _repo(sub)
        base = _sha(rp)
        _scratch_commit(rp)
        real = rbf._run_git

        def fake(repo, args, needle=needle, real=real, **kwargs):
            if list(args[:2]) == needle:
                return MagicMock(success=False, stderr="boom", stdout="")
            return real(repo, args, **kwargs)

        with patch.object(rbf, "_run_git", side_effect=fake):
            assert rbf._strip_session_scratch(rp, base) is None


def test_pre_red_facts_classify_paths(tmp_path):
    from auto_bug_fix.run_bug_fix import _pre_red_facts

    repo = tmp_path / "facts-repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "base.c").write_text("1\n")
    (repo / "same.c").write_text("s\n")
    (repo / "moved.c").write_text("m\n")
    (repo / "gone.c").write_text("g\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    (repo / "base.c").write_text("2\n")
    (repo / "same.c").write_text("s2\n")
    (repo / "moved.c").write_text("m2\n")
    (repo / "gone.c").write_text("g2\n")
    (repo / "new.c").write_text("n\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "fix")
    fix = _sha(rp)
    _git(rp, "branch", "target", base)
    _git(rp, "checkout", "-q", "target")
    (repo / "base.c").write_text("t\n")
    (repo / "moved.c").unlink()
    (repo / "gone.c").unlink()
    (repo / "other").mkdir()
    (repo / "other" / "moved.c").write_text("m\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "target divergence")

    facts, needs_build = _pre_red_facts(rp, "target", fix)

    assert "single commit" in facts
    assert "A absent" in facts and "new.c" in facts
    assert "M diverged" in facts and "base.c" in facts
    assert "identical on target and base" in facts
    assert "M same" in facts and "same.c" in facts
    assert "M absent" in facts and "moved.c" in facts
    assert "same name on target: other/moved.c" in facts
    # gone.c has no target equivalent: a genuine missing-package candidate.
    assert needs_build is True


def test_fused_pre_red_prompt_states_all_tasks():
    from dataclasses import replace

    from auto_bug_fix.bug_fix_prompts import FusedPreRedPrompt

    base = FusedPreRedPrompt(
        context="ctx",
        fix_diff="diff",
        source_branch="main",
        target_branch="target",
        fix_commit="deadbeef",
        base_head="base",
        build_command="make",
        test_command="make test",
        seed_files=["a.go"],
        result_path="/tmp/result.json",
        report_path="/tmp/report.md",
        facts="M absent internal/linux/linux.go",
    )
    prompt = base.prompt()
    for phrase in (
        "SCOPE",
        "TESTS",
        "PREREQUISITES",
        "BOUNDARY",
        "RED VALIDITY",
        "RECORD",
        "git merge-base --is-ancestor",
        "deadbeef^1",
        "/tmp/result.json",
        "never check out",
        "Deterministic patch facts",
        "M absent internal/linux/linux.go",
        "need no prerequisite inspection",
        "At most 10 candidates",
        "Stop by ~40",
        "Run the build",
        "never port a package rename",
    ):
        assert phrase in prompt
    assert "Skip the build" in replace(base, skip_build=True).prompt()


def test_fused_check_commands_flattens_string_values():
    from auto_bug_fix.run_bug_fix import _fused_check_commands

    state = PipelineState()
    state.triage_assessment = {
        "lint_commands": "gofmt -l .",
        "verification_commands": ["make check"],
    }
    assert _fused_check_commands(state) == ["gofmt -l .", "make check"]


def test_compact_fix_overview_has_fetch_instructions(tmp_path):
    from auto_bug_fix.run_bug_fix import _compact_fix_overview

    rp, fix = _repo(tmp_path)
    overview = _compact_fix_overview(_config(rp, fix), fix)
    assert "git show" in overview
    assert "base.c" in overview
    assert len(overview) < 5000


def test_validate_fused_pre_red_checks_commit_paths(tmp_path):
    """A prefix is not evidence: test-port and leftovers commits are path-checked."""
    from auto_bug_fix.run_bug_fix import _validate_fused_pre_red

    rp, fix = _repo(tmp_path)
    config = _config(rp, fix)
    base = _sha(rp)

    Path(rp, "base.c").write_text("int x = 3;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "test-port: TEST-1")
    problems = _validate_fused_pre_red(config, base)
    assert any("test-port commit changed non-test paths" in p for p in problems)

    _git(rp, "reset", "--hard", base)
    Path(rp, "tests").mkdir()
    Path(rp, "tests", "app_test.c").write_text("t\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "test-port: TEST-1")
    assert _validate_fused_pre_red(config, base) == []

    _git(rp, "reset", "--hard", base)
    Path(rp, "base.c").write_text("int x = 4;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "fused-pre-red: leftovers")
    assert any(
        "leftovers commit changed unclaimed production paths" in p
        for p in _validate_fused_pre_red(config, base)
    )


def test_session_test_files_ignores_deletion(tmp_path):
    """Deleting a test must not satisfy the ported-test floor."""
    from auto_bug_fix.run_bug_fix import _session_test_files

    rp, _fix = _repo(tmp_path)
    test_file = Path(rp, "tests", "app_test.c")
    test_file.parent.mkdir()
    test_file.write_text("t\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "seed test")
    base = _sha(rp)
    test_file.unlink()
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "test-port: TEST-1")

    assert _session_test_files(rp, base) == []


def test_strip_keeps_tracked_scratch_named_file(tmp_path):
    """A tracked file under .gocache/ is content, not build debris."""
    from auto_bug_fix.run_bug_fix import _strip_session_scratch

    rp, _fix = _repo(tmp_path)
    cache = Path(rp, ".gocache", "x")
    cache.parent.mkdir()
    cache.write_text("old\n")
    _git(rp, "add", "-f", ".gocache/x")
    _git(rp, "commit", "-m", "tracked cache")
    base = _sha(rp)
    cache.write_text("old\nnew\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "session")

    assert _strip_session_scratch(rp, base) == []
    status = subprocess.run(
        ["git", "diff", "--name-status", base, "HEAD"],
        cwd=rp,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert status.startswith("M")


def test_fix_content_applied_counts_src_testing_as_production(tmp_path):
    """A production package named testing/ must not be treated as tests."""
    from auto_bug_fix.run_bug_fix import _fix_content_applied

    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    helper = repo / "src" / "testing" / "helpers.go"
    helper.parent.mkdir(parents=True)
    helper.write_text("v1\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    helper.write_text("v2\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "fix")
    fix = _sha(rp)
    _git(rp, "branch", "target", base)
    _git(rp, "checkout", "-q", "target")
    base_head = _sha(rp)
    helper.write_text("v2\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "already carries the fix")

    assert _fix_content_applied(rp, base_head, fix) is True


def test_declared_regression_pair_counts_as_tests(tmp_path):
    """PostgreSQL-style sql/expected pairs have no test naming pattern."""
    from auto_bug_fix.run_bug_fix import _validate_fused_pre_red

    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "base.c").write_text("int x = 1;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    (repo / "base.c").write_text("int x = 2;\n")
    sql = repo / "contrib" / "x" / "sql" / "a.sql"
    sql.parent.mkdir(parents=True)
    sql.write_text("select 1;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "fix")
    fix = _sha(rp)
    _git(rp, "branch", "target", base)
    _git(rp, "checkout", "-q", "target")
    base_head = _sha(rp)
    sql.parent.mkdir(parents=True, exist_ok=True)
    sql.write_text("select 1;\n")
    _git(rp, "add", "-f", "contrib/x/sql/a.sql")
    _git(rp, "commit", "-m", "test-port: TEST-1")

    config = _config(rp, fix)
    assert any(
        "non-test paths" in p for p in _validate_fused_pre_red(config, base_head)
    )
    assert _validate_fused_pre_red(config, base_head, {"contrib/x/sql/a.sql"}) == []


def test_fused_pre_red_retries_once_when_result_missing(tmp_path):
    """A flaked first session is retried before the legacy fallback."""
    rp, fix = _repo(tmp_path)
    state = _state()
    run_dir, tracker = _tracker(tmp_path)
    calls = []

    async def fake(claude_config, prompts, tracker=None):
        calls.append(1)
        if len(calls) == 2:
            (Path(rp) / "base_test.c").write_text("int t;\n")
            _git(rp, "add", "-A")
            _git(rp, "commit", "-m", "test-port: TEST-1")
            _write_result(run_dir)
        return []

    with patch("auto_bug_fix.run_bug_fix.claude_run", side_effect=fake):
        outcome = _run_fused_pre_red(_config(rp, fix), _claude(rp), state, tracker)

    assert len(calls) == 2
    assert outcome is not None
    assert outcome["commit_type"] == "bug-fix"


def test_pre_red_leftover_commit_is_salvaged_not_discarded(tmp_path):
    """Build artifacts committed by the session are dropped, not the session.

    A session that runs the project's build can commit files the build created.
    The validator rejects those as unclaimed production changes; the salvage
    rewinds only that one leftovers commit and restores the paths, keeping the
    session's legitimate test port.
    """
    from auto_bug_fix.run_bug_fix import (
        _salvage_pre_red_leftovers,
        _validate_fused_pre_red,
    )

    rp, fix = _repo(tmp_path)
    config = _config(rp, fix)
    base = _sha(rp)
    (Path(rp) / "tests").mkdir()
    (Path(rp) / "tests" / "test_new.py").write_text("def test_x():\n    pass\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "test-port: session")
    (Path(rp) / "artifacts").mkdir()
    (Path(rp) / "artifacts" / "Makefile").write_text("generated\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "fused-pre-red: commit remaining pre-RED changes")

    leftovers: list[str] = []
    problems = _validate_fused_pre_red(
        config, base, {"tests/test_new.py"}, leftovers=leftovers
    )
    assert problems and leftovers == ["artifacts/Makefile"]

    assert _salvage_pre_red_leftovers(config, base, leftovers)
    assert not (Path(rp) / "artifacts" / "Makefile").exists()
    assert (Path(rp) / "tests" / "test_new.py").exists()
    assert _validate_fused_pre_red(config, base) == []


def test_test_runner_entry_point_counts_as_a_test_path(tmp_path):
    """A test-port commit may carry the project's test runner.

    PHP's fix adapts run-tests.php alongside its .phpt tests; treating the
    runner as production rejected the whole pre-RED session and paid for the
    legacy fallback (measured: 1,010 s + 809 s, 9.6 M tokens).
    """
    from auto_bug_fix.run_bug_fix import _is_test_only_path

    assert _is_test_only_path("run-tests.php")
    assert _is_test_only_path("runtests.py")
    assert _is_test_only_path("run_test.sh")
    assert not _is_test_only_path("runner.c")


def test_leftovers_staging_excludes_the_in_repo_build_tree(tmp_path):
    """Build output must not enter the leftovers commit.

    glibc's session left 16,364 build paths; staging them made a huge commit
    and forced a strip. Only session source changes belong in the commit.
    """
    from auto_bug_fix.run_bug_fix import _stage_session_leftovers

    rp, fix = _repo(tmp_path)
    config = _config(rp, fix)
    config.build_dir = str(Path(rp) / "build")
    (Path(rp) / "src.c").write_text("changed\n")
    (Path(rp) / "build").mkdir()
    (Path(rp) / "build" / "Makefile").write_text("generated\n")

    _stage_session_leftovers(config)

    import subprocess

    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=rp,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "src.c" in staged
    assert "build/Makefile" not in staged


def test_prereq_commit_may_carry_a_test_runner_change(tmp_path):
    """Test-runner changes in a prereq commit are accepted, not fatal.

    rsync's port needed `runtests.sh` updated with its prerequisite; the old
    rule rejected the whole fused pre-RED session and the legacy fallback cost
    5,980 s / 21 M tokens. Test paths cannot carry production changes.
    """
    from auto_bug_fix.run_bug_fix import _validate_fused_pre_red

    rp, fix, mainline, side = _merge_repo(tmp_path)
    config = _config(rp, fix)
    base = _sha(rp)
    (Path(rp) / "mainline_port.c").write_text("m\n")
    (Path(rp) / "runtests.sh").write_text("# updated runner\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", f"prereq: {mainline} mainline")
    assert _validate_fused_pre_red(config, base) == []


def test_project_test_suite_conventions_count_as_tests(tmp_path):
    """Assertions about test paths must follow the project's own harness.

    rsync runs testsuite/*.test; a session that adapted the fix's Python tests
    into that convention had its test-port commit rejected as non-test code.
    """
    from auto_bug_fix.run_bug_fix import _is_test_only_path

    assert _is_test_only_path("testsuite/daemon-exec-metachar-refused.test")
    assert _is_test_only_path("ext/dom/tests/gh22077.phpt")
    assert _is_test_only_path("testsuite/foo_test.py")
    assert not _is_test_only_path("loadparm.c")


def test_deterministic_pre_red_ports_identical_tests_without_a_session(tmp_path):
    """A port that needs no planning skips the LLM pre-RED session.

    Target files are byte-identical to the fix's base and the fix adds a test;
    checking that test out from the fix is the exact port, and Phase 1 still
    validates RED.
    """
    from auto_bug_fix.run_bug_fix import (
        FUSED_PRE_RED_RESULT_FILE,
        _deterministic_pre_red,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "base.c").write_text("int x = 1;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    _git(rp, "branch", "target", base)
    # One fix commit: changes the production file and adds the regression test.
    (repo / "base.c").write_text("int x = 2;\n")
    (repo / "base_test.c").write_text("int t = 0;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "fix")
    fix = _sha(rp)
    _git(rp, "checkout", "-q", "target")
    config = _config(rp, fix)
    state = _state()
    state.seed = ["base.c", "base_test.c"]

    out = tmp_path / "out"
    out.mkdir()
    result_path = str(out / FUSED_PRE_RED_RESULT_FILE)
    report_path = str(out / "report.md")
    assessment = _deterministic_pre_red(
        config, state, None, _sha(rp), result_path, report_path
    )

    assert assessment is not None
    assert assessment["tests_ported"] == ["base_test.c"]
    assert (Path(rp) / "base_test.c").exists()
    assert (Path(rp) / "base.c").read_text() == "int x = 1;\n"
    assert json.loads(Path(result_path).read_text())["recommendation"] == "PROCEED"
    assert state.ported_test_files == ["base_test.c"]


def test_deterministic_pre_red_declines_when_production_diverges(tmp_path):
    from auto_bug_fix.run_bug_fix import _deterministic_pre_red

    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "base.c").write_text("int x = 1;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    _git(rp, "branch", "target", base)
    (repo / "base.c").write_text("int x = 2;\n")
    _git(rp, "commit", "-am", "fix")
    fix = _sha(rp)
    _git(rp, "checkout", "-q", "target")
    # Target diverges on the production file: the fix's hunk needs adaptation.
    (Path(rp) / "base.c").write_text("int x = 99;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "target change")
    config = _config(rp, fix)
    state = _state()
    state.seed = ["base.c"]
    out = tmp_path / "out"
    out.mkdir()
    assessment = _deterministic_pre_red(
        config, state, None, _sha(rp), str(out / "r.json"), str(out / "r.md")
    )
    assert assessment is None


def test_deterministic_pre_red_ports_a_patchable_test_over_diverged_code(tmp_path):
    """A test patch that applies cleanly is ported even when production diverged.

    Adapting production files is resolution's job; the pre-RED session exists to
    port the tests so the RED check is meaningful.
    """
    from auto_bug_fix.run_bug_fix import (
        FUSED_PRE_RED_RESULT_FILE,
        _deterministic_pre_red,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "base.c").write_text("int x = 1;\n")
    (repo / "base_test.c").write_text("int t = 0;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    _git(rp, "branch", "target", base)
    (repo / "base.c").write_text("int x = 2;\n")
    (repo / "base_test.c").write_text("int t = 1;\n")
    _git(rp, "commit", "-am", "fix")
    fix = _sha(rp)
    _git(rp, "checkout", "-q", "target")
    (repo / "base.c").write_text("int x = 99;\n")  # diverged production file
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "target change")
    config = _config(rp, fix)
    state = _state()
    state.seed = ["base.c", "base_test.c"]
    out = tmp_path / "out"
    out.mkdir()
    assessment = _deterministic_pre_red(
        config,
        state,
        None,
        _sha(rp),
        str(out / FUSED_PRE_RED_RESULT_FILE),
        str(out / "r.md"),
    )
    assert assessment is not None
    assert assessment["tests_ported"] == ["base_test.c"]
    assert (Path(rp) / "base_test.c").read_text() == "int t = 1;\n"
    assert (Path(rp) / "base.c").read_text() == "int x = 99;\n"


def test_fused_result_reader_salvages_trailing_prose(tmp_path):
    """A valid object followed by prose is still the session's result."""
    from auto_bug_fix.run_bug_fix import _read_fused_result

    p = tmp_path / "r.json"
    p.write_text('{"triage": {"estimated_difficulty": "EASY"}}\n\nDone: see report.\n')
    assert _read_fused_result(str(p)) == {"triage": {"estimated_difficulty": "EASY"}}


def test_standalone_test_programs_are_tests() -> None:
    """rsync's t_*.c are test programs (CHECK_PROGS), not production code."""
    from auto_bug_fix.run_bug_fix import _is_test_only_path

    assert _is_test_only_path("t_stub.c")
    assert _is_test_only_path("t_acl.c")
    assert not _is_test_only_path("timer.c")


def test_strip_session_scratch_drops_the_in_repo_build_tree(tmp_path):
    """Build output under config.build_dir never reaches the candidate patch.

    glibc's build/Makefile and build/Versions.* do not match the generic
    scratch names, and one session committed 16,497 of them.
    """
    from auto_bug_fix.run_bug_fix import _strip_session_scratch

    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "src.c").write_text("one\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    (repo / "build").mkdir()
    (repo / "build" / "Makefile").write_text("generated\n")
    (repo / "src.c").write_text("two\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "session")

    dropped = _strip_session_scratch(rp, base, keep=set(), build_dir="build")

    assert dropped == ["build/Makefile"]
    files = subprocess.run(
        ["git", "diff", "--name-only", base, "HEAD"],
        cwd=rp,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert files == ["src.c"]
    assert not (repo / "build" / "Makefile").exists()


def test_strip_session_scratch_drops_a_conventional_build_tree(tmp_path):
    """A session's `git add -A` must not commit build/ output into the port."""
    from auto_bug_fix.run_bug_fix import _strip_session_scratch

    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "src.c").write_text("one\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    (repo / "build").mkdir()
    (repo / "build" / "Makefile").write_text("generated\n")
    (repo / "src.c").write_text("two\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "session")

    dropped = _strip_session_scratch(rp, base)
    assert dropped == ["build/Makefile"]
    files = subprocess.run(
        ["git", "diff", "--name-only", base, "HEAD"],
        cwd=rp,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert files == ["src.c"]


def _lane_repo(tmp_path):
    """The verbatim-port repo from the ports-identical-tests test."""
    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "base.c").write_text("int x = 1;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    _git(rp, "branch", "target", base)
    (repo / "base.c").write_text("int x = 2;\n")
    (repo / "base_test.c").write_text("int t = 0;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "fix")
    fix = _sha(rp)
    _git(rp, "checkout", "-q", "target")
    return rp, fix, _sha(rp)


def test_deterministic_pre_red_declines_without_a_test_command(tmp_path):
    """No test command means Phase 1 cannot validate RED: run the session."""
    rp, fix, head = _lane_repo(tmp_path)
    config = _config(rp, fix)
    config.test_command = ""
    from auto_bug_fix.run_bug_fix import (
        FUSED_PRE_RED_RESULT_FILE,
        _deterministic_pre_red,
    )

    state = _state()
    state.seed = ["base.c", "base_test.c"]
    out = tmp_path / "out"
    out.mkdir()
    assert (
        _deterministic_pre_red(
            config,
            state,
            None,
            head,
            str(out / FUSED_PRE_RED_RESULT_FILE),
            str(out / "report.md"),
        )
        is None
    )


def test_deterministic_pre_red_declines_on_foreign_staged_change(tmp_path):
    """A pre-existing staged change must not ride along under test-port:."""
    rp, fix, head = _lane_repo(tmp_path)
    (Path(rp) / "stowaway.c").write_text("int stowaway;\n")
    _git(rp, "add", "stowaway.c")
    state = _state()
    state.seed = ["base.c", "base_test.c"]
    from auto_bug_fix.run_bug_fix import (
        FUSED_PRE_RED_RESULT_FILE,
        _deterministic_pre_red,
    )

    out = tmp_path / "out"
    out.mkdir()
    assert (
        _deterministic_pre_red(
            _config(rp, fix),
            state,
            None,
            head,
            str(out / FUSED_PRE_RED_RESULT_FILE),
            str(out / "report.md"),
        )
        is None
    )
    # The stowaway was not committed under the test-port label.
    import subprocess

    log = subprocess.run(
        ["git", "log", "--oneline"], cwd=rp, capture_output=True, text=True
    ).stdout
    assert "test-port:" not in log
    # The decline is transactional: the pre-existing staged set is intact
    # and the lane's test-port staging left nothing behind.
    staged = subprocess.run(
        ["git", "diff", "--name-only", "--cached"],
        cwd=rp,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert staged == ["stowaway.c"]
    assert not (Path(rp) / "base_test.c").exists()


def test_deterministic_pre_red_labels_commit_type_bug_fix(tmp_path):
    """The lane ports regression tests, so Phase 1 must treat the port as a
    bug fix: a passing RED check defers to Phase 1.5, it is not waived."""
    from auto_bug_fix.run_bug_fix import (
        FUSED_PRE_RED_RESULT_FILE,
        _deterministic_pre_red,
    )

    rp, fix, head = _lane_repo(tmp_path)
    state = _state()
    state.seed = ["base.c", "base_test.c"]
    out = tmp_path / "out"
    out.mkdir()
    assessment = _deterministic_pre_red(
        _config(rp, fix),
        state,
        None,
        head,
        str(out / FUSED_PRE_RED_RESULT_FILE),
        str(out / "report.md"),
    )
    assert assessment is not None
    assert assessment["commit_type"] == "bug-fix"
    # The classification must reach Phase 1's RED deferral: a ported test
    # that passes on the target sets red_passed_output for Phase 1.5.
    from auto_bug_fix.run_bug_fix import _BUGFIX_TYPES

    assert assessment["commit_type"].lower() in _BUGFIX_TYPES


def test_deterministic_pre_red_declines_and_rolls_back_a_partial_patch(tmp_path):
    """A mid-loop patch failure must leave the tree exactly as it was.

    The first test patch applies, the second does not; the lane declines and
    must restore the already-applied file and the index.
    """
    from auto_bug_fix.run_bug_fix import (
        FUSED_PRE_RED_RESULT_FILE,
        _deterministic_pre_red,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "prod.c").write_text("int p = 1;\n")
    (repo / "t1.c").write_text("int a = 1;\nint b = 2;\n")
    (repo / "t2.c").write_text("int x = 1;\nint y = 2;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    _git(rp, "branch", "target", base)
    # Fix: production change plus two test changes.
    (repo / "prod.c").write_text("int p = 2;\n")
    (repo / "t1.c").write_text("int a = 11;\nint b = 2;\n")
    (repo / "t2.c").write_text("int x = 11;\nint y = 2;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "fix")
    fix = _sha(rp)
    _git(rp, "checkout", "-q", "target")
    # Diverged target: production (so not verbatim), t1 still appliable,
    # t2 with its context line removed so the patch cannot apply.
    (repo / "prod.c").write_text("int p = 99;\n")
    (repo / "t1.c").write_text("int a = 1;\nint b = 22;\n")
    (repo / "t2.c").write_text("int x = 1;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "target divergence")
    head = _sha(rp)

    config = _config(rp, fix)
    state = _state()
    state.seed = ["prod.c", "t1.c", "t2.c"]
    out = tmp_path / "out"
    out.mkdir()
    assert (
        _deterministic_pre_red(
            config,
            state,
            None,
            head,
            str(out / FUSED_PRE_RED_RESULT_FILE),
            str(out / "report.md"),
        )
        is None
    )
    # Transactional: both test files and the index are back to the target.
    assert (repo / "t1.c").read_text() == "int a = 1;\nint b = 22;\n"
    assert (repo / "t2.c").read_text() == "int x = 1;\n"
    import subprocess

    staged = subprocess.run(
        ["git", "diff", "--name-only", "--cached"],
        cwd=rp,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert staged == []
    assert _sha(rp) == head


def test_deterministic_pre_red_rolls_back_on_a_rename_decline(tmp_path):
    """A mid-loop rename decline must restore an already-applied patch.

    The first test's patch applies; the second path is a rename with
    target-side bytes, which declines — after mutations began.
    """
    from auto_bug_fix.run_bug_fix import (
        FUSED_PRE_RED_RESULT_FILE,
        _deterministic_pre_red,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    rp = str(repo)
    _git(rp, "init", "-b", "main")
    _git(rp, "config", "user.name", "t")
    _git(rp, "config", "user.email", "t@t")
    (repo / "prod.c").write_text("int p = 1;\n")
    (repo / "t1.c").write_text("int a = 1;\nint b = 2;\n")
    (repo / "old.c").write_text("int old = 1;\n")
    _git(rp, "add", ".")
    _git(rp, "commit", "-m", "base")
    base = _sha(rp)
    _git(rp, "branch", "target", base)
    # Fix: production change, a test change, and a rename of old.c -> new.c.
    (repo / "prod.c").write_text("int p = 2;\n")
    (repo / "t1.c").write_text("int a = 11;\nint b = 2;\n")
    (repo / "new.c").write_text("int old = 1;\n")
    _git(rp, "add", "-A")
    _git(rp, "rm", "-q", "old.c")
    _git(rp, "commit", "-m", "fix")
    fix = _sha(rp)
    _git(rp, "checkout", "-q", "target")
    # Diverged target: production (not verbatim), t1 appliable, and the
    # rename's new path already exists on the target with different bytes.
    (repo / "prod.c").write_text("int p = 99;\n")
    (repo / "t1.c").write_text("int a = 1;\nint b = 22;\n")
    (repo / "new.c").write_text("int target-side = 1;\n")
    _git(rp, "add", "-A")
    _git(rp, "commit", "-m", "target divergence")
    head = _sha(rp)

    config = _config(rp, fix)
    state = _state()
    state.seed = ["prod.c", "t1.c", "new.c"]
    out = tmp_path / "out"
    out.mkdir()
    assert (
        _deterministic_pre_red(
            config,
            state,
            None,
            head,
            str(out / FUSED_PRE_RED_RESULT_FILE),
            str(out / "report.md"),
        )
        is None
    )
    # Transactional: the applied t1 patch and the index are restored.
    assert (repo / "t1.c").read_text() == "int a = 1;\nint b = 22;\n"
    import subprocess

    staged = subprocess.run(
        ["git", "diff", "--name-only", "--cached"],
        cwd=rp,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert staged == []
    assert _sha(rp) == head
