# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

import argparse

import pytest

from auto_bug_fix import cli as amalgamator_cli
from auto_bug_fix import run_bug_fix
from auto_bug_fix.config_loader import TargetSpec


def _args(**kwargs):
    """Build argparse.Namespace-like object for _config_dict_from_flags."""
    defaults = {
        "repo": None,
        "commit": None,
        "patch": None,
        "target": None,
        "source_branch": None,
        "build": None,
        "test": None,
        "lint": None,
        "file_check_command": None,
        "issue_id": None,
        "bug_description": None,
        "workdir": None,
        "build_subdir": None,
        "model": None,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def test_config_dict_from_flags_single_target():
    ns = _args(
        repo=".",
        commit="abc123def456",
        target=["origin/release-1.0"],
        build="make -j",
        test="make check",
    )
    cfg = run_bug_fix._config_dict_from_flags(ns)
    assert cfg["repository"]["source_path"] == "."
    assert cfg["branches"]["target"] == "origin/release-1.0"
    assert "targets" not in cfg["branches"]
    assert cfg["fix"]["commit"] == "abc123def456"
    assert cfg["build"]["command"] == "make -j"
    assert cfg["build"]["test_command"] == "make check"
    assert cfg["issue_id"] == "abc123def456-to-release-1.0"


def test_config_dict_from_flags_multi_target():
    ns = _args(
        repo=".",
        commit="abc123def456",
        target=["origin/release-1.0", "origin/release-1.1"],
    )
    cfg = run_bug_fix._config_dict_from_flags(ns)
    assert cfg["branches"]["targets"] == ["origin/release-1.0", "origin/release-1.1"]
    assert "target" not in cfg["branches"]
    assert "origin/release-1.0" in cfg["bug_description"]
    assert "origin/release-1.1" in cfg["bug_description"]


def test_repeatable_target_cli_parsing():
    parser = amalgamator_cli._build_parser()
    args = parser.parse_args(
        [
            "backport",
            "--repo",
            ".",
            "--commit",
            "abc123",
            "--target",
            "origin/release-1.0",
            "--target",
            "origin/release-1.1",
        ]
    )
    assert args.target == ["origin/release-1.0", "origin/release-1.1"]
    assert args.repo == "."
    assert args.commit == "abc123"


def test_cli_backport_help_includes_new_flags():
    import contextlib
    import io

    parser = amalgamator_cli._build_parser()
    # Top-level help does not list subcommand options; check backport subhelp.
    help_text = parser.format_help()
    # Need backport-specific help
    with contextlib.suppress(SystemExit):
        parser.parse_args(["backport", "--help"])
    # Directly inspect backport parser by formatting subparser help
    for action in parser._subparsers._group_actions[0].choices.values():  # type: ignore[attr-defined]
        if action.prog.endswith("backport"):
            help_text = action.format_help()
            break
    assert "--target" in help_text
    assert "--dry-run" in help_text
    assert io.StringIO  # keep import used


def test_run_bug_fix_help_includes_new_flags(capsys):
    with pytest.raises(SystemExit) as exc:
        run_bug_fix.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr()
    assert "--target" in out.out
    assert "--dry-run" in out.out


def test_dry_run_exits_zero_and_no_llm(tmp_path, monkeypatch, capsys):
    fake_targets = [TargetSpec(branch="origin/release-1.0")]
    from auto_bug_fix.bug_fix_config import BugFixConfig

    fake_config = BugFixConfig(
        repo_path=str(tmp_path),
        build_dir=str(tmp_path),
        source_branch="origin/main",
        target_branch="origin/release-1.0",
        source_fix_commit="abc123def456",
        bug_description="test",
        issue_id="test-id",
        build_command="make",
        test_command="make check",
    )
    from auto_bug_fix.claude_utils import BugFixClaudeConfig

    fake_claude = BugFixClaudeConfig(
        model="claude-sonnet-4-6",
        allowed_tools=[],
        perm_mode="acceptEdits",
        cwd=str(tmp_path),
    )

    def fake_loader(config_dict, config_dir="", models_path=None):
        return fake_targets, fake_config, fake_claude, str(tmp_path), str(tmp_path)

    monkeypatch.setattr(
        "auto_bug_fix.config_loader.load_multi_target_config_from_dict", fake_loader
    )

    called = {"run_targets": False}

    def fake_run_targets(*a, **kw):
        called["run_targets"] = True
        return []

    monkeypatch.setattr(run_bug_fix, "run_targets", fake_run_targets)
    monkeypatch.setattr(
        run_bug_fix.subprocess,
        "run",
        lambda *a, **kw: type("R", (), {"returncode": 0, "stderr": "", "stdout": ""})(),
    )
    monkeypatch.chdir(tmp_path)

    rc = run_bug_fix.main(
        [
            "--repo",
            str(tmp_path),
            "--commit",
            "abc123def456",
            "--target",
            "origin/release-1.0",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not called["run_targets"]
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "repo:" in out
    assert "targets:" in out
    # Effective YAML should exist in tmp_path/runs
    effective = list((tmp_path / "runs").glob("*/case.effective.yaml"))
    assert effective, "effective YAML not emitted"


def test_cli_forwards_to_run_bug_fix(monkeypatch):
    called = {}

    def fake_backport(argv):
        called["argv"] = argv
        return 0

    monkeypatch.setattr("auto_bug_fix.run_bug_fix.main", fake_backport)
    rc = amalgamator_cli.main(
        [
            "backport",
            "--repo",
            ".",
            "--commit",
            "abc123",
            "--target",
            "origin/release-1.0",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert "--repo" in called["argv"]
    assert "--commit" in called["argv"]
    assert "--target" in called["argv"]
    assert "--dry-run" in called["argv"]


def test_mixing_file_and_flags_errors():
    with pytest.raises(SystemExit) as exc:
        run_bug_fix.main(
            [
                "my-backport/case.yaml",
                "--commit",
                "abc123",
                "--target",
                "origin/release-1.0",
            ]
        )
    assert exc.value.code == 2


def test_commit_and_patch_mutually_exclusive():
    with pytest.raises(SystemExit) as exc:
        run_bug_fix.main(
            ["--commit", "abc", "--patch", "p.patch", "--target", "origin/release-1.0"]
        )
    assert exc.value.code == 2
