# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unified ``amalgamator`` console entry point.

Dispatches to subcommands that delegate to the existing pipeline mains:

* ``amalgamator backport`` → :mod:`auto_bug_fix.run_bug_fix`
* ``amalgamator scan`` → :mod:`backport_scanner.run_scanner`
* ``amalgamator generate-config`` → :mod:`backport_scanner.generate_config`
* ``amalgamator dossier`` → :mod:`auto_bug_fix.dossier_human`

Direct hyphenated entry points (``amalgamator-backport`` etc.) are wired in
``pyproject.toml`` straight to the original mains. This module is the unified
``amalgamator`` dispatcher that behaves identically for ``backport``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("amalgamator")
    except Exception:
        pass
    # Fallback: read pyproject.toml version when not installed.
    try:
        import tomllib

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with open(pyproject, "rb") as f:
            data = tomllib.load(f)
        return str(data.get("project", {}).get("version", "0.0.0"))
    except Exception:
        return "0.0.0"


def _add_backport_flags(parser: argparse.ArgumentParser) -> None:
    """Add no-YAML backport flags (shared between cli.py and run_bug_fix.py)."""
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        metavar="case.yaml",
        help="Pipeline YAML/JSON configuration",
    )
    parser.add_argument(
        "--repo", dest="repo", help="Repository path (alias: --source-path)"
    )
    parser.add_argument("--source-path", dest="repo", help=argparse.SUPPRESS)
    parser.add_argument("--commit", dest="commit", help="Fix commit SHA")
    parser.add_argument("--patch", dest="patch", help="Path to patch file")
    parser.add_argument(
        "--target",
        dest="target",
        action="append",
        default=None,
        help="Target branch (repeatable for multi-target)",
    )
    parser.add_argument("--source-branch", dest="source_branch", help="Source branch")
    parser.add_argument("--source", dest="source_branch", help=argparse.SUPPRESS)
    parser.add_argument("--build", dest="build", help="Build command")
    parser.add_argument("--test", dest="test", help="Test command")
    parser.add_argument("--lint", dest="lint", help="Lint command")
    parser.add_argument("--file-check-command", dest="file_check_command")
    parser.add_argument("--issue-id", dest="issue_id", help="Issue identifier")
    parser.add_argument("--bug-description", dest="bug_description")
    parser.add_argument("--workdir", dest="workdir", help="Worktree directory")
    parser.add_argument("--build-subdir", dest="build_subdir")
    parser.add_argument(
        "--model", dest="model", help="Model profile id or bare model name"
    )
    parser.add_argument(
        "--models",
        metavar="PATH",
        help="Explicit model registry (overrides discovery)",
    )
    parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Validate config and print plan without running LLM",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amalgamator",
        description="Amalgamator \u2014 git-first backport and scanner",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=_version(),
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=False)

    # backport — full pipeline (legacy: python -m auto_bug_fix.run_bug_fix)
    p_backport = subparsers.add_parser(
        "backport",
        help="Run the backport pipeline (full Phase 0-5)",
        description=(
            "Run the backport pipeline. Preferred entry point for "
            "``python -m auto_bug_fix.run_bug_fix <case.yaml>``."
        ),
    )
    _add_backport_flags(p_backport)

    # scan — backport scanner
    p_scan = subparsers.add_parser(
        "scan",
        help="Scan refs for a missing fix",
        description="Scan repo branches to identify which need a bug fix backported.",
    )
    p_scan.add_argument(
        "--config",
        "-c",
        required=True,
        type=Path,
        help="Path to YAML scan config file (supports branches and/or tags)",
    )
    p_scan.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Path to save JSON report (optional)",
    )
    p_scan.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    p_scan.add_argument(
        "--models",
        type=Path,
        help="Explicit model registry (overrides discovery)",
    )

    # generate-config — scanner → backport case generation
    p_gen = subparsers.add_parser(
        "generate-config",
        help="Generate or update auto_bug_fix YAML configs from scan results",
        description=(
            "Generate or update auto_bug_fix YAML configs from branch scan results."
        ),
    )
    p_gen.add_argument(
        "--config",
        "-c",
        required=True,
        type=Path,
        help="Path to scan config YAML (same format as run_scanner)",
    )
    p_gen.add_argument(
        "--mode",
        "-m",
        required=True,
        choices=["generate", "add", "verify"],
        help="generate=create YAMLs from scratch, add=append branches, verify=check existing",
    )
    p_gen.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("./generated"),
        help="Directory to write generated YAMLs (generate mode only)",
    )
    p_gen.add_argument(
        "--existing-yaml",
        "-e",
        type=Path,
        help="Existing auto_bug_fix YAML to update (add/verify modes)",
    )

    # dossier — deterministic dossier_human.md rendering
    p_dossier = subparsers.add_parser(
        "dossier",
        help="Render dossier_human.md from dossier.md",
        description=(
            "Render a deterministic dossier_human.md review view from an "
            "existing dossier.md. No LLM is involved."
        ),
    )
    p_dossier.add_argument(
        "dossier",
        type=Path,
        help="Path to dossier.md",
    )
    p_dossier.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output path (default: dossier_human.md beside the dossier).",
    )
    p_dossier.add_argument(
        "--tracker",
        type=Path,
        help="Optional tracker JSON; supplies outcome and gate values.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``amalgamator`` console script."""
    parser = _build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.subcommand is None:
        parser.print_help(sys.stderr)
        sys.exit(2)

    if args.subcommand == "backport":
        from auto_bug_fix.run_bug_fix import main as backport_main

        raw = argv if argv is not None else sys.argv[1:]
        try:
            idx = raw.index("backport")
            forward = raw[idx + 1 :]
        except ValueError:
            forward = []
        return backport_main(forward)

    if args.subcommand == "scan":
        from backport_scanner.run_scanner import main as scan_main

        delegate = ["--config", str(args.config)]
        if args.output is not None:
            delegate.extend(["--output", str(args.output)])
        if args.verbose:
            delegate.append("--verbose")
        if args.models is not None:
            delegate.extend(["--models", str(args.models)])
        return scan_main(delegate)  # type: ignore[func-returns-value]

    if args.subcommand == "generate-config":
        from backport_scanner.generate_config import main as gen_main

        delegate = ["--config", str(args.config), "--mode", args.mode]
        if args.output_dir is not None:
            delegate.extend(["--output-dir", str(args.output_dir)])
        if args.existing_yaml is not None:
            delegate.extend(["--existing-yaml", str(args.existing_yaml)])
        return gen_main(delegate)  # type: ignore[func-returns-value]

    if args.subcommand == "dossier":
        from auto_bug_fix.dossier_human import main as dossier_main

        delegate = [str(args.dossier)]
        if args.output is not None:
            delegate.extend(["--output", str(args.output)])
        if args.tracker is not None:
            delegate.extend(["--tracker", str(args.tracker)])
        return dossier_main(delegate)

    parser.print_help(sys.stderr)
    sys.exit(2)


# Shim entry points for direct hyphenated console scripts — kept for
# completeness. The installed ``amalgamator-backport`` etc. point directly
# to the original mains via ``[project.scripts]``, but these shims behave
# identically and are available for programmatic use.


def main_backport(argv: list[str] | None = None) -> int:
    """Shim: delegate directly to :func:`auto_bug_fix.run_bug_fix.main`."""

    from auto_bug_fix.run_bug_fix import main as backport_main

    return backport_main(argv)


def main_scan(argv: list[str] | None = None) -> int:  # type: ignore[no-redef]
    """Shim: delegate directly to :func:`backport_scanner.run_scanner.main`."""

    from backport_scanner.run_scanner import main as scan_main

    result = scan_main(argv)
    return int(result) if result is not None else 0


def main_dossier(argv: list[str] | None = None) -> int:
    """Shim: delegate directly to :func:`auto_bug_fix.dossier_human.main`."""

    from auto_bug_fix.dossier_human import main as dossier_main

    return dossier_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
