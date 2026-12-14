# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Turbo conflict-resolution entry point.

Usage:
    python -m auto_bug_fix.run_turbo --repo /path/to/repo \
        --model openai/model-name --write

The command resolves an existing conflicted worktree, or cherry-picks
``--fix`` first.  It writes files only when every conflict in a file has a
validated replacement.  ``--fix`` mutates the repository (it can create a
commit or leave the tree mid-cherry-pick), so it is only allowed with
``--write``.  Build and test verification remain the caller's responsibility;
this path is about producing a clean, reviewable conflict resolution quickly.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from auto_bug_fix.turbo.resolver import output_token_cap
from auto_bug_fix.turbo.runner import resolve_repository


def _make_completer(
    model: str,
    *,
    api_base: str = "",
    api_key_file: str = "",
    profile=None,
):
    from common import llm_client

    api_key = None
    if api_key_file:
        api_key = Path(api_key_file).expanduser().read_text(encoding="utf-8").strip()
    if profile is None:
        llm_client.configure(
            api_base=api_base or None,
            api_key=api_key,
        )

    def complete(prompt: str) -> str:
        result = llm_client.completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            profile=profile,
            max_tokens=output_token_cap(prompt),
            timeout=600,
        )
        return result.text

    return complete


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve Git conflicts with the turbo path."
    )
    parser.add_argument(
        "--repo",
        default=".",
        help="Git repository or worktree to resolve (default: current directory)",
    )
    parser.add_argument(
        "--fix",
        default="",
        help="Cherry-pick this commit before resolving conflicts",
    )
    parser.add_argument(
        "--model",
        default="",
        help=("LiteLLM model name (required unless --models supplies a profile)"),
    )
    parser.add_argument(
        "--models",
        default="",
        help="Optional models.yaml registry; uses the same profiles as the pipeline",
    )
    parser.add_argument(
        "--profile",
        default="",
        help="Profile id in --models (default: the registry's default profile)",
    )
    parser.add_argument(
        "--api-base",
        default="",
        help="Optional OpenAI-compatible API base for a bare --model",
    )
    parser.add_argument(
        "--api-key-file",
        default="",
        help=(
            "Optional API key file for a bare --model; use --models for "
            "providers other than openai/"
        ),
    )
    parser.add_argument(
        "--context-lines",
        type=int,
        default=3,
        help="Lines of surrounding context to preserve (default: 3)",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help=(
            "Write resolved files and stage them; without this flag an existing "
            "conflict is only diagnosed (dry run)"
        ),
    )
    parser.add_argument(
        "--no-locator",
        action="store_true",
        help="Skip deterministic exact-context relocation",
    )
    parser.add_argument(
        "--no-mechanical",
        action="store_true",
        help="Skip whole-file mechanical re-application when --fix is used",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first file that cannot be resolved",
    )
    parser.add_argument("--json", action="store_true", help="Emit a JSON summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.fix and not args.write:
        parser.error(
            "--fix mutates the repository (it may create a commit or leave a "
            "cherry-pick in progress); pass --write, or resolve an existing "
            "conflicted worktree without --fix"
        )
    if args.profile and not args.models:
        parser.error("--profile requires --models")
    if args.models and (args.api_base or args.api_key_file):
        parser.error(
            "--api-base/--api-key-file cannot be combined with --models; "
            "put the endpoint and key in the selected registry profile"
        )

    profile = None
    model = args.model
    if args.models:
        from common.model_registry import RegistryError, load_registry

        try:
            registry = load_registry(Path(args.models))
            profile = registry.resolve(args.profile or None)
        except (OSError, RegistryError) as exc:
            parser.error(str(exc))
        model = profile.model
    elif not model:
        parser.error("--model is required unless --models supplies a profile")
    if args.api_key_file and profile is None and not model.startswith("openai/"):
        print(
            "warning: --api-key-file/--api-base apply to bare openai/ models; "
            "pass --models to supply credentials for another provider",
            file=sys.stderr,
        )

    complete = _make_completer(
        model,
        api_base=args.api_base,
        api_key_file=args.api_key_file,
        profile=profile,
    )
    run = resolve_repository(
        args.repo,
        complete,
        fix=args.fix,
        model=model,
        context_lines=args.context_lines,
        write=args.write,
        use_locator=not args.no_locator,
        use_mechanical=not args.no_mechanical,
        stop_on_failure=args.fail_fast,
    )

    if args.json:
        print(json.dumps(run.as_dict(), indent=2))
    else:
        print(f"turbo: {run.repo}")
        if run.fix:
            print(f"  fix: {run.fix}")
        print(f"  mode: {'write' if run.dry_run is False else 'dry-run'}")
        if run.error:
            print(f"  error: {run.error}")
        if run.clean:
            print("  no conflicts; nothing to resolve")
        for item in run.files:
            detail = f"  {item.status:10} {item.path}"
            if item.conflicts:
                detail += f" ({item.conflicts} conflict(s))"
            if item.mechanical_rung:
                detail += f" [{item.mechanical_rung}]"
            if item.error:
                detail += f" — {item.error}"
            print(detail)
        print(f"  result: {'ok' if run.ok else 'incomplete'}")

    return 0 if run.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
