# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fast conflict-resolution entry point.

Usage:
    python -m auto_bug_fix.run_super_fast --repo /path/to/repo \
        --model openai/model-name --write

The command resolves an existing conflicted worktree, or cherry-picks
``--fix`` first.  It writes files only when every conflict in a file has a
validated replacement.  Build and test verification remain the caller's
responsibility; this path is about producing a clean, reviewable conflict
resolution quickly.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from auto_bug_fix.super_fast.runner import resolve_repository


def _make_completer(
    model: str,
    *,
    api_base: str = "",
    api_key_file: str = "",
):
    from common import llm_client

    api_key = None
    if api_key_file:
        api_key = Path(api_key_file).expanduser().read_text(encoding="utf-8").strip()
    llm_client.configure(
        api_base=api_base or None,
        api_key=api_key,
    )

    def complete(prompt: str) -> str:
        result = llm_client.completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=8192,
        )
        return result.text

    return complete


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve Git conflicts with a fast, validated path."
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
        required=True,
        help="LiteLLM model name to use for conflicts that relocation cannot solve",
    )
    parser.add_argument(
        "--api-base", default="", help="Optional OpenAI-compatible API base"
    )
    parser.add_argument(
        "--api-key-file",
        default="",
        help="Optional file containing the API key",
    )
    parser.add_argument(
        "--context-lines",
        type=int,
        default=3,
        help="Lines of surrounding context to preserve (default: 3)",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.6,
        help="Minimum context similarity for relocation (default: 0.6)",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write resolved files and stage them; without this flag the run is a dry run",
    )
    parser.add_argument(
        "--no-locator",
        action="store_true",
        help="Skip deterministic hunk relocation",
    )
    parser.add_argument(
        "--no-mechanical",
        action="store_true",
        help="Skip whole-file mechanical re-application when --fix is used",
    )
    parser.add_argument("--json", action="store_true", help="Emit a JSON summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    complete = _make_completer(
        args.model,
        api_base=args.api_base,
        api_key_file=args.api_key_file,
    )
    run = resolve_repository(
        args.repo,
        complete,
        fix=args.fix,
        model=args.model,
        context_lines=args.context_lines,
        min_similarity=args.min_similarity,
        write=args.write,
        use_locator=not args.no_locator,
        use_mechanical=not args.no_mechanical,
    )

    if args.json:
        print(json.dumps(run.as_dict(), indent=2))
    else:
        print(f"super-fast: {run.repo}")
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
