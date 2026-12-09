# Super-fast conflict resolution

`super-fast` is a small, standalone path for getting a conflicted worktree to
a clean, reviewable state quickly. It is deliberately narrower than the full
backport pipeline:

1. parse `diff3` conflicts into structured sides and hunks;
2. try a deterministic whole-file re-apply when a fix commit is supplied;
3. try to relocate and splice each incoming hunk when context has drifted;
4. ask a model for one small, validated replacement per remaining conflict;
5. write a file only when **every** conflict in that file is valid.

It does not build, test, commit, push, or claim semantic equivalence. Those
remain the caller's responsibility.

The package also backs the pipeline's `advanced.super_fast: true` mode. There,
the pipeline skips Phase 0 through Phase 1.5, starts at the cherry-pick, runs
the mechanical pass and this fast resolver, then runs build/test. A failed
build enters the bounded Phase 4a repair loop on the fast candidate itself; only
a failed repair resets to the frozen base and uses the established resolver.
Either path continues through the normal Phase 3a.1/3a.2, Phase 4, Phase 4.5
and Phase 5 steps.

## Requirements

- Git configured with the `diff3` conflict style:
  ```bash
  git config merge.conflictStyle diff3
  ```
- A repository or worktree that is already conflicted, or a commit to apply
  with `--fix`.

## Usage

Resolve an existing conflict:

```bash
python -m auto_bug_fix.run_super_fast \
  --repo /path/to/repo \
  --model openai/model-name \
  --write
```

Apply a fix first, then resolve:

```bash
python -m auto_bug_fix.run_super_fast \
  --repo /path/to/repo \
  --fix <commit> \
  --model openai/model-name \
  --write
```

Without `--write` the command is a dry run: it parses, relocates, calls the
model, validates, and reports, but does not touch the working tree or index.

Useful options:

| Option | Meaning |
|---|---|
| `--context-lines` | Lines of surrounding context to preserve (default 3) |
| `--min-similarity` | Minimum similarity for hunk relocation (default 0.6) |
| `--no-locator` | Skip deterministic relocation |
| `--no-mechanical` | Skip whole-file re-application when `--fix` is used |
| `--json` | Machine-readable summary |

## Modules

- `conflict.py` — `diff3` parser, `Conflict`/`Hunk` model, resolution
  validation, replacement application.
- `locator.py` — unified-patch parser, context matching, ambiguous-match
  rejection, bottom-up hunk application.
- `resolver.py` — per-conflict prompt, strict result extraction, validation,
  batch application.
- `runner.py` — worktree orchestration: unmerged discovery, optional
  cherry-pick, mechanical step, relocation, per-conflict resolution, staging.

## Safety properties

- A file is never partially written: one invalid conflict leaves the whole file
  untouched.
- A candidate is rejected when it does not preserve the head/tail context, is
  unchanged, looks like a patch, or still contains conflict markers.
- Relocation refuses low-similarity and ambiguous matches instead of guessing.
- Binary or unreadable files are reported and skipped.
- The command does not commit. Review `git diff --cached` before continuing.

## Known limits

- No build or test oracle is run by this path.
- The parser expects `diff3` markers; merge-style markers are rejected.
- Relocation is line-based; cross-file moves and build-system prerequisites
  remain outside this layer.
- A model call is still required for conflicts that are not locally
  relocatable.
