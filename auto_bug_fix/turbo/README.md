# Turbo conflict resolution

`turbo` is a small, standalone path for getting a conflicted worktree to
a clean, reviewable state quickly. It is deliberately narrower than the full
backport pipeline:

1. normalize conflicts to `diff3` style when Git used the default style;
2. parse the three sides into structured conflicts and hunks;
3. try a deterministic whole-file re-apply when a fix commit is supplied;
4. relocate a hunk only when its context is an exact byte-for-byte match, and
   splice only the fix's changed lines;
5. ask a model for one small, validated replacement per remaining conflict;
6. write a file only when **every** conflict in that file is valid.

The resolver itself does not build, test, commit, push, or claim semantic
equivalence. Those remain the caller's responsibility. (`--fix` may create a
clean cherry-pick commit or leave a conflicting pick in progress; that is the
Git operation, not a resolution commit.)

The package also backs the pipeline's `advanced.turbo: true` mode.

For a **single commit**, the pipeline skips Phase 0 through Phase 1.5, starts
at the cherry-pick, runs the mechanical pass and this turbo resolver, and
commits the candidate as the normal `Port` commit. The explicit operator
allowlist is applied directly; an empty/already-applied cherry-pick stops with
`PipelineStop` instead of entering force-resolve and Phase 4b. Build/test then
runs. A failed build enters the bounded Phase 4a repair loop on the turbo
candidate itself; only a failed repair resets to the frozen base and uses the
established resolver.

With **`fix.commits`**, turbo is the per-commit resolver inside the existing
series loop. Phase 0.5 triage, cluster planning, the skip/drop policy, and test
port are kept; commits are applied one at a time (batching is disabled); each
conflicted commit is resolved and committed, but build/test and Phase 4a are
deferred until the series is complete; cluster plan `verify` predicates remain
separate. A failed turbo commit falls back to the established resolver for that
commit only. Either mode continues
through the normal Phase 3a.1/3a.2, Phase 4, Phase 4.5 and Phase 5 steps.

## Requirements

- A repository or worktree that is already conflicted, or a commit to apply
  with `--fix --write`.
- Git's default merge style is accepted: the runner rebuilds the base section
  with `git checkout --conflict=diff3` in a scratch worktree, for both write
  mode and dry runs; the real worktree and index are untouched on a dry run.
  No `merge.conflictStyle` configuration is required.

## Usage

Resolve an existing conflict:

```bash
python -m auto_bug_fix.run_turbo \
  --repo /path/to/repo \
  --model openai/model-name \
  --write
```

Apply a fix first, then resolve:

```bash
python -m auto_bug_fix.run_turbo \
  --repo /path/to/repo \
  --fix <commit> \
  --model openai/model-name \
  --write
```

Use the same model registry as the pipeline:

```bash
python -m auto_bug_fix.run_turbo \
  --repo /path/to/repo \
  --models /path/to/models.yaml \
  --profile deepseek41 \
  --write
```

Without `--fix`, omitting `--write` is a dry run: it parses, relocates, calls
the model, validates, and reports, but does not touch the working tree or
index. With `--fix`, `--write` is required because the cherry-pick itself
mutates the repository (it can create a commit or leave the tree
mid-cherry-pick).

Useful options:

| Option | Meaning |
|---|---|
| `--context-lines` | Lines of surrounding context to preserve (default 3) |
| `--no-locator` | Skip deterministic exact-context relocation |
| `--no-mechanical` | Skip whole-file re-application when `--fix` is used |
| `--fail-fast` | Stop after the first file that cannot be resolved |
| `--models` / `--profile` | Use the pipeline's `models.yaml` registry |
| `--json` | Machine-readable summary with per-file provenance/diagnostics |

## Modules

- `conflict.py` — `diff3` parser, `Conflict` model, formatting normalization,
  resolution validation, replacement application.
- `locator.py` — unified-patch parser, exact-context matching, ambiguous-match
  rejection, target-preserving bottom-up hunk application.
- `resolver.py` — per-conflict prompt, strict result extraction, normalization,
  validation, batch application.
- `runner.py` — worktree orchestration: unmerged discovery, optional
  cherry-pick, diff3 normalization, mechanical step, relocation, per-conflict
  resolution, staging.

## Safety properties

- A file is never partially written: one invalid conflict leaves the whole file
  untouched.
- Relocation requires an exact context match. A fuzzy match could silently
  overwrite a target hardening (for example `strnlen` -> `strlen`), so the
  locator refuses it and defers to the model.
- Only the patch's changed lines are spliced; target bytes on unchanged lines
  are copied from the target.
- A candidate is rejected when it does not preserve the head/tail context, is
  unchanged, looks like a patch, still contains conflict markers, only adds
  comments to the target side, or is the incoming side verbatim. A target-only
  change outside the fix's edited lines must survive.
- Formatting drift the model is allowed to make is normalized: line endings
  follow the file, a wrapping code fence is removed, and a trailing blank line
  after the preserved tail context is dropped.
- `git add` failures are reported, not silently treated as resolved.
- Binary or unreadable files are reported and skipped. Modify/delete, mode, and
  other non-textual unmerged paths have no conflict markers; they are reported
  as skipped so the resolver can still attempt the textual files, and the
  integrated path falls back for the non-textual remainder.
- The resolver does not commit a resolution. Review `git diff --cached` before
  continuing; a clean `--fix` cherry-pick is still a Git commit.

## Known limits

- No build or test oracle is run by the standalone path.
- Model calls are one conflict at a time. The integrated path stops after the
  first failed file because any failure triggers the established resolver.
- Relocation is line-based; cross-file moves and build-system prerequisites
  remain outside this layer.
- `parse_patch` ignores `\ No newline at end of file`, so a hunk that touches
  a final line without a trailing newline cannot exact-match; relocation
  declines and the pipeline falls back safely.
- Single-commit turbo has no Phase 0 triage and no Phase 1 baseline, so a
  pre-existing test failure can look new to Phase 4a. An already-applied fix is
  detected by the empty cherry-pick result, not by a pre-pick patch-id check.
- Series turbo keeps Phase 0/0.5 and the series policy but still has no Phase 1
  baseline. It disables batching, defers build/test and Phase 4a to the end,
  and still runs the per-commit post-resolution check and blind review.
