# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prompt classes for the Phase 0-5 bug-fix porting pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from auto_bug_fix.bug_fix_config import BugFixConfig
from auto_bug_fix.claude_utils import ClaudeConfig


def _bullets(items: list[str], empty: str) -> str:
    """Render *items* as indented bullets, or *empty* when there are none."""
    return "\n".join(f"  - {item}" for item in items) if items else empty


def create_context_str(claude_config: ClaudeConfig, config: BugFixConfig) -> str:
    return (
        "<context>\n"
        f"<repo_path>{config.repo_path}</repo_path>\n"
        f"<build_dir>{config.build_dir}</build_dir>\n"
        f"<source_branch>{config.source_branch}</source_branch>\n"
        f"<target_branch>{config.target_branch}</target_branch>\n"
        f"<source_fix_commit>{config.source_fix_commit}</source_fix_commit>\n"
        f"<bug_description>{config.bug_description}</bug_description>\n"
        f"<issue_id>{config.issue_id}</issue_id>\n"
        f"<build_command>{config.build_command}</build_command>\n"
        f"<test_command>{config.test_command}</test_command>\n"
        f"<cwd>{claude_config.cwd}</cwd>\n"
        "</context>\n"
    )


SEMANTIC_TRIAGE_FILE = "semantic_triage.json"


@dataclass
class SemanticTriagePrompt:
    """Prompt for Phase 0.5 — LLM-powered semantic analysis of the commit before cherry-pick."""

    context: str
    fix_diff: str
    source_branch: str
    target_branch: str
    seed_files: list[str]
    external_context_section: str = ""
    series_section: str = ""
    series_mode: bool = False
    discover_lint: bool = True
    discover_verification: bool = True

    prompt_template: ClassVar[str] = """\
{context}
{external_context_section}
You are the Semantic Triage Agent (Phase 0.5). Before the pipeline attempts a cherry-pick, \
you must analyze the commit to understand what the backport will involve.

The upstream fix diff (or stat + partial diff if too large):
<fix_diff>
{fix_diff}
</fix_diff>

Files touched by the commit:
{seed_files}
{series_section}
Source branch: {source_branch}
Target branch: {target_branch}

## Your Task

{task_list}
## Output

Write a JSON file to `{output_file}` with this exact structure:

```json
{{
  "commit_type": "bug-fix | feature | refactor | migration | cleanup | api-change",
  "prerequisite_details": "short paragraph: what the target lacks and how it will be handled",
  "prerequisites": [
    {{
      "symbol": "name of the missing symbol/package/import",
      "introduced_by": "commit SHA that introduced it",
      "portable": true,
      "reason": "why it is or isn't easily portable"
    }}
  ],
  "files_to_skip": ["auto-generated build artifacts only — codegen, generated headers, lock files; never docs, CI, fuzz, tests, or generator scripts"],
  "test_files": ["test files the fix changes: code tests, golden/expected files, fixtures"],
  "regeneration_commands": ["commands to regenerate the skipped files, e.g. make generate"],
  "lint_commands": ["project lint/vet command, e.g. go vet ./..., cargo clippy, ruff check ."],
  "verification_commands": ["additional test commands beyond basic build, e.g. go test ./staging/src/k8s.io/api/... -run TestRoundTrip"],
{series_schema}  "estimated_difficulty": "EASY | MEDIUM | HARD | EXTREME",
  "recommendation": "PROCEED | PROCEED_WITH_CAUTION | MANUAL_REVIEW",
  "priority_files": ["hand-written source files to check first during conflict resolution"],
  "reasoning": "brief explanation of the assessment"
}}
```

Difficulty guidelines:
- **EASY**: Bug fix or cleanup, no new types, all files exist on target
- **MEDIUM**: Adds a few new functions/methods to existing types, minor API differences
- **HARD**: Introduces new types/interfaces, some prerequisites missing on target, cross-package changes
- **EXTREME**: New subsystem or API group, deep dependency graph, generated code, binary files

Recommendation guidelines:
- **PROCEED**: Straightforward backport, expect clean or near-clean cherry-pick
- **PROCEED_WITH_CAUTION**: Expect conflicts and build errors requiring adaptation
- **MANUAL_REVIEW**: Very complex, human should review the result carefully
"""

    def prompt(self) -> str:
        """Render the Phase 0.5 semantic triage prompt."""
        series_task = ""
        series_schema = ""
        if self.series_mode:
            series_task = (
                "9. **Cluster the commit series**: this fix is an ordered series applied one\n"
                "   commit at a time. Group the commits into contiguous clusters, each handled\n"
                "   as one unit with one intent: prerequisite refactors that only enable a\n"
                "   later commit, the behaviour change itself, its tests. Never reorder a\n"
                "   commit, and cover every commit exactly once. Put a commit in `dropped`\n"
                "   only when it is genuinely unrelated to the fix and say why; docs, CI\n"
                "   configuration, fuzz harnesses and release notes are ported, not reasons\n"
                "   to drop. Cluster size is measured from git by the pipeline - do not guess\n"
                "   line counts, and do not split a single commit.\n"
            )
            series_schema = (
                '  "clusters": [\n'
                '    {"id": "short-name",\n'
                '     "commits": ["<sha prefix from the series above>", "..."],\n'
                '     "intent": "one sentence: what this cluster does",\n'
                '     "kind": "enabler | fix | test | docs | unrelated",\n'
                '     "expected_conflict_files": ["paths likely to conflict"]}\n'
                "  ],\n"
                '  "dropped": [\n'
                '    {"commit": "<sha prefix>", "reason": "why it does not belong"}\n'
                "  ],\n"
                '  "public_interface_files": ["headers or manifests that declare the public API"],\n'
            )

        if self.series_mode:
            capability_note = (
                "Prerequisites are NOT ported in this mode, so do not trace the commit\n"
                "   that introduced a symbol (`git log -S`, `git show --stat`). Classify it\n"
                "   only: can the target's existing API do the same job?"
            )
        else:
            capability_note = (
                "Also record `introduced_by` (the commit that introduced it), because a\n"
                "   portable prerequisite is ported before the fix."
            )

        lint_task = (
            "7. **Lint**: if the project has a lint or vet tool, record the single best\n"
            "   command in `lint_commands`; otherwise leave it empty."
            if self.discover_lint
            else "7. **Lint**: leave `lint_commands` empty - the case configures it."
        )
        verification_task = (
            "8. **Verification**: record extra test commands beyond the configured suite\n"
            "   in `verification_commands`; otherwise leave it empty."
            if self.discover_verification
            else "8. **Verification**: leave `verification_commands` empty."
        )

        task_list = (
            "1. **Classify the change**: bug-fix, feature, refactor, migration, cleanup or\n"
            "   api-change. One value in `commit_type`.\n"
            "2. **Build the skip list**: `files_to_skip` is only for auto-generated\n"
            "   build artifacts — code-generated sources, generated headers, lock files,\n"
            "   and files produced by the build. Do not list documentation, CI\n"
            "   configuration, fuzz harnesses, test files, or generator scripts: those\n"
            "   are ported with the fix. This applies in every mode: single-commit,\n"
            "   fused pre-RED and series. When unsure, keep the file.\n"
            "3. **Plan the test port**: the test files the fix changes, in `test_files`,\n"
            "   excluding `files_to_skip`.\n"
            "4. **Check target capabilities**: for each symbol, type, package or import the fix\n"
            "   uses but does not define, check whether the target provides it, and record it in\n"
            "   `prerequisites` as `symbol`, `portable`, `reason`. `portable: true` only when the\n"
            "   fix needs that prerequisite's behaviour; `portable: false` when the call site can\n"
            "   be adapted to what the target already has. " + capability_note + "\n"
            "5. **Priority files**: the hand-written source files a resolver should touch first,\n"
            "   excluding generated, binary and fixture files.\n"
            "6. **Regeneration**: if step 2 skipped a generated file, put the command that\n"
            "   regenerates it in `regeneration_commands`; otherwise leave it empty.\n"
            + lint_task
            + "\n"
            + verification_task
            + "\n"
            + series_task
        )

        return self.prompt_template.format(
            context=self.context,
            external_context_section=self.external_context_section,
            fix_diff=self.fix_diff,
            source_branch=self.source_branch,
            target_branch=self.target_branch,
            seed_files=_bullets(self.seed_files, ""),
            series_section=self.series_section,
            task_list=task_list,
            series_schema=series_schema,
            output_file=SEMANTIC_TRIAGE_FILE,
        )


@dataclass
class SeriesClustersPrompt:
    """Focused follow-up when triage omitted the cluster partition."""

    context: str
    series_section: str
    output_file: str

    prompt_template: ClassVar[str] = """\
{context}
You are the Series Partition Agent. A commit series is applied one commit at a
time; the pipeline needs the commits grouped so it can plan and batch them.
{series_section}
## Your Task

Group the commits above into contiguous clusters. Each cluster is one unit of
work with one intent: prerequisite refactors that only enable a later commit,
the behaviour change itself, its tests.

Rules:
- never reorder a commit, and cover every commit exactly once;
- a clean commit does not need its own cluster, but it must still appear in one;
- put a commit in `dropped` only when it is genuinely unrelated to the fix and
  say why; docs, CI, fuzz fixes and release notes are ported, not reasons to drop;
- cluster size is measured from git by the pipeline: do not guess line counts;
- do not analyse the diff again - the commit list is the input.

Write only this JSON to {output_file}:

{{
  "clusters": [
    {{"id": "short-name",
      "commits": ["<sha prefix from the list above>", "..."],
      "intent": "one sentence",
      "kind": "enabler | fix | test | docs | unrelated",
      "expected_conflict_files": ["paths"]}}
  ],
  "dropped": [{{"commit": "<sha prefix>", "reason": "why"}}],
  "public_interface_files": ["headers or manifests that declare the public API"]
}}
"""

    def prompt(self) -> str:
        return self.prompt_template.format(
            context=self.context,
            series_section=self.series_section,
            output_file=self.output_file,
        )


@dataclass
class ClusterPlanPrompt:
    """Lazy per-cluster plan for a commit series (Phase 2.5)."""

    context: str
    cluster_id: str
    intent: str
    commits: str
    cluster_stat: str
    triage_json: str
    journal: str
    output_file: str

    prompt_template: ClassVar[str] = """\
{context}
You are the Cluster Plan Agent. A backport of an ordered commit series is split
into clusters; you plan exactly one of them, against the tree as it is now.

## Cluster {cluster_id}

Intent: {intent}

Commits, in the order they will be applied:
{commits}

Net diffstat of this cluster:
{cluster_stat}

Inspect the cluster with:
    git diff <first-commit>^ <last-commit>
    git log --oneline <first-commit>^..<last-commit>

## What triage established for the whole series

<triage>
{triage_json}
</triage>

## Decisions already made in earlier clusters

{journal}

## Your Task

Produce a binding plan for this cluster. For every symbol the fix depends on
that the target does not provide, name the adaptation: translate it to the
target's equivalent, synthesize it locally, export it where the target's
interface manifests require it, adapt the call site, or skip the file.

Rules:
- one action per symbol; `action` is one of translate, synthesize, export,
  adapt_call_site, skip;
- every action MUST carry a `verify` shell command that exits 0 only when the
  action has actually been performed; it must be a single command with no
  pipes, redirection, or chaining (use one `grep -q` instead of a pipeline);
  it must inspect exactly one path — a multi-file `grep -L` prints only the
  files that lack the symbol, so it cannot prove the whole set;
  commands run from the repository root;
- do not restate generic advice, do not add actions for symbols the target
  already provides;
- do not modify the repository, and do not run the build;
- earlier clusters' decisions are binding: if this cluster contradicts one,
  say so in `risks` instead of silently choosing the other.

## Output

Write only this JSON to {output_file}:

{{
  "cluster": "{cluster_id}",
  "actions": [
    {{"symbol": "XML_GE", "target_state": "undefined",
      "action": "synthesize", "from": "XML_DTD",
      "verify": "grep -q 'define XML_GE' lib/internal.h"}}
  ],
  "risks": ["what could still go wrong in this cluster"]
}}
"""

    def prompt(self) -> str:
        return self.prompt_template.format(
            context=self.context,
            cluster_id=self.cluster_id,
            intent=self.intent or "(none stated)",
            commits=self.commits,
            cluster_stat=self.cluster_stat,
            triage_json=self.triage_json,
            journal=self.journal or "(first cluster)",
            output_file=self.output_file,
        )


@dataclass
class ClusterPlanRepairPrompt:
    """One bounded session to execute the plan actions a cluster missed."""

    context: str
    cluster_id: str
    plan_json: str
    failures: str

    prompt_template: ClassVar[str] = """\
{context}
You are the Cluster Repair Agent. Cluster {cluster_id} has been applied, but its
binding plan was not fully executed. Fix only what the failing checks require.

## Binding plan for this cluster

<plan>
{plan_json}
</plan>

## Failing checks

{failures}

Rules:
- change only what these checks require; do not refactor or reformat anything
  else, and do not redo the port;
- do not run the build or the test suite;
- do not amend or rewrite existing commits: leave your edits in the working
  tree, the pipeline stages and commits them as a fixup.
"""

    def prompt(self) -> str:
        return self.prompt_template.format(
            context=self.context,
            cluster_id=self.cluster_id,
            plan_json=self.plan_json,
            failures=self.failures,
        )


@dataclass
class TestPortAgentPrompt:
    context: str
    source_fix_commit: str
    target_branch: str
    test_files: list[str]
    output_manifest_file: str
    diff_command: str
    run_verification: bool = True

    prompt_template: ClassVar[str] = """\
{context}

You are the Test Port Agent (Phase 0.5c). Your goal is to port ONLY the test changes \
from the fix commit to the target branch. Do NOT modify any production/source code.

The fix commit {source_fix_commit} modified these test files:
{test_files}

## Rules

1. For each test file above, extract ONLY the new or modified test functions/cases from \
the fix commit. Use `{diff_command} <test_file>` to see what changed.

2. Do NOT `git checkout` the entire file from the source — that would overwrite the \
target branch's version. Instead, surgically insert the new test functions into the \
existing target branch file at the correct location.

3. Do NOT modify any production code (non-test files). If a new test calls a function \
that doesn't exist yet on the target branch, that's expected — the test is meant to \
FAIL before the fix is applied (RED check). Make the test compile by adding minimal \
stubs, skip markers, or build tags if needed, but do not port the actual fix code.

4. Do NOT change existing test logic — only add new tests or update test call-sites \
to match the new function signatures from the fix.

5. {verification_rule}

6. Write the absolute path of every modified test file to `{output_manifest_file}`, \
one per line.
"""

    def prompt(self) -> str:
        """Render the Phase 0.5c test port prompt."""
        verification_rule = (
            "After porting, run the build command to verify the test files compile."
            if self.run_verification
            else (
                "Do NOT run the build, test, or any verification command after "
                "porting. The pipeline runs verification once, after the full "
                "commit series has been applied."
            )
        )
        return self.prompt_template.format(
            context=self.context,
            source_fix_commit=self.source_fix_commit,
            target_branch=self.target_branch,
            test_files="\n".join(f"  - {f}" for f in self.test_files),
            output_manifest_file=self.output_manifest_file,
            diff_command=self.diff_command,
            verification_rule=verification_rule,
        )


TEST_PORT_MANIFEST_FILE = "test_port_manifest.txt"


@dataclass
class NarrowResolutionAgentPrompt:
    context: str
    fix_diff: str
    conflicted_files: list[str]
    allowed_modules: list[str]
    triage_assessment: str = ""
    target_branch: str = ""
    baseline_ref: str = ""
    followup_fixes: str = ""
    external_context_section: str = ""

    prompt_template: ClassVar[str] = """\
{context}
{external_context_section}
You are the Narrow Resolution Agent (Phase 3a). Cherry-pick produced conflicts in these files:
{conflicted_files}

The upstream fix diff for reference:
<fix_diff>
{fix_diff}
</fix_diff>
{triage_section}
Your task is to resolve ONLY the conflict hunks (marked with <<<<<<<, =======, >>>>>>>). Constraints:

1. Resolve each conflict hunk to produce the intended fix behavior on the target branch.
2. Do NOT re-derive intent — the fix diff tells you exactly what should change.
3. Do NOT rewrite surrounding code or modify files outside the cherry-pick's scope.
4. Three-way discipline — the core rule, applied line by line:
   - A line the fix diff ADDS or MODIFIES: reproduce the fix's bytes exactly \
(whitespace, wrapping, and wording included), splice — never retype. The ONLY \
exceptions are the hard target constraints in the Adaptation methodology below.
   - A line the fix diff does NOT change (its context lines, or lines only the target \
has): keep the TARGET's bytes exactly, even where upstream's version of the surrounding \
code differs. Context lines in the fix diff are NOT instructions to change the target.
   - Never "improve" either side: do not rename parameters or variables to match \
neighboring code, do not replace error values or expressions with forms you consider \
better or more idiomatic, do not update comments, wrapping, or formatting the fix \
doesn't touch. Backports that deviate from these bytes are wrong even when the \
deviation looks like an improvement.
{adaptation_section}{followup_section}
## Priority files (check these first):
{allowed_modules}

Beyond the conflict hunks, only make additional changes that are REQUIRED for the fix \
to function on the target branch — and only on hard evidence: the symbol is missing \
from the target in code that is actually compiled, a signature differs, a constant's \
value differs. Style, naming, or convention differences are never a reason to change \
a line.

After resolving all conflicts:
- Run `git diff --name-only HEAD` and list any files you modified that are NOT in the \
priority list above.
- Stage all resolved files and commit with the cherry-pick message.
"""

    _triage_section_template: ClassVar[str] = """
## Semantic triage assessment (from pre-analysis):
<triage_assessment>
{triage_assessment}
</triage_assessment>

Pay close attention to the `prerequisites` entries — `portable: false`,
`carried_by_fix: true` (fused output), and `prerequisite_details` — they indicate
API differences between upstream and the target branch. Adapt call sites to match
the target branch's existing API rather than copying the upstream form verbatim,
and check any listed new types for symbols that are named or structured differently
on the target.
"""

    _adaptation_section: ClassVar[str] = """
## Adaptation methodology:
The port baseline is {baseline_ref} (the target branch {target_branch} plus any \
already-ported prerequisite and test commits). Run all verification commands against \
this baseline, not against the bare target branch.

When choosing between the upstream and downstream form of a symbol, function, or constant:
1. Run `git grep <symbol> {baseline_ref}` to check which form exists on the port baseline
2. If the upstream symbol doesn't exist on the baseline but an equivalent does -> use the \
baseline's form — UNLESS the line sits inside a conditional-compilation region that is \
disabled in the target's configuration: dead code keeps the upstream bytes verbatim
3. For function signatures: verify parameter count and types match the port baseline
4. For enum/constant values: check the port baseline's actual values, don't assume upstream numbering
5. For flags or arguments whose validity depends on the calling context (allocation \
modes, locking discipline): verify against the calling context in the port baseline's \
code, not upstream's
6. Preserve any downstream-specific safety guards (null checks, error handling) that exist in \
the port baseline's version of the code, even if they don't exist upstream
7. If the upstream symbol EXISTS on the port baseline, keep the upstream form — do not \
substitute downstream-specific macros, wrappers, or renames that the fix itself doesn't require
8. Exception to 7: when the baseline's version of the SAME construct you are editing wraps \
equivalent members or parameters in a target-specific annotation/compatibility macro \
(visible on the neighboring lines of the same struct or declaration), follow that local \
macro convention for the same kind of change — cite the neighboring usage as evidence
9. Restrict git inspection to {baseline_ref}, the commit being ported, and their ancestors \
— never use `git log --all`, `--remotes`, or unrelated branches
"""

    _followup_section_template: ClassVar[str] = """
## Upstream follow-up fixes (informational):
Upstream later corrected THIS commit with the commits below. Do NOT port them here, but \
if a resolved region seems broken without one, note it in your final summary:
{followup_fixes}
"""

    def prompt(self) -> str:
        triage_section = ""
        if self.triage_assessment:
            triage_section = self._triage_section_template.format(
                triage_assessment=self.triage_assessment,
            )
        adaptation_section = ""
        effective_baseline = self.baseline_ref or self.target_branch
        if self.target_branch or self.baseline_ref:
            adaptation_section = self._adaptation_section.format(
                target_branch=self.target_branch or effective_baseline,
                baseline_ref=effective_baseline,
            )
        followup_section = ""
        if self.followup_fixes:
            followup_section = self._followup_section_template.format(
                followup_fixes=self.followup_fixes,
            )
        return self.prompt_template.format(
            context=self.context,
            external_context_section=self.external_context_section,
            fix_diff=self.fix_diff,
            conflicted_files="\n".join(f"  - {f}" for f in self.conflicted_files),
            allowed_modules="\n".join(f"  - {f}" for f in self.allowed_modules),
            triage_section=triage_section,
            adaptation_section=adaptation_section,
            followup_section=followup_section,
        )


@dataclass
class PostResolutionCheckPrompt:
    """Prompt for Phase 3a.1 — verify the resolved backport adapts correctly to the target branch."""

    context: str
    fix_diff: str
    current_diff: str
    target_branch: str
    triage_assessment: str = ""
    evidence_report: str = ""
    baseline_ref: str = ""
    external_context_section: str = ""

    prompt_template: ClassVar[str] = """\
{context}
{external_context_section}
You are the Post-Resolution Verification Agent (Phase 3a.1). The conflict resolution agent has \
resolved all cherry-pick conflicts and committed. Your job is to verify that the backport \
correctly adapts upstream code to the target branch's API surface.

The port baseline is {baseline_ref} (the target branch {target_branch} plus any \
already-ported prerequisite and test commits). Run all verification commands against \
this baseline, not against the bare target branch.

The upstream fix diff (what was intended):
<fix_diff>
{fix_diff}
</fix_diff>

The diff actually applied (relative to the port baseline):
<current_diff>
{current_diff}
</current_diff>
{triage_section}{evidence_section}
## Verification steps:

1. **Symbol verification**: For each function, type, macro, or constant that appears in the \
applied diff, run `git grep <symbol> {baseline_ref}` to confirm it exists on the port baseline. \
If the applied diff uses an upstream-only symbol that has a different name on the baseline, fix it.

2. **Function signature check**: For each function call in the applied diff, verify the parameter \
count and types match the port baseline's definition. Run `git grep -n '<function_name>' {baseline_ref}` \
to find the declaration. Fix mismatched signatures.

3. **Enum/constant value check**: If the diff adds or references enum values or bit-shift constants, \
verify the values match the port baseline's numbering. The target branch may have inserted or \
removed entries, shifting values. Run `git grep -A5 -B5 '<enum_name>' {baseline_ref}` to check.

4. **Downstream guard preservation**: Compare each modified file against the port baseline's version \
(`git show {baseline_ref}:<file>`). If the baseline has safety guards (null checks, error \
handling, bounds checks) around the modified code that the upstream doesn't have, ensure they are \
preserved in the backport.

5. **Context-sensitive arguments**: If the diff uses flags or arguments whose validity \
depends on the calling context (allocation modes, locking discipline), verify the \
surrounding function's context on the port baseline rather than assuming upstream's.

## Decision rule (three-way discipline):
- A line the upstream fix changes must carry the fix's exact bytes; a line the fix does \
not change must carry the target's exact bytes. Verify BOTH directions: revert \
"improvements" to fix lines AND revert modernizations of target lines the fix never touched.
- Default to the upstream form: if a symbol used by the upstream diff exists on the port \
baseline, keep the upstream bytes. Adapt ONLY on hard evidence: the symbol does not exist on \
the baseline in code that is actually compiled; a function signature or constant value \
differs; or the baseline wraps the SAME construct in a target-specific annotation/compat \
macro on the neighboring lines. Parameter names and types are CONTENT, not style: absent \
the hard evidence above, they must come from the fix's bytes, never from the target's old \
declaration.
- Code inside a conditional-compilation region that is disabled in the target's \
configuration is dead: keep the upstream fix's bytes verbatim there; never adapt dead code.
- Never rename parameters or variables to match neighboring code, never change error \
values or functionally-equivalent expressions to a "better" form, never reword comments, \
never reformat or rewrap — even where the target's local conventions differ.
- Every edit must be justified by one piece of evidence (a line from the evidence report or \
a `git grep` you ran yourself). If you cannot cite evidence, do NOT make the edit.
- Restrict git inspection to {baseline_ref}, the ported commit, and their ancestors — never \
use `git log --all`, `--remotes`, or unrelated branches.

## Actions:
- If you find issues, fix them directly in the source files.
- Stage your changes with `git add`.
- If everything is correct, do nothing — a clean exit means the backport passed verification.
"""

    _triage_section_template: ClassVar[str] = """
## Semantic triage context:
<triage_assessment>
{triage_assessment}
</triage_assessment>
"""

    _evidence_section_template: ClassVar[str] = """
## Deterministic evidence (computed by the pipeline — treat as ground truth for \
classifications, but follow each finding's own directive):
<evidence_report>
{evidence_report}
</evidence_report>
Findings marked `upstream_only` use a symbol that does NOT exist as a literal identifier \
on the target branch — these MUST be adapted to the target's equivalent, UNLESS: \
(a) the finding says the code is compiled out on the target (keep the upstream bytes \
verbatim), or (b) the finding indicates the identifier may be macro-generated on the \
target via token-pasting (`##` concatenation, `TRACE_EVENT`, `DEFINE_*` generators) — \
in that case grep for the generator and cite the line; if confirmed, keep the upstream \
form. Findings marked `unknown` may be hallucinated identifiers — verify each one. \
Three-way discipline findings list port lines that carry neither the fix's bytes nor \
the target's bytes — resolve each one per its directive. Substitution patterns were \
mined mechanically from the upstream-base vs target delta of the touched files.
"""

    def prompt(self) -> str:
        triage_section = ""
        if self.triage_assessment:
            triage_section = self._triage_section_template.format(
                triage_assessment=self.triage_assessment,
            )
        evidence_section = ""
        if self.evidence_report:
            evidence_section = self._evidence_section_template.format(
                evidence_report=self.evidence_report,
            )
        effective_baseline = self.baseline_ref or self.target_branch
        return self.prompt_template.format(
            context=self.context,
            external_context_section=self.external_context_section,
            fix_diff=self.fix_diff,
            current_diff=self.current_diff,
            target_branch=self.target_branch,
            baseline_ref=effective_baseline,
            triage_section=triage_section,
            evidence_section=evidence_section,
        )


@dataclass
class TriageBlindReviewPrompt:
    """Prompt for Phase 3a.2 — triage-blind independent symbol review."""

    context: str
    fix_diff: str
    current_diff: str
    target_branch: str
    baseline_ref: str = ""
    external_context_section: str = ""

    prompt_template: ClassVar[str] = """\
{context}
{external_context_section}
You are an Independent Review Agent (Phase 3a.2). A previous agent resolved \
cherry-pick conflicts and adapted the backport to the target branch. Your job \
is to independently verify every symbol adaptation by checking the port baseline \
directly. You have NOT seen the triage assessment — work only from what the code \
and git history tell you.

The port baseline is {baseline_ref} (the target branch {target_branch} plus any \
already-ported prerequisite and test commits). Run all verification commands against \
this baseline, not against the bare target branch.

The upstream fix diff (what was intended):
<fix_diff>
{fix_diff}
</fix_diff>

The diff actually applied (relative to the port baseline):
<current_diff>
{current_diff}
</current_diff>

## Your task

Compare the upstream fix against the applied diff. For every symbol (class, \
function, method, constant, import) that appears in the upstream fix but was \
removed or changed in the applied diff, run \
`git grep '<symbol>' {baseline_ref}` to check whether it actually exists on \
the port baseline.

If a symbol exists on the baseline, was removed by the port, and the UPSTREAM \
FIX still uses or adds it (check the fix diff: the symbol appears in its added \
or context lines), the removal was wrong — restore it. If the upstream fix \
itself removes the symbol or its surrounding infrastructure (the symbol only \
appears in the fix's removed lines), then removing it from the port is the \
correct port — leave it out. A symbol existing on the baseline is NOT by itself \
evidence that the port should keep it: the fix may exist precisely to remove \
that infrastructure.

When checking whether a class has a particular method, check the full \
inheritance chain: find the class definition, read its parent class, and \
check whether the method is defined on any ancestor. Inherited methods count \
as available.

## Rules
- Only fix genuine errors — symbols wrongly removed or wrongly adapted
- Batch independent `git grep` calls in one turn; aim to finish within ~40
  tool calls. Do not repeat a search that already answered the question.
- Do not reformat, restyle, or improve code
- Every edit must be backed by a `git grep` result you ran
- Stage changes with `git add` if you make any fixes
- If everything is correct, do nothing — a clean exit means the port passed review
- Restrict git inspection to {baseline_ref} and the ported commit — never use \
`git log --all`, `--remotes`, or unrelated branches
"""

    def prompt(self) -> str:
        effective_baseline = self.baseline_ref or self.target_branch
        return self.prompt_template.format(
            context=self.context,
            external_context_section=self.external_context_section,
            fix_diff=self.fix_diff,
            current_diff=self.current_diff,
            target_branch=self.target_branch,
            baseline_ref=effective_baseline,
        )


@dataclass
class BuildErrorRecoveryPrompt:
    """Prompt for Phase 4a — agent-assisted build/test error recovery."""

    context: str
    fix_diff: str
    current_diff: str
    build_errors: str
    test_errors: str
    allowed_modules: list[str]
    allowed_seed: list[str]
    target_branch: str
    build_command: str
    test_command: str
    iteration: int
    max_retries: int

    prompt_template: ClassVar[str] = """\
{context}

You are the Build Error Recovery Agent (Phase 4a, iteration {iteration}/{max_retries}).

The fix was cherry-picked from the source branch and conflicts were resolved, but the \
result does not compile or pass tests on the target branch.

The upstream fix for reference:
<fix_diff>
{fix_diff}
</fix_diff>

What was actually applied to the target branch:
<current_diff>
{current_diff}
</current_diff>

Build errors:
<build_errors>
{build_errors}
</build_errors>

Test errors:
<test_errors>
{test_errors}
</test_errors>

## What you CAN do:
- Add missing imports that exist on the target branch
- Fix function call signatures to match the target branch API (verify with `git grep`)
- Replace types/methods that don't exist on the target with their target-branch equivalents
- Remove references to symbols that don't exist and aren't required for the fix's intent
- Adapt API patterns to the target branch's existing equivalents
- Add new type definitions locally if they are needed and don't exist on the target branch
- Modify any file needed to make the build and tests pass

## What you MUST NOT do:
- Change the semantic intent of the fix
- Stub out or mock missing functionality with no-op implementations

## Priority files (check these first):
{allowed_modules}

## Original seed files:
{allowed_seed}

## Process:
1. Read each error message carefully
2. For each undefined symbol: run `git grep <symbol> {target_branch}` to check if it exists
3. If it exists under a different name or signature → adapt the code
4. If it doesn't exist and is a core dependency of the fix → stop and report CANNOT_FIX
5. After fixing, run: {build_command}
6. Then run: {test_command}

If the errors require types, interfaces, or features that don't exist on the target branch \
and cannot be adapted without changing the fix's intent, write to stdout:
  CANNOT_FIX: <explanation of what's missing and why>
Do NOT attempt partial workarounds — either the fix compiles cleanly or it doesn't.

## Efficiency
- Batch independent checks in one turn; do not re-run a check that already
  passed. Aim to finish within ~60 tool calls.
"""

    def prompt(self) -> str:
        """Render the Phase 4a recovery prompt with all context sections."""
        return self.prompt_template.format(
            context=self.context,
            fix_diff=self.fix_diff,
            current_diff=self.current_diff,
            build_errors=self.build_errors,
            test_errors=self.test_errors,
            allowed_modules="\n".join(f"  - {f}" for f in self.allowed_modules),
            allowed_seed="\n".join(f"  - {f}" for f in self.allowed_seed),
            target_branch=self.target_branch,
            build_command=self.build_command,
            test_command=self.test_command,
            iteration=self.iteration,
            max_retries=self.max_retries,
        )


RED_TRIAGE_FILE = "red_triage.json"


@dataclass
class RedTriagePrompt:
    """Prompt for Phase 1.5 — LLM triage when the RED check passes unexpectedly.

    When the ported vulnerability test passes on unmodified target code, the test
    may be exercising the wrong code path rather than proving the branch is safe.
    This prompt asks the LLM to investigate and either produce a better test or
    confirm the branch is genuinely not vulnerable.
    """

    context: str
    bug_description: str
    test_output: str
    ported_test_files: list[str]
    triage_assessment: str

    prompt_template: ClassVar[str] = """\
{context}

You are the RED Triage Agent (Phase 1.5). The pipeline ported a vulnerability test from the \
upstream fix commit, but the test PASSED on the unmodified target branch. This means one of:

(A) The vulnerable code path does NOT EXIST on the target branch — the code was never \
introduced or was removed. The fix is unnecessary.
(B) The vulnerable code path EXISTS but a DIFFERENT mechanism (defense-in-depth, a separate \
mitigation) blocks the specific exploit in the test. The root cause is still present and \
the fix should still be ported. The ported test serves as a non-regression test.
(C) The test exercises the wrong code path — it passes for the wrong reason, and the \
vulnerability is fully exploitable via a different vector.

## Bug / vulnerability description
<bug_description>
{bug_description}
</bug_description>

## Semantic triage assessment (from Phase 0.5)
<triage>
{triage_assessment}
</triage>

## Ported test files
{ported_test_files}

## Test output (the test that passed on unmodified code)
<test_output>
{test_output}
</test_output>

## Your task

1. **Read the ported test code** in each file listed above. Understand exactly what code path \
the test exercises.

2. **Read the bug description carefully**. Identify the specific attack vector or vulnerable \
code path described. Distinguish the ROOT CAUSE (the code defect the fix addresses) from \
the EXPLOIT (the specific attack the test demonstrates).

3. **Compare**: Does the test exercise the exact vulnerability vector described? Or does it \
hit a different code path that happens to be safe?

4. **Investigate the target branch code**: Read the relevant production code on the current \
branch. Answer TWO separate questions:
   a. Does the ROOT CAUSE code defect exist on this branch? (e.g., does the function still \
use raw getattr() instead of the sandbox's getattr()?)
   b. Is exploitation blocked by a DIFFERENT mechanism? (e.g., a downstream call() wrapper \
catches the exploit even though the root cause is present)

5. **Decide**:
   - **not_vulnerable**: The root cause code defect does NOT exist on the target branch. \
The vulnerable function was never introduced, uses a different implementation, or was \
already rewritten. The fix is genuinely unnecessary. Use this ONLY when the root cause \
itself is absent, NOT when a separate mitigation blocks exploitation.
   - **mitigated**: The root cause code defect EXISTS on the target branch, but a separate \
mechanism (defense-in-depth, a different security check) blocks the specific exploit. \
The fix should still be ported to address the root cause — defense-in-depth mitigations \
can be removed or bypassed by future changes. The ported test will serve as a \
non-regression test after the fix is applied.
   - **vulnerable**: The root cause exists AND exploitation is possible. Write a NEW test \
that exercises the actual attack vector. The test MUST fail on the current unmodified \
code. Run the test to confirm it fails.
   - **inconclusive**: You cannot determine the answer with confidence.

## Output

Write a JSON file to `{output_file}` with this structure:

```json
{{
  "verdict": "not_vulnerable | mitigated | vulnerable | inconclusive",
  "reasoning": "Detailed explanation of why the test passes and whether the vulnerability exists",
  "test_analysis": "What code path the ported test actually exercises vs what the vulnerability targets",
  "root_cause_present": true,
  "mitigation_mechanism": "Description of the separate mechanism that blocks exploitation, or null",
  "replacement_test_file": "absolute path to the new test file, or null if not applicable"
}}
```

If verdict is "vulnerable", the replacement test file MUST exist and MUST fail when run with \
the test command. Verify this before writing the JSON.

## Efficiency
- Batch independent reads and test runs in one turn; aim to finish within ~40
  tool calls. Once the verdict is decided and any replacement test is confirmed
  failing, write the JSON and stop.
"""

    def prompt(self) -> str:
        """Render the Phase 1.5 RED triage prompt."""
        return self.prompt_template.format(
            context=self.context,
            bug_description=self.bug_description,
            test_output=(
                self.test_output[-10000:]
                if len(self.test_output) > 10000
                else self.test_output
            ),
            ported_test_files="\n".join(f"  - {f}" for f in self.ported_test_files),
            triage_assessment=self.triage_assessment,
            output_file=RED_TRIAGE_FILE,
        )


@dataclass
class FusedPreRedPrompt:
    """Single-session Phase 0.5/0.5b/0.5c prompt.

    The session scopes the fix, ports the fix's tests and only the external
    prerequisites it can prove are not carried by the patch, then stops before
    the fix so Phase 1 can establish RED.
    """

    context: str
    fix_diff: str
    source_branch: str
    target_branch: str
    fix_commit: str
    base_head: str
    build_command: str
    test_command: str
    seed_files: list[str]
    result_path: str
    report_path: str
    facts: str = ""
    skip_build: bool = False
    external_context_section: str = ""

    _schema: ClassVar[str] = """\
{
  "triage": {
    "commit_type": "bug-fix | feature | refactor | migration | cleanup | api-change",
    "files_to_skip": ["auto-generated build artifacts only; never docs, CI, fuzz, tests, or generator scripts"],
    "regeneration_commands": ["commands that rebuild the skipped generated files"],
    "lint_commands": ["project lint and formatting checks"],
    "verification_commands": ["extra test commands beyond the configured test"],
    "estimated_difficulty": "EASY | MEDIUM | HARD | EXTREME",
    "recommendation": "PROCEED | PROCEED_WITH_CAUTION | MANUAL_REVIEW",
    "priority_files": ["hand-written source files to check first"],
    "reasoning": "brief assessment"
  },
  "test_files": ["test files the fix changes"],
  "tests_ported": ["test files actually ported"],
  "prerequisites": [
    {"symbol": "name", "introduced_by": "<sha or empty>",
     "carried_by_fix": true,
     "decision": "ported | skipped | failed | unknown",
     "evidence": "commands run and their result"}
  ],
  "build": {"command": "...", "exit_code": 0}
}"""

    prompt_template: ClassVar[str] = """\
{context}
{external_context_section}

You are the Pre-RED Agent. In this one session, prepare {target_branch} so that the
RED check that follows is meaningful, then STOP. The upstream fix is {fix_commit}
({source_branch}); do NOT implement it here.

## The fix

<fix_diff>
{fix_diff}
</fix_diff>

Files the fix touches: {seed_count}
{seed_note}

## Deterministic patch facts

{facts}

Use these facts instead of searching the tree:
- a commit listed as carried is inside the patch — never port it;
- `A absent` paths are supplied by the patch: do not port them as prerequisites
  (the fix's test files are still ported in Task 2);
- `M absent` paths exist in `{fix_commit}^1` but not on the target. The hint
  `[same name on target: ...]` lists target files with that basename: if one of
  them provides the same API, the code was moved/renamed — adapt imports, do not
  port it; otherwise treat the path as a candidate;
- `same` paths need no prerequisite inspection;
- prerequisite candidates are `M absent`/`M diverged` hand-written paths and the
  fix's new imports. Never scan `vendor/`, `staging/`, `third_party/` or
  generated files for prerequisites.

## Result file

Write {result_path} with exactly this JSON structure (no prose around it). Use
this exact absolute path (create its parent directory); do not rebuild it from
the target branch name, which may contain `/` characters. An empty list or an
honest `unknown` is better than an invented value. Include `build` only if you
ran the build; omit it otherwise.

<result_json>
{schema}
</result_json>

## Tasks

1. SCOPE. Classify the commit. List only auto-generated build artifacts
   (codegen, generated headers, lock files) in `files_to_skip`; never docs, CI,
   fuzz, tests or generator scripts. Name the hand-written source files to check
   first. Discover the project's regeneration, lint and verification commands from
   its build system, manifests, CI and scripts; use the project's own commands,
   do not guess.

2. TESTS. Identify the test files the fix changes (unit/integration tests, golden or
   expected files, SQL regression pairs, fixtures). Port them, and only them,
   excluding `files_to_skip`, then commit as `test-port: <issue>`. A test that fails
   to compile only because a symbol the fix itself introduces is missing is EXPECTED
   RED evidence; leave it.

3. PREREQUISITES. The candidate set is closed: new imports or package-level
   symbols referenced by the fix's hand-written `M absent`/`M diverged` paths.
   Do not inventory symbols the fix does not use, and never scan `vendor/`,
   `staging/`, `third_party/` or generated files. For each candidate, in order:

   a. If the target already has the package or symbol (`git grep -q`), it is not a
      prerequisite — stop; do not search its history.
   b. If the facts carry a `[same name on target: ...]` hint and the target code
      provides the same API, it is a moved/renamed path: record it as an
      adaptation for resolution; do not port it and never port a package rename.
   c. Otherwise find the introducing commit and decide:

        git merge-base --is-ancestor <introduced_by> {fix_commit}    # in fix history
        git merge-base --is-ancestor <introduced_by> {fix_commit}^1  # already mainline

      Ancestor of `{fix_commit}^1` (mainline before the fix) → external: port it.
      Ancestor of `{fix_commit}` only → carried by the patch: do not port.

   At most 10 candidates, at most 3 commands each; record `unknown` rather than
   searching further. Port with cherry-pick/apply or a file copy and commit as
   `prereq: <sha> <symbol>`.

4. BOUNDARY. `git merge-base --is-ancestor {fix_commit} HEAD` must be false, and do
   not change production code for the fix. The only commits on top of {base_head}
   are `prereq:` and `test-port:`. Work on the detached HEAD: never check out,
   reset or commit on {target_branch} or {source_branch}.

5. RED VALIDITY. {build_instruction}

6. RECORD. Write {result_path} first, then {report_path} (both at the exact paths
   given above; do not rebuild them from the target branch name) with at most 5
   bullets per task and at most ~2 KB. Do not run commands just to document them. Stop by ~40
   tool calls; combine related checks into one command and issue independent tool
   calls in the same turn. Then stop.
"""

    def prompt(self) -> str:
        if self.skip_build:
            build_instruction = (
                "Skip the build only if no path the fix touches is a missing\n"
                "   package and every import the fix adds already resolves on the\n"
                "   target; otherwise run it. Phase 1 runs the full build and test."
            )
        else:
            build_instruction = (
                f"Run the build (`{self.build_command}`). It may fail only on "
                f"symbols the\n   fix introduces; fix nothing else. Do not run the "
                f"full test suite\n   (`{self.test_command}`); Phase 1 does that."
            )
        return self.prompt_template.format(
            context=self.context,
            external_context_section=self.external_context_section,
            fix_diff=self.fix_diff,
            source_branch=self.source_branch,
            target_branch=self.target_branch,
            fix_commit=self.fix_commit,
            base_head=self.base_head,
            build_command=self.build_command,
            test_command=self.test_command,
            seed_count=len(self.seed_files),
            seed_note=(
                "\n".join(f"  - {f}" for f in self.seed_files)
                if len(self.seed_files) <= 25
                else (
                    (
                        f"  (exact list: `git diff --name-only {self.fix_commit}^1 "
                        f"{self.fix_commit}`; the stat above names a capped prefix)"
                    )
                    if self.seed_files
                    else "  (none reported)"
                )
            ),
            result_path=self.result_path,
            report_path=self.report_path,
            schema=self._schema,
            facts=self.facts or "(none computed)",
            build_instruction=build_instruction,
        )


@dataclass
class FusedResolutionPrompt:
    """Single-session Phase 2+3a prompt.

    The cherry-pick is already in progress. The session resolves every conflict,
    completes and adapts the backport, builds and tests it, runs the project
    checks and regeneration, reviews the result, and commits once.
    """

    context: str
    fix_diff: str
    fix_commit: str
    conflicted_files: list[str]
    triage_assessment: str
    build_command: str
    test_command: str
    check_commands: list[str]
    regeneration_commands: list[str]
    files_to_skip: list[str]
    baseline_ref: str
    target_branch: str
    report_path: str
    followup_fixes: str = ""
    external_context_section: str = ""
    # Task E duplicates the separate triage-blind review (Phase 3a.2); keep it
    # only when that review is disabled.
    self_review: bool = True

    prompt_template: ClassVar[str] = """\
{context}
{external_context_section}

You are the Backport Resolution Agent. The cherry-pick of {fix_commit} onto
{target_branch} is in progress. Finish the backport in this one session.

## The fix

<fix_diff>
{fix_diff}
</fix_diff>

## Conflicted files
{conflicted_files}

## Semantic triage
<triage_assessment>
{triage_assessment}
</triage_assessment>

## Tasks

A. RESOLVE every conflict. For each hunk: a line the fix adds or modifies takes the
   fix's bytes exactly; a line the fix does not touch keeps the target's bytes; never
   "improve" either side. Adapt a call site only on target-tree evidence (the symbol
   is missing or a signature/value differs on {baseline_ref}).

B. COMPLETE the backport. Port anything the fix needs that the cherry-pick did not
   bring: for a path the fix adds that does not exist at {baseline_ref}, start from
   the fix's bytes (`git checkout {fix_commit} -- <path>`) and adapt what the target
   requires. Do not port unrelated upstream work or features the fix does not need.

C. BUILD and TEST. Run `{build_command}` and `{test_command}`; fix every regression
   the port caused. Do not weaken, delete, or skip the ported tests. A check that
   already passed does not need to run again.

D. CHECKS and REGENERATION. Run the project checks and fix what they flag:
{check_commands}
   A formatting failure in your own diff is yours to fix: use the formatter's
   in-place mode or the repository's update script. Run the regeneration commands:
{regeneration_commands}
   Keep generated output only if the build still passes.

{review_task}
F. COMMIT and RECORD. Confirm no conflict markers remain (`git grep -n '<<<<<<<'`).
   Stage only source changes and commit once with a descriptive message; no
   build scratch, caches, or test-run output (logs, `.diffs`, regression or
   coverage files). Write {report_path} (outside the repository; use this exact
   absolute path, do not rebuild it from the target branch name) with one
   section per task and the final build/test/check results. Then stop; no further
   verification passes after the report.

## Rules
- Batch independent tool calls in one turn and combine related reads and checks
  into one command; aim to finish within ~120 tool calls.
- Files to skip (do not port): {files_to_skip}
- Stay on the detached HEAD; never check out, reset or commit on {target_branch}.
- Do not edit files outside the fix's scope; do not revert the fix; no network.
{followup_section}"""

    def prompt(self) -> str:
        followup_section = ""
        if self.followup_fixes.strip():
            followup_section = (
                "\n## Upstream follow-ups (informational, do not port)\n"
                f"{self.followup_fixes}\n"
            )
        checks = _bullets(
            [f"`{cmd}`" for cmd in self.check_commands], "  (none reported by triage)"
        )
        regen = _bullets([f"`{cmd}`" for cmd in self.regeneration_commands], "  (none)")
        skipped = _bullets(self.files_to_skip, "  (none)")
        conflicts = _bullets(
            self.conflicted_files, "  (none — the cherry-pick applied cleanly)"
        )
        return self.prompt_template.format(
            context=self.context,
            fix_diff=self.fix_diff,
            fix_commit=self.fix_commit,
            target_branch=self.target_branch,
            conflicted_files=conflicts,
            triage_assessment=self.triage_assessment or "  (none)",
            build_command=self.build_command,
            test_command=self.test_command,
            check_commands=checks,
            regeneration_commands=regen,
            files_to_skip=skipped,
            baseline_ref=self.baseline_ref,
            report_path=self.report_path,
            followup_section=followup_section,
            external_context_section=self.external_context_section,
            review_task=(
                f"E. REVIEW. Compare `git diff {self.baseline_ref} HEAD` with the "
                "fix. For every\n"
                "   symbol the fix adds or changes, confirm it exists on the target\n"
                "   or was deliberately adapted, and fix what is missing."
                if self.self_review
                else ""
            ),
        )
