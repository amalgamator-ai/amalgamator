# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Autonomous build-test-fix loop prompt for Phase 4b.

The last-resort escalation: a single long-running agent that iterates
build → test → targeted fix until clean or retries are exhausted, reporting
back through a success/failure file.

The pipeline owns every commit — this agent only edits the working tree, and
run_bug_fix._commit_recovery_edits picks the edits up afterwards.
"""

import os
from dataclasses import dataclass
from typing import ClassVar


@dataclass
class RunAndFixPrompt:
    context: str
    build_command: str
    test_command: str
    build_dir: str
    max_build_test_retries: int
    output_failure_file: str
    output_success_file: str
    output_failure_path: str
    output_success_path: str
    # Non-empty only in wall-time mode; mentions tools that mode provides.
    check_protocol: str = ""
    prompt_template: ClassVar[str] = """

{context}

<definitions>
<build_command>
{build_command}
</build_command>
<test_command>
{test_command}
</test_command>
<build_dir>
{build_dir}
</build_dir>
<max_build_test_retries>
{max_build_test_retries}
</max_build_test_retries>
<output_failure_file>
{output_failure_path}
</output_failure_file>
<output_success_file>
{output_success_path}
</output_success_file>
</definitions>

<definition_explanations>
- <build_command> is the shell command to compile the target branch incrementally. Run from <build_dir>.
- <test_command> is the shell command to run the relevant test suite. Run from <build_dir>.
- <build_dir> is the working directory from which both commands are invoked.
- <max_build_test_retries> is the maximum number of build-test-fix iterations before stopping.
- <output_failure_file> is the absolute path where the failure log must be written if retries are exhausted.
- <output_success_file> is the absolute path where the success summary must be written when all tests pass.
- Both paths are exact. Do not prepend a directory to them and do not place them elsewhere.
</definition_explanations>

<instructions>
The goal of this task is to autonomously drive a build-test-fix loop until both the build and tests are clean. Think hard and follow these guidelines:

IMPORTANT: The checkout under <build_dir> already contains <target_branch> with the ported fix applied (it may be a detached worktree, so `git branch --show-current` can legitimately print nothing). ALL code analysis, reading, and modifications MUST happen in this checkout only. Do NOT switch branches, check out other refs, or examine other branches' versions of the code.

- Run <build_command> from <build_dir>.
    - Use all available CPUs (the command already specifies this).
    - If the build succeeds, proceed to running the tests.
{check_protocol}    - If the build fails:
        - Inspect the compiler/linker output carefully to identify the root cause.
        - Apply a targeted fix to the source code (ON THE TARGET BRANCH ONLY).
        - Do NOT do a full clean rebuild unless the error is explicitly caused by a stale artifact. Never do a speculative clean rebuild.
        - Retry the build.
- On a successful build, run <test_command> from <build_dir>.
    - If all tests pass, the loop is complete.
        - Write a success summary to the exact path <output_success_file> with:
            Line 1: "SUCCESS"
            Line 2: Number of retries used (e.g. "Retries: 1/5")
            Remaining lines: full test output and a summary of any fixes applied during the loop.
        - Stop.
    - If tests fail:
        - Inspect the test output carefully.
        - Identify the root cause -- may be in the fix code or in the ported tests.
        - Apply a targeted fix.
        - Recompile using <build_command> (incremental).
        - Rerun <test_command>.
- Count each complete build+test attempt as one retry. Repeat until clean or <max_build_test_retries> is exhausted.
- Keep the checkout clean: your code fixes are committed automatically, but build/test output is not allowed in the repository. Run <build_command> and <test_command> from <build_dir>; generated artifacts, unpacked sources, or other files your commands create that are not part of the fix must not be left in the checkout when you write the result file — remove them (or confine them to <build_dir> if it lives outside the checkout).
- If retries are exhausted:
    - Write the final build/test output and a summary of all attempted fixes to the exact path <output_failure_file>.
    - Stop. Do not attempt further fixes.
</instructions>

<output>
- If successful: write the success summary to <output_success_file>. First line must be "SUCCESS".
- If retries exhausted: write the failure summary to <output_failure_file>. Do not write the success file.
</output>

"""

    def prompt(self) -> str:
        return self.prompt_template.format(
            context=self.context,
            build_command=self.build_command,
            test_command=self.test_command,
            build_dir=self.build_dir,
            max_build_test_retries=self.max_build_test_retries,
            output_failure_file=self.output_failure_file,
            output_success_file=self.output_success_file,
            output_failure_path=self.output_failure_path,
            output_success_path=self.output_success_path,
            check_protocol=self.check_protocol,
        )


RUN_AND_FIX_FAILURE_FILE = "run_and_fix_failure.txt"
RUN_AND_FIX_SUCCESS_FILE = "run_and_fix_success.txt"


def gen_RunAndFixPrompt(
    context: str,
    build_command: str,
    test_command: str,
    build_dir: str,
    max_build_test_retries: int,
    output_dir: str | None = None,
    wall_optimizations: bool = False,
) -> RunAndFixPrompt:
    check_protocol = (
        "    - Run the build and test with `run_checks`: it returns exit codes,\n"
        "      error lines, a log tail and the full log path. Read that summary;\n"
        "      do not paste logs into the conversation and do not re-run a check\n"
        "      that already passed.\n"
        if wall_optimizations
        else ""
    )
    return RunAndFixPrompt(
        context=context,
        build_command=build_command,
        test_command=test_command,
        build_dir=build_dir,
        max_build_test_retries=max_build_test_retries,
        output_failure_file=RUN_AND_FIX_FAILURE_FILE,
        output_success_file=RUN_AND_FIX_SUCCESS_FILE,
        output_failure_path=os.path.join(output_dir or "", RUN_AND_FIX_FAILURE_FILE),
        output_success_path=os.path.join(output_dir or "", RUN_AND_FIX_SUCCESS_FILE),
        check_protocol=check_protocol,
    )
