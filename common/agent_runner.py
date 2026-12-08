# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic agent runner with tool-use loop.

Provides two concrete runners behind a common interface:

* **ClaudeAgentRunner** — delegates to the existing ``claude_run()`` via the
  Claude Agent SDK.  Zero behaviour change for Claude users.
* **LiteLLMAgentRunner** — implements a tool-use loop on top of LiteLLM's
  function-calling support.  Works with any model that speaks the OpenAI
  tool-calling protocol (Qwen, Llama, Mistral, GPT, Gemini, …).

The top-level :func:`agent_run` dispatches automatically based on the model
name: Claude models go through the SDK, everything else through LiteLLM.

Context window management
~~~~~~~~~~~~~~~~~~~~~~~~~
The LiteLLM loop implements adaptive context management so it works within
any model's context limit (100K, 262K, etc.):

* **Tier 1** – tool output caps scale with the context budget.
* **Tier 2** – a pre-call token estimate triggers compaction at 80%.
* **Tier 3** – anchored iterative summarization compresses the stale
  middle of the conversation while preserving the system prompt, original
  task, and recent tail.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import signal
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

from colorama import Fore, Style

if TYPE_CHECKING:
    from common.model_registry import ModelProfile

log = logging.getLogger(__name__)


def _iteration_limit() -> int:
    """Iteration ceiling, overridable from the environment.

    Effectively unlimited by default: the agent stops when it has no more tool
    calls. A model that does not converge (retrying failing tools forever) is
    bounded from outside rather than silently burning tokens. A malformed value
    is a typo, not a reason to fail the import.
    """
    raw = os.environ.get("AMALGAMATOR_MAX_AGENT_ITERATIONS")
    if raw is None:
        return 9999
    try:
        return int(raw)
    except ValueError:
        log.warning(
            "AMALGAMATOR_MAX_AGENT_ITERATIONS=%r is not an integer — using 9999",
            raw,
        )
        return 9999


MAX_AGENT_ITERATIONS = _iteration_limit()
# After a wall-budget wrap-up request, allow this many further iterations for
# the model to commit, write its report and stop before the loop ends.
WALL_WRAPUP_GRACE_ITERS = 25
# An assistant turn with neither text nor tool calls is a failed turn, not a
# decision to stop: the model can return one spuriously mid-session. Retry it
# a couple of times before concluding that the session really is over.
EMPTY_RESPONSE_RETRIES = 2


def _litellm_completion_with_streaming(stream: bool = True, **kwargs):
    """Call litellm.completion(), using streaming to avoid proxy timeouts.

    When stream=True (default), collects all chunks and reconstructs a
    response object that is API-compatible with the non-streaming response.
    This prevents OpenShift/nginx proxy 504 timeouts because the gateway sees
    data flowing from the first token onward.

    Falls back to non-streaming if the model/endpoint doesn't support it.
    """
    import litellm

    if not stream:
        return litellm.completion(**kwargs)

    try:
        response_stream = litellm.completion(stream=True, **kwargs)
        return litellm.stream_chunk_builder(
            list(cast(Any, response_stream)),
            messages=kwargs.get("messages", []),
        )
    except Exception as e:
        # If streaming fails (model doesn't support it), fall back gracefully
        log.warning("Streaming failed (%s), retrying without streaming", e)
        return litellm.completion(**kwargs)


DEFAULT_BASH_TIMEOUT = 600
DEFAULT_CONTEXT_LENGTH = 128_000
COMPACTION_THRESHOLD_PCT = 0.80
KEEP_RECENT_TOKENS = 40_000
# Deterministic history elision. Large-context models otherwise accumulate
# every tool result for the whole session; each later turn resends them, so a
# long session pays a quadratic token bill. Above this budget, stale tool
# output and old assistant reasoning become short markers; the recent tail
# (the part the model still needs to act on) stays verbatim.
PRUNE_CONTEXT_TOKENS = 120_000
PRUNE_KEEP_RECENT_TOKENS = 60_000
_ELIDED_ASSISTANT_CHARS = 400


# ── Tool definitions (OpenAI function-calling schema) ────────────────────────

_CLAUDE_TO_LITELLM_TOOL = {
    "Read": "read_file",
    "Write": "write_file",
    "Bash": "bash",
}


class ToolFunction(TypedDict):
    name: str
    description: str
    parameters: dict[str, object]


class ToolSchema(TypedDict):
    type: str
    function: ToolFunction


ALL_TOOL_SCHEMAS: list[ToolSchema] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative path to the file.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file, creating or overwriting it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative path to the file.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The full content to write.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command and return stdout + stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute.",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


WALL_TOOL_SCHEMAS: list[ToolSchema] = [
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": (
                "Apply a unified diff (git diff format) to the working tree. "
                "Use this instead of rewriting whole files: it costs far fewer "
                "output tokens and leaves unrelated lines untouched."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "string",
                        "description": (
                            "Unified diff text with ---/+++/@@ hunks. Paths are "
                            "relative to the repository root."
                        ),
                    },
                },
                "required": ["patch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace one exact occurrence of old_string with new_string in "
                "a file. Cheaper than write_file for small edits; old_string "
                "must appear exactly once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path."},
                    "old_string": {
                        "type": "string",
                        "description": "Exact text to replace (one occurrence).",
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "batch",
            "description": (
                "Run several tool calls in one request. Use it for independent "
                "reads, edits or commands so the session needs fewer turns."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "description": (
                            'Actions to run in order, each {"tool": "<name>", '
                            '"args": {...}}.'
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "tool": {"type": "string"},
                                "args": {"type": "object"},
                            },
                            "required": ["tool", "args"],
                        },
                    },
                },
                "required": ["actions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_checks",
            "description": (
                "Run build/test commands and get a compact summary: exit code, "
                "error/failure lines, the log tail and the full log path. "
                "Prefer this over bash for builds and test suites; the full log "
                "stays out of the conversation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "commands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Shell commands to run in order.",
                    },
                    "label": {
                        "type": "string",
                        "description": "Optional label for the log file.",
                    },
                },
                "required": ["commands"],
            },
        },
    },
]


WALL_BASH_SCHEMA: ToolSchema = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Run one or more shell commands in order and return their combined "
            "stdout + stderr. Pass `commands` to run several independent "
            "commands in a single turn instead of one call per command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute.",
                },
                "commands": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Several shell commands, run in order.",
                },
            },
        },
    },
}


WALL_TOOL_NAMES = {s["function"]["name"] for s in WALL_TOOL_SCHEMAS}
_ALL_WALL_AWARE_NAMES = {
    s["function"]["name"] for s in ALL_TOOL_SCHEMAS
} | WALL_TOOL_NAMES

# A 20-action batch must not flood the context in one turn.
_BATCH_RESULT_CHARS = 2_000
_BATCH_MAX_ACTIONS = 20


WALL_SYSTEM_SUFFIX = """

## Edit and check protocol
- For every file edit use edit_file (one exact replacement) or apply_patch
  (several hunks). Do not create or modify source files with shell redirects,
  `sed -i`, or inline python. write_file is for new files only. Bulk ports that
  copy bytes from another commit may still use `git checkout <ref> -- <path>`.
- Run every build and test command with run_checks: it returns the exit code,
  the error lines and a log path. Do not wrap the same command in bash, do not
  paste logs, and do not re-read a log its summary already covered.
- Never re-read an unchanged file or repeat a check that already passed.
- Stop as soon as the task's required result/report file and commit exist.
"""


def _filter_tools(
    allowed_tools: list[str] | None, wall_optimizations: bool = False
) -> list[ToolSchema]:
    """Return tool schemas filtered by the config's allowed_tools list.

    Maps Claude SDK names (Read, Write, Bash) to LiteLLM names
    (read_file, write_file, bash).  Returns all tools if the allowlist
    is empty or None.  With *wall_optimizations* the wall-time tools are
    added on top of the allowlist: they are session-internal equivalents
    of the same file and shell access.
    """
    if not allowed_tools:
        filtered = list(ALL_TOOL_SCHEMAS)
    else:
        allowed = {_CLAUDE_TO_LITELLM_TOOL.get(t, t) for t in allowed_tools}
        filtered = [
            s for s in ALL_TOOL_SCHEMAS if s["function"]["name"] in allowed
        ] or list(ALL_TOOL_SCHEMAS)
    if wall_optimizations:
        # A wall tool widens an allowlisted capability, it must not grant a
        # new one: patch/edit need write access, checks/batch need shell.
        allowed = {s["function"]["name"] for s in filtered}
        wall = list(WALL_TOOL_SCHEMAS)
        if "write_file" not in allowed:
            wall = [
                s
                for s in wall
                if s["function"]["name"] not in ("apply_patch", "edit_file")
            ]
        if "bash" not in allowed:
            wall = [
                s for s in wall if s["function"]["name"] not in ("run_checks", "batch")
            ]
        else:
            filtered = [
                WALL_BASH_SCHEMA if s["function"]["name"] == "bash" else s
                for s in filtered
            ]
        filtered = filtered + wall
    return filtered


# ── XML tool-call fallback (explicit opt-in) ────────────────────────────────
#
# Some models (DeepSeek V4 Flash notably) occasionally emit Claude-style XML
# tool invocations in the message content — e.g.
#
#     <bash><command>git status</command></bash>
#
# instead of structured OpenAI ``tool_calls``. Without a fallback the loop
# treats that response as a final answer and ends the session, which surfaces
# upstream as "ended without writing a result file".
#
# The fallback is OFF by default (``ClaudeConfig.xml_tool_fallback``): normal
# assistant prose must never reach the tool-execution boundary. When enabled,
# the invocation format is unambiguous — the ENTIRE message must consist of
# one or more tool blocks, with no surrounding prose or Markdown fence.
# Well-formed blocks execute; malformed blocks are reported back as errors
# instead of executing, so the model can correct itself.

_XML_TOOL_TAG_RE = re.compile(
    r"<(bash|Bash|read_file|Read|write_file|Write)>(.*?)</\1>",
    re.DOTALL,
)
_XML_ARG_TAG_RE = re.compile(
    r"<(command|path|content)>(.*?)</\1>",
    re.DOTALL,
)

_XML_TOOL_ALIAS = {
    "Bash": "bash",
    "Read": "read_file",
    "Write": "write_file",
}

# Consecutive-signature comparison misses alternation (valid -> malformed ->
# valid -> ...) because the signature ping-pongs.  Detect short repeating
# cycles in a bounded history instead of capping legitimate distinct calls.
_XML_SIG_WINDOW = 12
_XML_SIG_MIN_CYCLES = 4


def _has_repeating_xml_sig(sigs: list[str]) -> bool:
    """Return True when *sigs* ends in a period 2-3 repeating cycle."""
    for period in (2, 3):
        needed = period * _XML_SIG_MIN_CYCLES
        if len(sigs) < needed:
            continue
        tail = sigs[-needed:]
        if all(tail[i] == tail[i % period] for i in range(len(tail))):
            return True
    return False


def _parse_xml_tool_message(text: str) -> tuple[list[tuple[str, dict]], list[str]]:
    """Parse a message that consists entirely of XML tool blocks.

    Returns ``(calls, errors)``.  Prose, quoted examples, and fenced code
    return ``([], [])`` so they stay text.  A block that is a tool invocation
    but is missing required arguments is reported in *errors* so the model can
    correct it; nothing from that block is executed.

    Duplicate argument tags keep the last value, in line with this simple
    compatibility parser.  XML entities are not decoded (``&amp;`` stays
    literal), which is acceptable for a fallback shim.
    """
    if not text or "<" not in text:
        return [], []
    stripped = text.strip()
    calls: list[tuple[str, dict]] = []
    errors: list[str] = []
    spans: list[tuple[int, int]] = []
    for m in _XML_TOOL_TAG_RE.finditer(stripped):
        spans.append(m.span())
        name = _XML_TOOL_ALIAS.get(m.group(1), m.group(1))
        body = m.group(2)
        args: dict[str, str] = {}
        for am in _XML_ARG_TAG_RE.finditer(body):
            args[am.group(1)] = am.group(2)
        if name == "bash":
            if "command" in args:
                calls.append(("bash", {"command": args["command"]}))
            else:
                errors.append("Malformed <bash> tool block: missing <command>.")
        elif name == "read_file":
            if "path" in args:
                calls.append(("read_file", {"path": args["path"]}))
            else:
                errors.append("Malformed <read_file> tool block: missing <path>.")
        elif name == "write_file":
            missing = [tag for tag in ("path", "content") if tag not in args]
            if missing:
                tags = ", ".join(f"<{tag}>" for tag in missing)
                errors.append(f"Malformed <write_file> tool block: missing {tags}.")
            else:
                calls.append(
                    ("write_file", {"path": args["path"], "content": args["content"]})
                )
    if not spans:
        return [], []
    # Anything outside the recognized blocks means this was an explanation
    # ("Here is an example, do not execute it: ..."), not an invocation.
    remainder = []
    last = 0
    for start, end in spans:
        remainder.append(stripped[last:start])
        last = end
    remainder.append(stripped[last:])
    if "".join(remainder).strip():
        return [], []
    return calls, errors


# ── Context window management ────────────────────────────────────────────────


def _resolve_context_length(model: str, configured: int | None) -> int:
    """Determine the context window size for the model.

    Priority: explicit config > litellm model info > default 128K.
    """
    if configured and configured > 0:
        return configured
    try:
        import litellm

        info = litellm.get_model_info(model)
        max_input = info.get("max_input_tokens") or info.get("max_tokens")
        if max_input and max_input > 0:
            return max_input
    except Exception:
        pass
    return DEFAULT_CONTEXT_LENGTH


def _tool_output_caps(context_length: int) -> tuple[int, int]:
    """Return (read_cap, bash_cap) in chars, scaled to context budget."""
    if context_length >= 200_000:
        return 50_000, 30_000
    if context_length >= 100_000:
        return 20_000, 15_000
    return 10_000, 8_000


def _repo_state(cwd: str) -> str | None:
    """HEAD plus tracked-file status, to detect read-only (idle) turns.

    One porcelain-v2 call carries ``branch.oid`` and the dirty set; untracked
    build scratch is excluded so it cannot reset the counter on every turn.
    """
    try:
        return subprocess.run(
            ["git", "status", "--porcelain=v2", "--branch", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except Exception:
        return None


def _estimate_tokens(model: str, messages: list[dict]) -> int:
    """Fast local token estimate via LiteLLM (tiktoken fallback)."""
    try:
        import litellm

        return litellm.token_counter(model=model, messages=messages)
    except Exception:
        total_chars = sum(len(m.get("content", "")) for m in messages)
        for m in messages:
            for tc in m.get("tool_calls", []):
                total_chars += len(tc.get("function", {}).get("arguments", ""))
        return total_chars // 4


def _find_pair_boundary(messages: list[dict], idx: int) -> int:
    """Walk backward from *idx* to the start of its tool_call group.

    If *idx* points at a ``tool`` result, walk back past consecutive
    ``tool`` messages to find the parent ``assistant`` message (the one
    with ``tool_calls``).  Return that index so the whole group is
    included in the tail.

    Stops after finding the *current* group's assistant — does **not**
    continue through earlier groups.
    """
    if idx <= 0 or idx >= len(messages):
        return max(idx, 0)

    if messages[idx]["role"] != "tool":
        return idx

    while idx > 0 and messages[idx]["role"] == "tool":
        idx -= 1

    return idx


def _recent_tail_start(model: str, messages: list[dict], keep_tokens: int) -> int:
    """Index where the verbatim recent tail begins (never splits a tool pair)."""
    tail_start = len(messages)
    tail_tokens = 0
    while tail_start > 2:
        candidate = tail_start - 1
        msg_tokens = _estimate_tokens(model, [messages[candidate]])
        if tail_tokens + msg_tokens > keep_tokens:
            break
        tail_tokens += msg_tokens
        tail_start = candidate
    return _find_pair_boundary(messages, tail_start)


def _effective_elision(
    ctx_budget: int, prune_budget: int, keep_tokens: int
) -> tuple[int, int]:
    """Trigger and keep thresholds, clamped so keep never defeats the trigger."""
    trigger = min(ctx_budget, prune_budget)
    keep = min(keep_tokens, max(4_000, trigger // 2))
    return trigger, keep


_ELIDED_TOOL_ARGS = '{"elided": true}'
_ELIDED_CALL_PREVIEW_CHARS = 120
_ELIDED_MARKERS = (
    "[earlier tool output elided:",
    "[earlier tool results elided:",
)


def _short_tool_call(arguments: str) -> str:
    """One-line signature for a stale tool call's arguments.

    The command/path survives in the paired result marker so the model still
    knows what it did, without resending the full heredoc or script.
    """
    text = ""
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        for key in ("command", "path", "content"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                text = value
                break
    if not text:
        text = str(arguments or "")
    return " ".join(text.split())[:_ELIDED_CALL_PREVIEW_CHARS]


def _already_elided(content: str) -> bool:
    return content.startswith(_ELIDED_MARKERS) or content.endswith("[... elided]")


def _elide_stale_history(
    model: str,
    messages: list[dict],
    keep_recent_tokens: int = PRUNE_KEEP_RECENT_TOKENS,
) -> tuple[list[dict], int]:
    """Replace stale tool output, reasoning and call arguments with markers.

    Preserves the head (system + original task) and the most recent
    *keep_recent_tokens* verbatim. Messages are shortened, never dropped, so
    assistant ``tool_calls`` stay paired with their results and the request
    remains valid. Stale call *arguments* are elided too: they accumulate for
    the whole session, so they become a small valid placeholder while ids and
    function names are kept and a one-line signature is folded into the paired
    result marker.
    """
    tail_start = _recent_tail_start(model, messages, keep_recent_tokens)
    if tail_start <= 2:
        return messages, 0

    result = list(messages)
    signatures: dict[str, str] = {}
    for msg in result[2:tail_start]:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            function = call.get("function") or {}
            call_id = call.get("id")
            arguments = function.get("arguments")
            if call_id and isinstance(arguments, str) and arguments:
                signatures[call_id] = _short_tool_call(arguments)

    elided = 0
    for idx in range(2, tail_start):
        msg = result[idx]
        role = msg.get("role")
        changed = False

        if role == "assistant" and msg.get("tool_calls"):
            calls = []
            for call in msg["tool_calls"]:
                function = call.get("function") or {}
                arguments = function.get("arguments")
                if (
                    isinstance(arguments, str)
                    and arguments
                    and arguments != _ELIDED_TOOL_ARGS
                ):
                    calls.append(
                        {
                            **call,
                            "function": {**function, "arguments": _ELIDED_TOOL_ARGS},
                        }
                    )
                    changed = True
                else:
                    calls.append(call)
            if changed:
                msg = {**msg, "tool_calls": calls}

        content = msg.get("content")
        if isinstance(content, str) and content and not _already_elided(content):
            if role == "tool":
                call_id = msg.get("tool_call_id")
                signature = (
                    signatures.get(call_id) if isinstance(call_id, str) else None
                )
                suffix = f"; call: {signature}" if signature else ""
                msg = {
                    **msg,
                    "content": (
                        f"[earlier tool output elided: {len(content)} chars{suffix}]"
                    ),
                }
                changed = True
            elif role == "user" and content.lstrip().startswith("<tool_results>"):
                msg = {
                    **msg,
                    "content": f"[earlier tool results elided: {len(content)} chars]",
                }
                changed = True
            elif role == "assistant" and len(content) > _ELIDED_ASSISTANT_CHARS:
                msg = {
                    **msg,
                    "content": content[:_ELIDED_ASSISTANT_CHARS] + "\n[... elided]",
                }
                changed = True

        if changed:
            result[idx] = msg
            elided += 1
    return (result, elided) if elided else (messages, 0)


def _compact_messages(
    model: str,
    messages: list[dict],
    context_length: int,
    keep_recent_tokens: int = KEEP_RECENT_TOKENS,
    timing: StepTiming | None = None,
    profile: ModelProfile | None = None,
) -> list[dict]:
    """Compress the message history to fit within the context budget.

    Strategy (anchored iterative summarization):
    1. Protect the first 2 messages (system + original user task).
    2. Walk backward from the end to identify a "recent tail" that fits
       within *keep_recent_tokens*.  Never split tool_call/tool pairs.
    3. Summarize the "stale middle" via a cheap LLM call.
    4. If summarization fails, fall back to a simple sliding window that
       drops oldest tool_call/tool pairs until under budget.

    Returns a new list; the original is not mutated.
    """
    budget = int(context_length * COMPACTION_THRESHOLD_PCT)

    # ── 1. Identify protected head (system + user) ───────────────────────
    head = messages[:2]

    # ── 2. Walk backward to find recent tail ─────────────────────────────
    tail_start = _recent_tail_start(model, messages, keep_recent_tokens)
    if tail_start <= 2:
        log.warning(
            "Context compaction: recent tail covers entire history, "
            "nothing to compact"
        )
        return messages

    tail = messages[tail_start:]
    stale = messages[2:tail_start]

    if not stale:
        return messages

    log.info(
        "Context compaction: %d stale messages → summarize, "
        "keeping %d recent tail messages",
        len(stale),
        len(tail),
    )

    # ── 3. Summarize the stale middle ────────────────────────────────────
    summary_text = _summarize_stale(
        model, stale, context_length, timing=timing, profile=profile
    )

    if summary_text:
        compacted = (
            head
            + [
                {
                    "role": "user",
                    "content": (
                        "[Context Compaction — earlier conversation summarized]\n\n"
                        + summary_text
                    ),
                },
            ]
            + tail
        )
        new_estimate = _estimate_tokens(model, compacted)
        if new_estimate < budget:
            log.info(
                "Context compaction: %d tokens after summarization " "(budget %d)",
                new_estimate,
                budget,
            )
            return compacted
        log.warning(
            "Context compaction: summarized result still %d tokens "
            "(budget %d), falling back to sliding window",
            new_estimate,
            budget,
        )

    # ── 4. Fallback: sliding window ──────────────────────────────────────
    return _sliding_window_compact(model, messages, budget)


def _summarize_stale(
    model: str,
    stale: list[dict],
    context_length: int,
    timing: StepTiming | None = None,
    profile: ModelProfile | None = None,
) -> str | None:
    """Call the LLM to summarize stale conversation turns.

    If *timing* is provided, the token usage of the summarization call is
    added to it so cost tracking stays accurate.
    """
    conversation_text = []
    for msg in stale:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        if role == "assistant" and msg.get("tool_calls"):
            calls = ", ".join(
                tc["function"]["name"] for tc in msg.get("tool_calls", [])
            )
            conversation_text.append(f"[assistant called: {calls}]")
        elif role == "tool":
            preview = content[:500] if len(content) > 500 else content
            conversation_text.append(f"[tool result: {preview}]")
        else:
            preview = content[:1000] if len(content) > 1000 else content
            conversation_text.append(f"[{role}]: {preview}")

    joined = "\n".join(conversation_text)
    max_input_chars = min(len(joined), int(context_length * 0.4 * 4))
    if len(joined) > max_input_chars:
        joined = joined[:max_input_chars] + "\n[... truncated for summarization]"

    summarize_prompt = (
        "Summarize the following agent conversation for continuity. "
        "The agent is doing a code backport task. Preserve ALL of the following:\n\n"
        "CODE DETAILS (most critical — do not lose these):\n"
        "- Exact function signatures seen or written (name, parameters, return types)\n"
        "- Exact variable names, struct fields, interface methods\n"
        "- Exact import paths and package names\n"
        "- Any code blocks the agent wrote or decided on — quote them verbatim if short\n"
        "- File paths read, written, or modified and what was found in them\n"
        "- Exact conflict resolutions decided (what was kept vs discarded)\n\n"
        "TASK STATE:\n"
        "- Current state (what succeeded, what failed, what is in progress)\n"
        "- Exact error messages, compiler errors, and exit codes\n"
        "- Key decisions made and their rationale\n"
        "- Any commands run and their outcomes\n"
        "- What files still need to be modified\n\n"
        "FORMAT: Write structured bullet points per file/topic. "
        "Do NOT compress code details into vague prose — "
        "exact names and signatures matter for the agent to continue correctly.\n\n"
        "CONVERSATION:\n" + joined
    )
    try:
        from common.llm_client import build_request_kwargs

        extra = build_request_kwargs(model, profile=profile, default_max_tokens=32768)
        # Compaction produces text, never new tool calls.
        for key in ("tools", "tool_choice", "parallel_tool_calls"):
            extra.pop(key, None)

        response = _litellm_completion_with_streaming(
            model=model,
            messages=[
                {"role": "system", "content": "You are a precise summarizer."},
                {"role": "user", "content": summarize_prompt},
            ],
            **extra,
        )
        if timing and response.usage:
            timing.input_tokens += getattr(response.usage, "prompt_tokens", 0)
            timing.output_tokens += getattr(response.usage, "completion_tokens", 0)
        text = response.choices[0].message.content or ""
        log.info("Context compaction summary: %d chars", len(text))
        return text.strip()
    except Exception as e:
        log.warning("Context compaction summarization failed: %s", e)
        return None


def _sliding_window_compact(
    model: str,
    messages: list[dict],
    budget: int,
) -> list[dict]:
    """Drop oldest tool_call/tool pairs until messages fit within budget.

    Always preserves the first 2 messages (system + user).
    """
    result = list(messages)
    idx = 2
    while idx < len(result) - 2:
        est = _estimate_tokens(model, result)
        if est <= budget:
            break
        msg = result[idx]
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            n_tools = len(msg["tool_calls"])
            del result[idx : idx + 1 + n_tools]
            log.debug(
                "Sliding window: dropped assistant + %d tool results " "at idx %d",
                n_tools,
                idx,
            )
            continue
        if msg["role"] in ("assistant", "user") and not msg.get("tool_calls"):
            del result[idx]
            continue
        idx += 1

    est = _estimate_tokens(model, result)
    log.info(
        "Sliding window compaction: %d messages, %d tokens (budget %d)",
        len(result),
        est,
        budget,
    )
    return result


# ── Tool execution ───────────────────────────────────────────────────────────


def _normalize_args(name: str, arguments: dict) -> dict:
    """Fix common malformed argument patterns from weaker models.

    Some models emit ``{"argument_name": "command", "argument_value": "ls"}``
    instead of ``{"command": "ls"}``.  Detect and repair these.
    """
    if "argument_name" in arguments and "argument_value" in arguments:
        return {arguments["argument_name"]: arguments["argument_value"]}
    return arguments


def _execute_tool(
    name: str,
    arguments: dict,
    cwd: str,
    bash_timeout: int = DEFAULT_BASH_TIMEOUT,
    read_cap: int = 50_000,
    bash_cap: int = 30_000,
    wall_optimizations: bool = False,
    allowed_names: set[str] | None = None,
    confinement: PathConfinement | None = None,
) -> str:
    """Execute a single tool call and return the result as a string."""
    arguments = _normalize_args(name, arguments)
    try:
        if name == "read_file":
            return _tool_read_file(
                arguments["path"], cwd, max_chars=read_cap, confinement=confinement
            )
        elif name == "write_file":
            return _tool_write_file(
                arguments["path"], arguments["content"], cwd, confinement=confinement
            )
        elif name == "bash":
            commands = arguments.get("commands")
            if isinstance(commands, list) and commands:
                return _tool_bash_many(
                    [str(c) for c in commands],
                    cwd,
                    timeout=bash_timeout,
                    max_chars=bash_cap,
                )
            return _tool_bash(
                arguments["command"], cwd, timeout=bash_timeout, max_chars=bash_cap
            )
        elif name == "apply_patch" and wall_optimizations:
            return _tool_apply_patch(arguments["patch"], cwd, confinement=confinement)
        elif name == "edit_file" and wall_optimizations:
            return _tool_edit_file(
                arguments["path"],
                arguments["old_string"],
                arguments["new_string"],
                cwd,
                confinement=confinement,
            )
        elif name == "batch" and wall_optimizations:
            return _tool_batch(
                arguments["actions"],
                cwd,
                bash_timeout=bash_timeout,
                read_cap=read_cap,
                bash_cap=bash_cap,
                allowed_names=allowed_names,
                confinement=confinement,
            )
        elif name == "run_checks" and wall_optimizations:
            return _tool_run_checks(
                arguments["commands"],
                cwd,
                label=str(arguments.get("label", "") or ""),
                timeout=bash_timeout,
                max_chars=bash_cap,
            )
        else:
            return f"Error: unknown tool '{name}'"
    except KeyError as e:
        return f"Error: missing required argument {e} for tool '{name}'. Expected args: {_expected_args(name)}"
    except Exception as e:
        # A malformed model-supplied argument must not abort the whole session:
        # the model gets an actionable error and can retry.
        log.warning("Tool %r failed: %s", name, e)
        return f"Error: tool '{name}' failed: {e}"


def _expected_args(name: str) -> str:
    specs = {
        "read_file": "path",
        "write_file": "path, content",
        "bash": "command",
        "apply_patch": "patch",
        "edit_file": "path, old_string, new_string",
        "batch": "actions",
        "run_checks": "commands",
    }
    return specs.get(name, "unknown")


@dataclass(frozen=True)
class PathConfinement:
    """Boundary for the generic loop's file tools.

    ``read_file``, ``write_file``, ``edit_file`` and ``apply_patch`` may only
    touch paths inside ``root`` — the session working directory, which is the
    disposable worktree in backport runs — plus the exact paths declared in
    ``extra_paths`` (out-of-tree artifacts a phase explicitly hands the
    session, such as the fused sessions' report files). ``extra_paths`` are
    exact file paths, not directories, compared after resolution; pass
    canonical spellings (a case-insensitive filesystem can otherwise make two
    spellings compare unequal). Symlinks are resolved before the check, so a
    link created inside the root cannot smuggle a path outside it. Writes
    additionally refuse any path with a ``.git`` component (case-insensitively,
    since macOS/Windows filesystems fold case): hooks and config there execute
    with the pipeline's own git calls.

    ``bash`` is deliberately not confined by this layer; it is the explicitly
    granted command channel (``run_checks`` is its compact build/test form).
    The Claude Agent SDK path is likewise untouched — its Read/Write tools
    run under the SDK's own permission system.
    """

    root: Path
    extra_paths: frozenset[Path] = frozenset()
    enabled: bool = True


def _default_confinement(cwd: str) -> PathConfinement:
    """Confinement used when a caller passes none: the session cwd as root."""
    return PathConfinement(root=Path(cwd or ".").resolve())


def _confined_path(
    path: str,
    cwd: str,
    confinement: PathConfinement | None,
    *,
    write: bool,
) -> Path | str:
    """Resolve *path* for a file tool, enforcing *confinement*.

    Returns the resolved path to use, or an error-message string the model
    can act on. ``None`` means the safe default (:func:`_default_confinement`).
    A disabled confinement keeps the legacy unconfined resolution so runs can
    ablate the boundary (``advanced.tool_path_confinement: false``).
    """
    if not isinstance(path, str) or not path:
        return "Error: path must be a non-empty string"
    raw = Path(path)
    if confinement is not None and not confinement.enabled:
        return raw if raw.is_absolute() else Path(cwd) / raw
    active = confinement or _default_confinement(cwd)
    root = active.root
    resolved = raw if raw.is_absolute() else root / raw
    try:
        # strict=False: writes may target not-yet-existing files. Resolution
        # follows symlinks in the existing prefix, which is exactly the
        # escape this check exists to catch.
        resolved = resolved.resolve(strict=False)
    except OSError:
        return (
            f"Error: cannot resolve '{path}' inside the session worktree "
            f"{root}; use a path relative to the worktree."
        )
    inside = resolved == root or resolved.is_relative_to(root)
    if not inside and resolved not in active.extra_paths:
        declared = (
            " This session may also use only these declared artifact paths: "
            + ", ".join(sorted(str(p) for p in active.extra_paths))
            if active.extra_paths
            else ""
        )
        return (
            f"Error: '{path}' resolves to {resolved}, outside the session "
            f"worktree {root}.{declared} Use a path relative to the worktree."
        )
    if write and any(part.lower() == ".git" for part in resolved.parts):
        return (
            f"Error: refusing the write to '{path}': a '.git' path component "
            "is git metadata (hooks and config there execute with the "
            "pipeline's own git calls). Edit tracked files in the worktree "
            "instead."
        )
    return resolved


# Git's quote.c escape table, so a quoted header decodes to the same bytes
# git will apply.
_QUOTED_PATH_ESCAPES = {
    "\\": "\\",
    '"': '"',
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}


def _unquote_diff_path(token: str) -> str:
    """Undo git's C-style quoting of unusual paths in diff headers."""
    if len(token) < 2 or not (token.startswith('"') and token.endswith('"')):
        return token
    body = token[1:-1]
    out: list[str] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in _QUOTED_PATH_ESCAPES:
                out.append(_QUOTED_PATH_ESCAPES[nxt])
                i += 2
                continue
            octal = body[i + 1 : i + 4]
            if len(octal) == 3 and all(c in "01234567" for c in octal):
                out.append(chr(int(octal, 8)))
                i += 4
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _patch_candidate_paths(patch: str) -> list[str]:
    """Extract every path a ``git apply`` of *patch* could touch.

    ``---``/``+++`` header lines carry every content change; ``diff --git``
    lines additionally cover mode-only changes. Header-like lines are only
    parsed in a file's header region: a hunk's added/removed lines can
    themselves begin with ``+++``/``---``, and a binary payload can begin with
    either, so those sections are skipped. ``/dev/null`` markers are not paths.

    A multi-file plain unified diff (no ``diff --git``) only validates its
    first file's headers; git's own ``..``/absolute/``.git`` rejection backstops
    the rest.
    """
    paths: list[str] = []
    # "header" before a file's first hunk, then "hunk" or "binary" until the
    # next ``diff --git`` section.
    section = "header"
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            section = "header"
            rest = line[len("diff --git ") :].strip()
            if " b/" in rest:
                left, right = rest.split(" b/", 1)
                for token in (left[2:] if left.startswith("a/") else left, right):
                    token = _unquote_diff_path(token.strip())
                    if token and token != "/dev/null":
                        paths.append(token)
            continue
        if line.startswith("GIT binary patch"):
            section = "binary"
            continue
        if section == "binary":
            continue
        if line.startswith("@@"):
            section = "hunk"
            continue
        if section == "hunk":
            continue
        if line.startswith("--- ") or line.startswith("+++ "):
            token = _unquote_diff_path(line[4:].split("\t")[0].strip())
            if token and token != "/dev/null":
                paths.append(token)
    return paths


def _path_candidates(raw: str) -> list[str]:
    """Both ladder interpretations of a patch path: ``-p0`` and ``-p1``."""
    candidates = [raw]
    if "/" in raw:
        stripped = raw.split("/", 1)[1]
        if stripped and stripped not in candidates:
            candidates.append(stripped)
    return candidates


def _symlink_target_violation(patch: str, root: Path) -> str | None:
    """Reject a patch-created or -modified symlink leaving the worktree.

    A ``120000`` hunk's body is the link target, not file content: the path
    headers validate where the link sits, this validates where it points.
    The mode can arrive as ``new file mode``/``new mode``, as the trailing
    mode of the ``index`` line (a *modified* link has no mode header), or be
    inferred from an existing symlink at the named path for hand-written
    patches that omit the mode entirely. Relative targets resolve from the
    link's parent directory, as the OS resolves them, and both the ``-p0``
    and ``-p1`` link locations are checked.
    """
    target_lines: list[str] = []
    link_paths: list[str] = []
    symlink = False
    explicit_mode = False
    in_hunk = False

    def existing_symlink() -> bool:
        for candidate in link_paths:
            path = Path(candidate)
            if not path.is_absolute():
                path = root / path
            try:
                if path.is_symlink():
                    return True
            except OSError:
                continue
        return False

    def check() -> str | None:
        target = "\n".join(target_lines)
        if not target or not link_paths:
            return None
        target_path = Path(target)
        for candidate in link_paths:
            link = Path(candidate)
            if not link.is_absolute():
                link = root / link
            resolved = (
                target_path.resolve(strict=False)
                if target_path.is_absolute()
                else (link.parent / target_path).resolve(strict=False)
            )
            if not (resolved == root or resolved.is_relative_to(root)):
                return (
                    f"Error: refusing the symlink '{candidate}' -> '{target}': "
                    f"the target resolves to {resolved}, outside the session "
                    f"worktree {root}."
                )
            if any(part.lower() == ".git" for part in resolved.parts):
                return (
                    f"Error: refusing the symlink '{candidate}' -> '{target}': "
                    "a '.git' path component is git metadata."
                )
        return None

    for line in patch.splitlines():
        if line.startswith("diff --git "):
            violation = check()
            if violation:
                return violation
            target_lines = []
            link_paths = []
            symlink = False
            explicit_mode = False
            in_hunk = False
            continue
        if line.startswith("new file mode ") or line.startswith("new mode "):
            symlink = line.rsplit(None, 1)[-1] == "120000"
            explicit_mode = True
            continue
        if line.startswith("deleted file mode "):
            symlink = False
            explicit_mode = True
            continue
        if line.startswith("index "):
            # A modified symlink reports its mode here:
            # ``index <old>..<new> 120000``.
            fields = line.split()
            if len(fields) >= 3 and fields[-1].isdigit():
                symlink = fields[-1] == "120000"
                explicit_mode = True
            continue
        if line.startswith("@@"):
            # Hand-written patches can omit the mode entirely; an existing
            # symlink at the named path is enough to treat the hunk body as a
            # target. An explicit non-symlink mode above wins (type changes).
            if not explicit_mode and existing_symlink():
                symlink = True
            in_hunk = True
            continue
        if in_hunk:
            if symlink and line.startswith("+"):
                target_lines.append(line[1:])
            continue
        if line.startswith("+++ "):
            token = _unquote_diff_path(line[4:].split("\t")[0].strip())
            if token and token != "/dev/null":
                link_paths = _path_candidates(token)
    return check()


def _patch_path_violation(
    patch: str,
    cwd: str,
    confinement: PathConfinement | None,
) -> str | None:
    """Error message when applying *patch* would escape the boundary.

    Both git-apply attempts matter: the ladder runs default ``-p1`` (one
    leading path component stripped) and a ``-p0`` fallback, so a patch is
    rejected when *either* interpretation resolves outside the root. Writes
    also refuse ``.git`` components case-insensitively, matching the
    per-file tools even though ``git apply`` independently rejects such
    paths. git's own working-area check backstops mode-only diffs this parser
    skips.
    """
    if confinement is not None and not confinement.enabled:
        return None
    active = confinement or _default_confinement(cwd)
    root = active.root
    for raw in _patch_candidate_paths(patch):
        for candidate in _path_candidates(raw):
            probe = Path(candidate)
            resolved = (
                probe.resolve(strict=False)
                if probe.is_absolute()
                else (root / probe).resolve(strict=False)
            )
            if not (resolved == root or resolved.is_relative_to(root)):
                return (
                    f"Error: patch path '{candidate}' resolves to {resolved}, "
                    f"outside the session worktree {root}. Use paths relative "
                    "to the worktree root."
                )
            if any(part.lower() == ".git" for part in resolved.parts):
                return (
                    f"Error: refusing the patch path '{candidate}': a '.git' "
                    "path component is git metadata (hooks and config there "
                    "execute with the pipeline's own git calls)."
                )
    return _symlink_target_violation(patch, root)


def _tool_read_file(
    path: str,
    cwd: str,
    max_chars: int = 50_000,
    *,
    confinement: PathConfinement | None = None,
) -> str:
    resolved = _confined_path(path, cwd, confinement, write=False)
    if isinstance(resolved, str):
        return resolved
    try:
        content = resolved.read_text(errors="replace")
        if len(content) > max_chars:
            return (
                content[:max_chars] + f"\n\n[... truncated at {max_chars} chars — "
                f"file is {len(content)} chars total]"
            )
        return content
    except Exception as e:
        return f"Error reading {resolved}: {e}"


def _tool_write_file(
    path: str,
    content: str,
    cwd: str,
    *,
    confinement: PathConfinement | None = None,
) -> str:
    resolved = _confined_path(path, cwd, confinement, write=True)
    if isinstance(resolved, str):
        return resolved
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content)
        return f"Successfully wrote {len(content)} chars to {resolved}"
    except Exception as e:
        return f"Error writing {resolved}: {e}"


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Kill a session-leading process and its whole group."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        proc.kill()


def _tool_bash(
    command: str, cwd: str, timeout: int = DEFAULT_BASH_TIMEOUT, max_chars: int = 30_000
) -> str:
    # Own session/process group so a timeout kills background children too;
    # otherwise an orphaned server keeps the pipes open and blocks the read.
    try:
        proc = subprocess.Popen(
            command,
            shell=True,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except Exception as e:
        return f"Error running command: {e}"
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            # A descendant that escaped the process group still holds a pipe.
            for stream in (proc.stdout, proc.stderr):
                with contextlib.suppress(OSError):
                    if stream is not None:
                        stream.close()
        return f"Error: command timed out after {timeout}s"
    except Exception as e:
        return f"Error running command: {e}"
    output = ""
    if stdout:
        output += stdout
    if stderr:
        output += "\nSTDERR:\n" + stderr
    if proc.returncode != 0:
        output += f"\n[exit code: {proc.returncode}]"
    if len(output) > max_chars:
        head_size = min(2000, max_chars // 4)
        tail_size = max_chars - head_size - 80
        output = (
            output[:head_size]
            + f"\n\n[... {len(output) - head_size - tail_size} chars omitted ...]\n\n"
            + output[-tail_size:]
        )
    return output or "(no output)"


def _tool_bash_many(
    commands: list[str],
    cwd: str,
    timeout: int = DEFAULT_BASH_TIMEOUT,
    max_chars: int = 30_000,
) -> str:
    """Run several commands in order, each labelled with its own output."""
    blocks: list[str] = []
    for i, command in enumerate(commands[:10], 1):
        output = _tool_bash(command, cwd, timeout=timeout, max_chars=max_chars // 2)
        blocks.append(f"[{i}] {command}\n{output}")
    text = "\n\n".join(blocks)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n[... {len(text) - max_chars} chars truncated]"
    return text


# ── Wall-time tools ─────────────────────────────────────────────────────────


def _tool_apply_patch(
    patch: str,
    cwd: str,
    *,
    confinement: PathConfinement | None = None,
) -> str:
    """Apply a unified diff with ``git apply``, falling back to ``patch``."""
    if not patch.strip():
        return "Error: empty patch"
    violation = _patch_path_violation(patch, cwd, confinement)
    if violation:
        return violation
    # ``--3way`` is deliberately absent: on conflict it writes conflict markers
    # into the tree and still fails, which would corrupt the worktree between
    # the ladder's attempts. ``patch`` is absent too (it can leave .rej/.orig
    # files and partially applied hunks). A failed apply must be a no-op.
    attempts = (
        ["git", "apply", "--whitespace=nowarn", "-"],
        ["git", "apply", "-p0", "--whitespace=nowarn", "-"],
    )
    errors: list[str] = []
    for cmd in attempts:
        try:
            result = subprocess.run(
                cmd,
                input=patch,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except FileNotFoundError:
            continue
        except Exception as e:
            errors.append(f"{cmd[0]}: {e}")
            continue
        if result.returncode == 0:
            detail = (result.stdout or "").strip()
            return "Patch applied." + (f"\n{detail}" if detail else "")
        errors.append(f"{' '.join(cmd[:2])}: {(result.stderr or '').strip()}")
    return (
        "Error: patch did not apply. Fix the paths/hunks and retry, or use "
        "edit_file/write_file.\n" + "\n".join(errors[-2:])
    )


def _tool_edit_file(
    path: str,
    old_string: str,
    new_string: str,
    cwd: str,
    *,
    confinement: PathConfinement | None = None,
) -> str:
    """Replace one exact occurrence of *old_string* in *path*."""
    resolved = _confined_path(path, cwd, confinement, write=True)
    if isinstance(resolved, str):
        return resolved
    if not old_string:
        return "Error: old_string is empty; use write_file for a full rewrite"
    old_bytes = old_string.encode("utf-8")
    new_bytes = new_string.encode("utf-8")
    try:
        # Bytes end to end: no decode (non-UTF-8 survives) and no newline
        # translation (CRLF files keep their endings).
        content = resolved.read_bytes()
    except Exception as e:
        return f"Error reading {resolved}: {e}"
    # read_file normalizes CRLF to LF, so the model's old_string arrives with
    # LF even for a CRLF file; retry with the file's own convention.
    if old_bytes not in content and b"\r\n" in content:
        old_bytes = old_bytes.replace(b"\n", b"\r\n")
        new_bytes = new_bytes.replace(b"\n", b"\r\n")
    count = content.count(old_bytes)
    if count == 0:
        return (
            f"Error: old_string not found in {resolved}. Re-read the file and "
            "copy the exact text (including indentation)."
        )
    if count > 1:
        return (
            f"Error: old_string appears {count} times in {resolved}; include "
            "more surrounding lines so it is unique, or use apply_patch."
        )
    try:
        resolved.write_bytes(content.replace(old_bytes, new_bytes, 1))
    except Exception as e:
        return f"Error writing {resolved}: {e}"
    return f"Edited {resolved}: replaced 1 occurrence ({len(new_bytes)} bytes)"


def _tool_batch(
    actions: object,
    cwd: str,
    bash_timeout: int = DEFAULT_BASH_TIMEOUT,
    read_cap: int = 50_000,
    bash_cap: int = 30_000,
    allowed_names: set[str] | None = None,
    confinement: PathConfinement | None = None,
) -> str:
    """Execute several tool calls in one turn, returning labelled results."""
    if isinstance(actions, str):
        try:
            actions = json.loads(actions)
        except ValueError:
            return "Error: actions must be a JSON array of {tool, args}"
    if not isinstance(actions, list) or not actions:
        return "Error: actions must be a non-empty array of {tool, args}"
    if len(actions) > _BATCH_MAX_ACTIONS:
        return f"Error: at most {_BATCH_MAX_ACTIONS} actions per batch"
    results: list[str] = []
    for i, action in enumerate(actions, 1):
        if not isinstance(action, dict):
            results.append(f"[{i}] Error: action must be an object")
            continue
        name = action.get("tool") or action.get("name") or ""
        args = action.get("args") or action.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        if not isinstance(args, dict):
            results.append(f"[{i}] {name}: Error: args must be an object")
            continue
        # The session's allowlist governs: a read-only configuration must not
        # gain write/shell access through batched actions.
        permitted = (
            allowed_names if allowed_names is not None else _ALL_WALL_AWARE_NAMES
        )
        if name == "batch" or name not in permitted:
            results.append(f"[{i}] {name}: Error: unknown tool '{name}'")
            continue
        out = _execute_tool(
            name,
            args,
            cwd,
            bash_timeout=bash_timeout,
            read_cap=read_cap,
            bash_cap=bash_cap,
            wall_optimizations=True,
            allowed_names=allowed_names,
            confinement=confinement,
        )
        if len(out) > _BATCH_RESULT_CHARS:
            out = (
                out[:_BATCH_RESULT_CHARS]
                + f"\n[... {len(out) - _BATCH_RESULT_CHARS} chars truncated]"
            )
        results.append(f"[{i}] {name}:\n{out}")
    return "\n\n".join(results)


_CHECK_ERROR_RE = re.compile(
    r"(error|fatal|failed|failure|fail|panic|traceback|assert|undefined reference"
    r"|cannot find|No such file)",
    re.IGNORECASE,
)


def _tool_run_checks(
    commands: object,
    cwd: str,
    label: str = "",
    timeout: int = DEFAULT_BASH_TIMEOUT,
    max_chars: int = 30_000,
) -> str:
    """Run build/test commands; return compact summaries and log paths.

    Logs live in ``<cwd>/.amalgamator-checks/`` so the path-confined
    ``read_file`` can open the path this tool advertises. The backport
    worktree excludes that directory from leftover staging.
    """
    if isinstance(commands, str):
        commands = [commands]
    if not isinstance(commands, list) or not commands:
        return "Error: commands must be a non-empty array of strings"
    commands = [str(c) for c in commands][:10]
    try:
        checks_root = Path(cwd) / ".amalgamator-checks"
        checks_root.mkdir(parents=True, exist_ok=True)
        log_dir = Path(tempfile.mkdtemp(prefix="run-", dir=checks_root))
    except OSError:
        # A read-only cwd (or a GPU output dir) still gets the best-effort
        # log; only the confined read-back is lost.
        log_dir = Path(tempfile.mkdtemp(prefix="amalgamator-checks-"))
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", label.strip())[:60] or "checks"
    report: list[str] = []
    for i, command in enumerate(commands, 1):
        log_path = log_dir / f"{i:02d}-{slug}.log"
        started = time.time()
        try:
            # Own process group, like _tool_bash: a build that leaves children
            # running must not outlive its timeout.
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out_text, err_text = proc.communicate(timeout=timeout)
                output = (out_text or "") + ("\n" + err_text if err_text else "")
                code: int | str = proc.returncode
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                try:
                    out_text, err_text = proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    out_text, err_text = "", ""
                partial = (out_text or "") + ("\n" + err_text if err_text else "")
                output = partial + f"\n[timed out after {timeout}s]"
                code = "timeout"
        except Exception as e:  # pragma: no cover - defensive
            output = f"[failed to run: {e}]"
            code = "error"
        elapsed = time.time() - started
        with contextlib.suppress(Exception):
            log_path.write_text(output)
        lines = output.splitlines()
        if code == 0:
            summary = [f"[{i}] {command}\n  exit 0 in {elapsed:.1f}s"]
        else:
            hits = [line.strip() for line in lines if _CHECK_ERROR_RE.search(line)][:25]
            summary = [
                f"[{i}] {command}\n  exit {code} in {elapsed:.1f}s",
                "  errors:",
                *(f"    {line}" for line in hits or ["(no matching error lines)"]),
                "  tail:",
                *(f"    {line}" for line in lines[-40:]),
            ]
        summary.append(f"  full log: {log_path}")
        report.append("\n".join(summary))
    text = "\n\n".join(report)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n[... {len(text) - max_chars} chars truncated]"
    return text


def _dedup_tool_result(cache: dict[str, str], sig: str, raw: str) -> str:
    """Collapse a repeated identical tool result to a short marker.

    Long sessions re-run the same build or grep many times; when the output
    is byte-identical the model only needs to know that nothing changed.
    """
    if len(raw) > 400 and cache.get(sig) == raw:
        return (
            f"[unchanged since your previous identical call: {len(raw)} chars]\n"
            + raw[:200]
            + "\n[...]"
        )
    cache[sig] = raw
    return raw


# ── Step timing record ───────────────────────────────────────────────────────


@dataclass
class StepTiming:
    name: str
    duration: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    truncated: bool = False


def _request_final_answer(
    model: str,
    messages: list[dict],
    extra_kwargs: dict,
    timing: StepTiming,
) -> None:
    """Ask for a final answer after repeated-call loop detection.

    Shared by the structured and XML fallback paths so a loop break still
    gives the model a chance to write its result file.
    """
    from common.llm_client import _strip_thinking

    messages.append(
        {
            "role": "user",
            "content": "You have already called the same tool with the same "
            "arguments multiple times. Please provide your final "
            "answer now based on the information you have gathered.",
        }
    )
    try:
        final_kwargs = {**extra_kwargs, "max_tokens": 4096}
        final = _litellm_completion_with_streaming(
            model=model,
            messages=messages,
            **final_kwargs,  # pyrefly: ignore [bad-argument-type] (dynamic LiteLLM option passthrough)
        )
        final_text = _strip_thinking(final.choices[0].message.content or "")
        if final_text:
            print(f"{Fore.CYAN}Agent:{Style.RESET_ALL} {final_text[:500]}")
        if final.usage:
            timing.input_tokens += getattr(final.usage, "prompt_tokens", 0)
            timing.output_tokens += getattr(final.usage, "completion_tokens", 0)
    except Exception:
        pass


# ── Abstract base ────────────────────────────────────────────────────────────


class AgentRunner(ABC):
    @abstractmethod
    async def run(
        self,
        config,
        steps: list,
        resume: bool = False,
    ) -> list[dict]:
        """Run a list of pipeline steps, returning per-step timing dicts."""
        ...


# ── Claude Agent SDK runner ──────────────────────────────────────────────────


class ClaudeAgentRunner(AgentRunner):
    """Thin wrapper around the existing ``claude_run()``."""

    async def run(self, config, steps: list, resume: bool = False) -> list[dict]:
        from common.claude_utils import claude_run as _claude_run

        return cast(list, await _claude_run(config, steps, resume=resume))


# ── LiteLLM agent runner (generic tool-use loop) ────────────────────────────


class LiteLLMAgentRunner(AgentRunner):
    """Agentic tool-use loop powered by LiteLLM function calling.

    Works with any model that supports OpenAI-compatible tool/function
    calling: Qwen 2.5+, Llama 3.1+, Mistral, GPT-4o, Gemini, etc.
    """

    async def run(self, config, steps: list, resume: bool = False) -> list[dict]:
        from common.claude_utils import PipelineStep, print_claude_config
        from common.llm_client import _resolve_model

        wrapped_steps = []
        for i, s in enumerate(steps):
            if isinstance(s, PipelineStep):
                wrapped_steps.append(s)
            else:
                wrapped_steps.append(
                    PipelineStep(
                        name=f"step_{i + 1}",
                        prompt=s,
                    )
                )
        steps = wrapped_steps

        print_claude_config(config)
        effective_model = _resolve_model(config.model, profile=config.profile)

        step_timings = []

        for i, step in enumerate(steps):
            prompt = step.prompt

            if isinstance(prompt, dict):
                if "fn" not in prompt:
                    raise ValueError(
                        f"Unsupported dict step {step.name!r}: only callable "
                        f"'fn' steps are allowed."
                    )
                fn_name = prompt.get("fn_name", str(prompt["fn"]))
                print(f"{Fore.GREEN} RUN CMD: {fn_name} {Style.RESET_ALL}")
                prompt["fn"]()
                continue

            start_time = time.time()
            print(
                f"{Fore.GREEN} STEP {i + 1} ({step.name}): "
                f"SEND QUERY PROMPT:{Style.RESET_ALL}"
            )
            print(f"{Fore.GREEN}{'=' * 44}{Style.RESET_ALL}")
            print(prompt)
            print(f"{Fore.CYAN}{'=' * 44}{Style.RESET_ALL}")

            timing = await self._agent_loop(
                model=effective_model,
                system_prompt=config.system_prompt,
                user_prompt=prompt,
                cwd=config.cwd,
                allowed_tools=getattr(config, "allowed_tools", None),
                bash_timeout=getattr(config, "command_timeout", None),
                context_length=getattr(config, "context_length", None),
                profile=getattr(config, "profile", None),
                xml_tool_fallback=getattr(config, "xml_tool_fallback", False),
                tool_read_cap=getattr(config, "tool_read_cap", None),
                tool_bash_cap=getattr(config, "tool_bash_cap", None),
                context_prune_tokens=getattr(config, "context_prune_tokens", None),
                context_keep_tokens=getattr(config, "context_keep_tokens", None),
                max_iterations=getattr(config, "max_iterations", None),
                wrapup_at=getattr(config, "wrapup_at", None),
                wrapup_message=getattr(config, "wrapup_message", ""),
                idle_turns=getattr(config, "idle_turns", None),
                max_wall_seconds=getattr(config, "max_wall_seconds", None),
                wall_optimizations=getattr(config, "wall_optimizations", False),
                tool_path_confinement=getattr(config, "tool_path_confinement", False),
                tool_extra_paths=getattr(config, "tool_extra_paths", None),
            )
            timing.name = step.name

            duration = time.time() - start_time
            timing.duration = duration
            mins, secs = divmod(int(duration), 60)
            hrs, mins = divmod(mins, 60)
            human = f"{hrs}h {mins}m {secs}s" if hrs else f"{mins}m {secs}s"
            print(
                f"FINISHED STEP {i + 1} ({step.name}): "
                f"duration = {duration:.1f}s ({human})"
            )

            step_timings.append(
                {
                    "name": timing.name,
                    "duration": timing.duration,
                    "input_tokens": timing.input_tokens,
                    "output_tokens": timing.output_tokens,
                    "cost_usd": timing.cost_usd,
                    "truncated": timing.truncated,
                }
            )

        return step_timings

    async def _agent_loop(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        cwd: str,
        allowed_tools: list[str] | None = None,
        bash_timeout: int | None = None,
        context_length: int | None = None,
        profile: ModelProfile | None = None,
        xml_tool_fallback: bool = False,
        tool_read_cap: int | None = None,
        tool_bash_cap: int | None = None,
        context_prune_tokens: int | None = None,
        context_keep_tokens: int | None = None,
        max_iterations: int | None = None,
        wrapup_at: int | None = None,
        wrapup_message: str = "",
        idle_turns: int | None = None,
        max_wall_seconds: int | None = None,
        wall_optimizations: bool = False,
        tool_path_confinement: bool = True,
        tool_extra_paths: list[str] | None = None,
    ) -> StepTiming:
        """Core tool-use loop: prompt -> tool calls -> execute -> repeat.

        When *profile* is provided, transport config (api_base, api_key,
        params) comes from it instead of the module-level globals.
        *xml_tool_fallback* is an explicit provider compatibility mode;
        when false, XML-looking assistant text is never executed.
        *tool_path_confinement* bounds the file tools to the session cwd
        plus *tool_extra_paths* (see :class:`PathConfinement`); ``bash``
        stays the granted command channel either way.

        Includes:
        - Duplicate-call detection to break out of loops.
        - Adaptive context window management (Tiers 1–3) to stay within
          the model's context limit.
        """
        from common.llm_client import (
            _strip_thinking,
            build_request_kwargs,
        )

        # ── Resolve context budget ───────────────────────────────────────
        ctx_limit = _resolve_context_length(model, context_length)
        ctx_budget = int(ctx_limit * COMPACTION_THRESHOLD_PCT)
        read_cap, bash_cap = _tool_output_caps(ctx_limit)
        if tool_read_cap is not None:
            read_cap = tool_read_cap
        if tool_bash_cap is not None:
            bash_cap = tool_bash_cap
        prune_budget = (
            context_prune_tokens
            if context_prune_tokens is not None
            else PRUNE_CONTEXT_TOKENS
        )
        keep_tokens = (
            context_keep_tokens
            if context_keep_tokens is not None
            else PRUNE_KEEP_RECENT_TOKENS
        )
        effective_prune, effective_keep = _effective_elision(
            ctx_budget, prune_budget, keep_tokens
        )
        if context_prune_tokens is not None and context_prune_tokens > ctx_budget:
            log.warning(
                "context_prune_tokens=%d exceeds the context budget %d; " "using %d",
                context_prune_tokens,
                ctx_budget,
                effective_prune,
            )
        log.info(
            "Context window: limit=%d, budget=%d (%.0f%%), "
            "tool caps read=%d bash=%d, elide at=%d keep=%d",
            ctx_limit,
            ctx_budget,
            COMPACTION_THRESHOLD_PCT * 100,
            read_cap,
            bash_cap,
            effective_prune,
            effective_keep,
        )

        extra_kwargs = build_request_kwargs(
            model, profile=profile, default_max_tokens=16384
        )

        tools = _filter_tools(allowed_tools, wall_optimizations)
        allowed_names = {t["function"]["name"] for t in tools}
        effective_timeout = bash_timeout or DEFAULT_BASH_TIMEOUT

        confinement = PathConfinement(
            root=Path(cwd or ".").resolve(),
            extra_paths=frozenset(
                Path(p).expanduser().resolve() for p in (tool_extra_paths or [])
            ),
            enabled=tool_path_confinement,
        )
        if confinement.enabled:
            log.info(
                "File tools confined to %s%s",
                confinement.root,
                (
                    f" (+{len(confinement.extra_paths)} declared artifact path(s))"
                    if confinement.extra_paths
                    else ""
                ),
            )
        else:
            log.info("File tool path confinement disabled for this session")

        if wall_optimizations:
            system_prompt = (system_prompt.rstrip() + WALL_SYSTEM_SUFFIX) or (
                WALL_SYSTEM_SUFFIX.strip()
            )

        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        empty_turns = 0
        timing = StepTiming(name="")
        iteration = 0
        last_tool_sig: str | None = None
        repeat_count = 0
        recent_xml_sigs: list[str] = []
        compaction_count = 0
        result_cache: dict[str, str] = {}
        session_started = time.monotonic()

        wall_wrapup_sent = False
        wall_grace_iters = 0

        iteration_limit = max_iterations or MAX_AGENT_ITERATIONS
        wrapped_up = False
        last_state: str | None = None
        idle_count = 0

        def maybe_idle_wrapup() -> None:
            """Ask the model to stop after a stretch of read-only turns."""
            nonlocal last_state, idle_count, wrapped_up
            if not idle_turns or wrapped_up:
                return
            state = _repo_state(cwd) if cwd else None
            if state is not None and state == last_state:
                idle_count += 1
            else:
                idle_count = 0
            last_state = state
            if idle_count < idle_turns:
                return
            wrapped_up = True
            messages.append(
                {
                    "role": "user",
                    "content": wrapup_message
                    or (
                        "The repository has not changed for many turns. Stop "
                        "verifying: apply only corrections you have already "
                        "justified, commit, write the report, and finish."
                    ),
                }
            )
            log.warning("Agent idle for %d turns — wrap-up requested", idle_count)

        while iteration < iteration_limit:
            iteration += 1
            if max_wall_seconds is not None:
                elapsed = time.monotonic() - session_started
                if elapsed >= max_wall_seconds:
                    if not wall_wrapup_sent:
                        wall_wrapup_sent = True
                        wall_grace_iters = iteration + WALL_WRAPUP_GRACE_ITERS
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"This session has used its {int(elapsed)}s "
                                    "wall budget. Stop exploring: make only the "
                                    "edits you have already justified, commit, "
                                    "write the required report, and finish."
                                ),
                            }
                        )
                        log.warning(
                            "Agent wall budget (%ds) reached — wrap-up requested",
                            max_wall_seconds,
                        )
                    elif iteration >= wall_grace_iters:
                        timing.truncated = True
                        log.warning(
                            "Agent wall budget (%ds) exceeded after grace — "
                            "stopping session",
                            max_wall_seconds,
                        )
                        break
            if wrapup_at and iteration >= wrapup_at and not wrapped_up:
                wrapped_up = True
                messages.append(
                    {
                        "role": "user",
                        "content": wrapup_message
                        or (
                            "You have used many turns. Stop exploring and "
                            "re-verifying: make only essential edits, run the "
                            "build and test once, commit, write the report, and "
                            "finish."
                        ),
                    }
                )
                log.warning("Agent wrap-up requested at iteration %d", iteration)
            log.info(
                "Agent iteration %d/%d (model=%s)",
                iteration,
                iteration_limit,
                model,
            )

            # ── Tier 2: pre-call budget check ────────────────────────────
            est_tokens = _estimate_tokens(model, messages)
            log.info("Agent iteration %d: context ~%d tokens", iteration, est_tokens)
            if est_tokens > effective_prune:
                messages, elided = _elide_stale_history(
                    model, messages, keep_recent_tokens=effective_keep
                )
                if elided:
                    est_tokens = _estimate_tokens(model, messages)
                    log.info(
                        "Context prune: elided %d stale messages, now ~%d tokens "
                        "(budget %d)",
                        elided,
                        est_tokens,
                        prune_budget,
                    )
                    print(
                        f"{Fore.MAGENTA}[Context prune: {elided} stale messages "
                        f"elided → ~{est_tokens:,} tokens]{Style.RESET_ALL}"
                    )
            if est_tokens > ctx_budget:
                compaction_count += 1
                log.warning(
                    "Context compaction #%d triggered: %d tokens > budget %d "
                    "(limit %d)",
                    compaction_count,
                    est_tokens,
                    ctx_budget,
                    ctx_limit,
                )
                print(
                    f"{Fore.MAGENTA}[Context compaction #{compaction_count}: "
                    f"{est_tokens:,} tokens → compacting to fit "
                    f"{ctx_budget:,} budget]{Style.RESET_ALL}"
                )
                messages = _compact_messages(
                    model,
                    messages,
                    ctx_limit,
                    keep_recent_tokens=KEEP_RECENT_TOKENS,
                    timing=timing,
                    profile=profile,
                )
                est_tokens = _estimate_tokens(model, messages)
                log.info(
                    "Post-compaction: %d tokens, %d messages", est_tokens, len(messages)
                )

            try:
                response = _litellm_completion_with_streaming(
                    model=model,
                    messages=messages,
                    tools=tools,
                    **extra_kwargs,
                )
            except Exception as e:
                log.error("LLM call failed on iteration %d: %s", iteration, e)
                print(f"{Fore.RED}LLM error: {e}{Style.RESET_ALL}")
                break

            usage = response.usage
            if usage:
                timing.input_tokens += getattr(usage, "prompt_tokens", 0)
                timing.output_tokens += getattr(usage, "completion_tokens", 0)

            choice = response.choices[0]
            message = choice.message

            content_text = _strip_thinking(message.content or "")

            if not message.tool_calls and not content_text:
                empty_turns += 1
                log.warning(
                    "Empty assistant response on iteration %d "
                    "(finish_reason=%s) - retry %d/%d",
                    iteration,
                    getattr(choice, "finish_reason", None),
                    empty_turns,
                    EMPTY_RESPONSE_RETRIES,
                )
                if empty_turns <= EMPTY_RESPONSE_RETRIES:
                    continue
                log.error(
                    "Model returned empty responses %d times - stopping the session",
                    empty_turns,
                )
                break
            empty_turns = 0

            assistant_msg: dict = {
                "role": "assistant",
                "content": message.content or "",
            }
            if message.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ]
            messages.append(assistant_msg)

            if content_text:
                print(f"{Fore.CYAN}Agent:{Style.RESET_ALL} {content_text[:500]}")

            if not message.tool_calls:
                xml_calls, xml_errors = (
                    _parse_xml_tool_message(content_text)
                    if xml_tool_fallback
                    else ([], [])
                )
                if not xml_calls and not xml_errors:
                    log.info(
                        "Agent finished (no tool calls) on iteration %d", iteration
                    )
                    break
                # The model emitted Claude-style XML tool calls in its content
                # instead of structured tool_calls. Execute them and feed the
                # results back as a user message (no tool_call_ids exist for
                # this format). Malformed blocks become error results so the
                # model can correct them instead of silently losing the call.
                log.info(
                    "Parsed %d XML tool call(s) and %d error(s) from agent content",
                    len(xml_calls),
                    len(xml_errors),
                )
                xml_sig = "|".join(
                    f"{fn_name}:{json.dumps(fn_args, sort_keys=True)}"
                    for fn_name, fn_args in xml_calls
                )
                if xml_sig == last_tool_sig:
                    repeat_count += 1
                    if repeat_count >= 3:
                        log.warning(
                            "Breaking loop: same XML tool call " "repeated %d times",
                            repeat_count + 1,
                        )
                        print(
                            f"{Fore.RED}Agent loop detected — same XML tool call "
                            f"repeated {repeat_count + 1} times, stopping."
                            f"{Style.RESET_ALL}"
                        )
                        _request_final_answer(model, messages, extra_kwargs, timing)
                        break
                else:
                    repeat_count = 0
                last_tool_sig = xml_sig
                recent_xml_sigs.append(xml_sig)
                if len(recent_xml_sigs) > _XML_SIG_WINDOW:
                    del recent_xml_sigs[0]
                if _has_repeating_xml_sig(recent_xml_sigs):
                    log.warning(
                        "Breaking loop: repeating XML tool-call pattern (%s)",
                        " -> ".join(recent_xml_sigs),
                    )
                    print(
                        f"{Fore.RED}Agent loop detected — repeating XML "
                        f"tool-call pattern, stopping.{Style.RESET_ALL}"
                    )
                    _request_final_answer(model, messages, extra_kwargs, timing)
                    break
                result_blocks = [
                    f"<tool_error>\n<output>\n{error}\n</output>\n</tool_error>"
                    for error in xml_errors
                ]
                for fn_name, fn_args in xml_calls:
                    if fn_name not in allowed_names:
                        result_blocks.append(
                            f"<{fn_name}>\n<output>\nError: tool '{fn_name}' "
                            f"is not allowed by the pipeline configuration.\n"
                            f"</output>\n</{fn_name}>"
                        )
                        continue
                    print(
                        f"{Fore.YELLOW}  Tool: {fn_name}"
                        f"({_summarize_args(fn_args)}){Style.RESET_ALL}"
                    )
                    result = _execute_tool(
                        fn_name,
                        fn_args,
                        cwd,
                        bash_timeout=effective_timeout,
                        read_cap=read_cap,
                        bash_cap=bash_cap,
                        wall_optimizations=wall_optimizations,
                        allowed_names=allowed_names,
                        confinement=confinement,
                    )
                    if wall_optimizations:
                        result = _dedup_tool_result(
                            result_cache,
                            f"{fn_name}:{json.dumps(fn_args, sort_keys=True)}",
                            result,
                        )
                    print(
                        f"  Result: {result[:200]}"
                        f"{'...' if len(result) > 200 else ''}"
                    )
                    result_blocks.append(
                        f"<{fn_name}>\n<output>\n{result}\n</output>\n</{fn_name}>"
                    )
                messages.append(
                    {
                        "role": "user",
                        "content": "<tool_results>\n"
                        + "\n".join(result_blocks)
                        + "\n</tool_results>",
                    }
                )
                maybe_idle_wrapup()
                continue

            recent_xml_sigs.clear()
            tool_sig = "|".join(
                f"{tc.function.name}:{tc.function.arguments}"
                for tc in message.tool_calls
            )
            if tool_sig == last_tool_sig:
                repeat_count += 1
                if repeat_count >= 3:
                    log.warning(
                        "Breaking loop: same tool call repeated %d times",
                        repeat_count + 1,
                    )
                    print(
                        f"{Fore.RED}Agent loop detected — same tool call repeated "
                        f"{repeat_count + 1} times, stopping.{Style.RESET_ALL}"
                    )
                    _request_final_answer(model, messages, extra_kwargs, timing)
                    break
            else:
                repeat_count = 0
            last_tool_sig = tool_sig

            for tc in message.tool_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    fn_args = {}

                if fn_name not in allowed_names:
                    log.warning(
                        "Rejecting tool call %s — not in allowed_tools", fn_name
                    )
                    result = f"Error: tool '{fn_name}' is not allowed by the pipeline configuration."
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": result}
                    )
                    continue
                print(
                    f"{Fore.YELLOW}  Tool: {fn_name}({_summarize_args(fn_args)}){Style.RESET_ALL}"
                )
                result = _execute_tool(
                    fn_name,
                    fn_args,
                    cwd,
                    bash_timeout=effective_timeout,
                    read_cap=read_cap,
                    bash_cap=bash_cap,
                    wall_optimizations=wall_optimizations,
                    allowed_names=allowed_names,
                    confinement=confinement,
                )
                if wall_optimizations:
                    result = _dedup_tool_result(
                        result_cache,
                        f"{fn_name}:{json.dumps(fn_args, sort_keys=True)}",
                        result,
                    )
                print(f"  Result: {result[:200]}{'...' if len(result) > 200 else ''}")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )
            maybe_idle_wrapup()
        else:
            timing.truncated = True
            log.warning(
                "Agent hit max iterations (%d) — session truncated", iteration_limit
            )

        if compaction_count:
            log.info(
                "Context compaction was triggered %d time(s) during " "this agent loop",
                compaction_count,
            )

        return timing


def _summarize_args(args: dict) -> str:
    """Short summary of tool arguments for logging."""
    parts = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 60:
            s = s[:57] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)


# ── Dispatch ─────────────────────────────────────────────────────────────────

_claude_runner = ClaudeAgentRunner()
_litellm_runner = LiteLLMAgentRunner()


async def agent_run(config, steps, resume=False):
    """Dispatch to the correct runner based on the model's provider.

    When the config carries a profile, uses ``profile.provider`` for dispatch.
    Otherwise falls back to the ``is_claude_model()`` heuristic.

    ``provider: anthropic`` → Claude Agent SDK (existing behaviour).
    ``provider: litellm``   → LiteLLM tool-use loop.
    """
    profile = getattr(config, "profile", None)
    if profile:
        use_claude = profile.provider == "anthropic"
    else:
        from common.model_identity import is_claude_model

        use_claude = is_claude_model(config.model)

    if use_claude:
        log.info("Using Claude Agent SDK for model %s", config.model)
        return await _claude_runner.run(config, steps, resume=resume)
    else:
        log.info("Using LiteLLM agent loop for model %s", config.model)
        return await _litellm_runner.run(config, steps, resume=resume)
