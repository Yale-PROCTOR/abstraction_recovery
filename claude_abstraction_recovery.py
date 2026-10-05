"""Claude Code (agentic CLI) backend for abstraction_recovery.

Drives the **Claude Code** CLI (`claude`) to identify / transform / repair a
C-idiom data structure in a C2Rust+CRAT crate. This is the default backend;
``main.run_stage`` dispatches to the interface it exposes:

    identify_candidates(project, manifest, config) -> list[Candidate]
    transform_candidate(project, candidate, manifest, config) -> None   # edits in place
    repair_candidate(project, candidate, errors, config) -> None        # edits in place
    tail() -> dict            # {models, usage, prompts} for the output envelope
    extra_metadata() -> dict  # backend-specific success metadata (turns)

Needs `claude` on PATH and ANTHROPIC_API_KEY in the environment. The heavy
lifting (file edits, running cargo, its own repair loop) happens inside the
agent; ``main`` only checks the build between calls.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from common import (
    ENUM_TRANSFORM_PROMPT,
    IDENTIFY_PROMPT,
    IDENTIFY_VERSION,
    KIND_TARGET,
    BackendError,
    Candidate,
    candidates_from_json,
)


class ClaudeError(BackendError):
    pass


# Sandbox: claude may read/search the crate, and for transforms edit any file
# in it and run cargo — nothing else (no arbitrary shell, no network). File
# tools are already scoped to cwd by Claude Code.
_READ_TOOLS = ("Read", "Grep", "Glob")
_EDIT_TOOLS = ("Read", "Grep", "Glob", "Edit", "Write", "Bash(cargo *)")


def _run_claude(
    prompt: str,
    cwd: Path,
    *,
    allowed_tools: tuple[str, ...],
    max_turns: int,
    timeout: int,
) -> dict[str, Any]:
    """Run `claude -p` headless in `cwd`, return the parsed JSON result.

    Permissions are scoped via --allowedTools: the survey pass is read-only;
    transform/repair may edit files in the crate and run cargo. Tools outside
    the list are auto-denied (headless), so nothing hangs and claude cannot run
    arbitrary commands."""
    cmd = [
        "claude",
        "-p",
        prompt,
        "--output-format",
        "json",
        "--max-turns",
        str(max_turns),
        "--allowedTools",
        *allowed_tools,
    ]
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError as exc:
        raise ClaudeError("claude CLI not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ClaudeError(f"claude timed out after {timeout}s") from exc
    if proc.returncode != 0:
        raise ClaudeError(
            f"claude exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1000:]}"
        )
    # Newer claude CLIs may print a warning line (e.g. "claude.ai connectors
    # are disabled ...") to stdout before the JSON result, so parse from the
    # first `{` rather than assuming stdout is pure JSON.
    out = proc.stdout or ""
    try:
        result = json.loads(out)
    except json.JSONDecodeError:
        start = out.find("{")
        if start == -1:
            raise ClaudeError(f"claude produced no JSON: {out[-500:]}") from None
        try:
            result = json.loads(out[start:])
        except json.JSONDecodeError as exc:
            raise ClaudeError(f"claude produced non-JSON output: {exc}") from exc
    if result.get("is_error"):
        raise ClaudeError(f"claude reported an error: {result.get('result', '')[:300]}")
    return result  # type: ignore[no-any-return]


# accumulated across all claude calls, for self-reporting (shapes match the
# stage_output contract: usage fields, models[] and prompts[] objects)
_USAGE: dict[str, Any] = {
    "calls": 0,
    "input_tokens": 0,
    "cached_input_tokens": 0,
    "output_tokens": 0,
    "cost_usd": 0.0,
}
_MODELS: dict[str, str] = {}  # model name -> provider
_PROMPTS: list[dict[str, Any]] = []
_TURNS: dict[str, int] = {"n": 0}
# Prompt versions (bump when a prompt changes). identify shared via common
# (v3). transform v3: change ONLY the data structure's definition + usage.
_PROMPT_VERSION = {"identify": IDENTIFY_VERSION, "transform": 4, "repair": 2}


def _account(kind: str, prompt: str, result: dict[str, Any]) -> str:
    _USAGE["calls"] += 1
    _USAGE["cost_usd"] += float(result.get("total_cost_usd", 0.0) or 0.0)
    usage = result.get("usage") or {}
    _USAGE["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
    _USAGE["cached_input_tokens"] += int(usage.get("cache_read_input_tokens", 0) or 0)
    _USAGE["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
    _TURNS["n"] += int(result.get("num_turns", 0) or 0)
    for model in result.get("modelUsage") or {}:
        _MODELS[str(model)] = "anthropic"
    _PROMPTS.append({"id": kind, "version": _PROMPT_VERSION.get(kind, 1)})
    return str(result.get("result", ""))


def _models() -> list[dict[str, str]]:
    if not _MODELS:
        return [{"provider": "anthropic", "model": "claude-code"}]
    return [{"provider": prov, "model": name} for name, prov in _MODELS.items()]


def tail() -> dict[str, Any]:
    """Models / usage / prompts for the output envelope."""
    return {"models": _models(), "usage": _USAGE, "prompts": _PROMPTS}


def extra_metadata() -> dict[str, Any]:
    """Backend-specific success metadata: the agent turn count."""
    return {"turns": _TURNS["n"]}


_TRANSFORM_PROMPT = """\
In this Rust crate (C2Rust+CRAT output), replace the hand-written data
structure that `{function}` in `{file}` belongs to with the idiomatic Rust
collection `{target}`.

Rules:
- Preserve the EXACT public API: every `extern "C"` / `#[no_mangle]`
  function keeps its signature and linkage. Callers must not notice.
- Preserve observable behavior: the same results, ordering, and side
  effects the test vectors check.
- Back the structure with `{target}` and express its operations through
  that collection's API; remove the now-dead hand-rolled allocation /
  linking / hashing / balancing code it subsumes.
- Do NOT introduce new `unsafe`. The only permitted unsafe is the minimum
  required at the `extern "C"` boundary itself; express the collection's
  operations through its SAFE std API. Do not retain raw pointers
  (`*mut`/`*const`), `Box::into_raw`/`from_raw`, or `malloc`/`free` for
  data the collection now owns.
- Change ONLY this data structure: its type/definition and the code that
  reads or writes it. Do NOT modify any other code, and do NOT "improve"
  unrelated lines even if they look unidiomatic or unsafe -- leave the rest
  byte-for-byte unchanged. Other pipeline stages own those; this keeps the
  change small, reviewable, and cleanly attributable per stage.
- The crate MUST still compile. Run `cargo build` and fix any errors you
  introduce before finishing.
"""

_REPAIR_PROMPT = """\
Your rewrite of `{function}` in `{file}` left the crate not compiling.
`cargo build` reported:

{errors}

Fix ONLY what is needed so `cargo build` succeeds, keeping the
std-collection rewrite and the original signature / `extern "C"` linkage.
Run `cargo build` to confirm before finishing.
"""


def identify_candidates(
    project: Path, manifest: dict[str, Any], config: dict[str, Any]
) -> list[Candidate]:
    limit = int(config.get("max_candidates", 1))
    prompt = IDENTIFY_PROMPT.format(max=limit)
    result = _run_claude(
        prompt, project, allowed_tools=_READ_TOOLS, max_turns=8, timeout=300
    )
    text = _account("identify", prompt, result)
    return candidates_from_json(text, limit)


def transform_candidate(
    project: Path,
    candidate: Candidate,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
    if candidate.kind == "tagged_union":
        prompt = ENUM_TRANSFORM_PROMPT.format(
            function=candidate.function, file=candidate.file
        )
    else:
        target = KIND_TARGET.get(candidate.kind, "Vec")
        prompt = _TRANSFORM_PROMPT.format(
            function=candidate.function, file=candidate.file, target=target
        )
    result = _run_claude(
        prompt, project, allowed_tools=_EDIT_TOOLS, max_turns=30, timeout=900
    )
    _account("transform", prompt, result)


def repair_candidate(
    project: Path, candidate: Candidate, errors: str, config: dict[str, Any]
) -> None:
    prompt = _REPAIR_PROMPT.format(
        function=candidate.function, file=candidate.file, errors=errors[-3000:]
    )
    result = _run_claude(
        prompt, project, allowed_tools=_EDIT_TOOLS, max_turns=30, timeout=900
    )
    _account("repair", prompt, result)
