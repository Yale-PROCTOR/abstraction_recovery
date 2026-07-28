#!/usr/bin/env python3
"""Abstraction recovery stage — minimal LLM implementation.

Drives the **Claude Code** CLI (`claude`) to identify and transform a
minimal set of C-idiom data structures in a C2Rust+CRAT project into
idiomatic Rust abstractions, then validates with a bounded repair loop.

Contract (docs/stage-contract.md): fail-open. Identify candidates in the
INPUT project; no candidates -> "skipped" (orchestrator forwards input
unchanged). Otherwise copy input -> output, transform the copy, validate
(cargo build) with an LLM repair loop; on give-up, `on_give_up` decides
skip (default, fail-open) vs fail.

Needs `claude` on PATH and ANTHROPIC_API_KEY in the environment.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STAGE_ID = "abstraction_recovery"
STAGE_VERSION = "0.1.0"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Candidate:
    """A C-idiom implementation worth replacing with a Rust abstraction."""

    kind: str
    file: str
    function: str
    description: str


# --- Claude Code driver ---------------------------------------------------


class ClaudeError(RuntimeError):
    pass


# Sandbox: claude may read/search the crate, and for transforms edit any
# file in it and run cargo — nothing else (no arbitrary shell, no
# network). File tools are already scoped to cwd by Claude Code.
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

    Permissions are scoped via --allowedTools: the survey pass is
    read-only; transform/repair may edit files in the crate and run
    cargo. Tools outside the list are auto-denied (headless), so nothing
    hangs and claude cannot run arbitrary commands."""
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
    try:
        return json.loads(proc.stdout)  # type: ignore[no-any-return]
    except json.JSONDecodeError as exc:
        raise ClaudeError(f"claude produced non-JSON output: {exc}") from exc


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    """Pull the first JSON array out of a model reply (tolerates fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


# accumulated across all claude calls, for self-reporting (shapes match
# the stage_output contract: usage fields, models[] and prompts[] objects)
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
    _PROMPTS.append({"id": kind, "version": 1})
    return str(result.get("result", ""))


def _models() -> list[dict[str, str]]:
    if not _MODELS:
        return [{"provider": "anthropic", "model": "claude-code"}]
    return [{"provider": prov, "model": name} for name, prov in _MODELS.items()]


def _tail() -> dict[str, Any]:
    return {"models": _models(), "usage": _USAGE, "prompts": _PROMPTS}


# --- identify / transform / repair ---------------------------------------

_IDENTIFY_PROMPT = """\
This Rust crate was produced by C2Rust + CRAT (automatic C->Rust
translation), so it is raw, unsafe, C-idiom code.

Find a MINIMAL set of self-contained functions that implement a C-style
manual DYNAMIC ARRAY -- e.g. a raw `*mut T` grown/reallocated by hand, or
an stb_ds-style `arr*` push/delete/free pattern on a function-LOCAL
array -- that could be rewritten with Rust's `std::vec::Vec` WITHOUT
changing the crate's `extern "C"` public API.

Strongly prefer ONE small function that allocates, fills, and frees its
OWN local array. Do NOT pick shared allocator/library helpers used across
many call sites.

Output ONLY a JSON array (no prose). Each item:
{{"file": "<path relative to crate root>", "function": "<fn name>",
  "kind": "vec", "description": "<one line>"}}
No candidates -> []. At most {max} items.
"""

_TRANSFORM_PROMPT = """\
In this Rust crate (C2Rust+CRAT output), rewrite the function
`{function}` in `{file}` so its internal manual dynamic array is replaced
by an idiomatic Rust `std::vec::Vec`.

Rules:
- Preserve the function's EXACT signature and any `extern "C"` /
  `#[no_mangle]` linkage. The public API must not change.
- Preserve observable behavior: same elements pushed/removed in the same
  order, same effects.
- Replace manual grow/alloc / `arrpush` / `arrdel` / `arrdelswap` /
  `arrfree` (or raw pointer + realloc) with `Vec::push`, `Vec::remove`,
  `Vec::swap_remove`, etc.
- Keep the change MINIMAL and localized to this one function.
- The crate MUST still compile. Run `cargo build` and fix any errors you
  introduce before finishing.
"""

_REPAIR_PROMPT = """\
Your rewrite of `{function}` in `{file}` left the crate not compiling.
`cargo build` reported:

{errors}

Fix ONLY what is needed so `cargo build` succeeds, keeping the Vec-based
rewrite and the original signature / `extern "C"` linkage. Run
`cargo build` to confirm before finishing.
"""


def identify_candidates(
    project: Path, manifest: dict[str, Any], config: dict[str, Any]
) -> list[Candidate]:
    limit = int(config.get("max_candidates", 1))
    prompt = _IDENTIFY_PROMPT.format(max=limit)
    result = _run_claude(
        prompt, project, allowed_tools=_READ_TOOLS, max_turns=8, timeout=300
    )
    text = _account("identify", prompt, result)
    out: list[Candidate] = []
    for item in _extract_json_array(text)[:limit]:
        if isinstance(item, dict) and item.get("file") and item.get("function"):
            out.append(
                Candidate(
                    kind=str(item.get("kind", "vec")),
                    file=str(item["file"]),
                    function=str(item["function"]),
                    description=str(item.get("description", "")),
                )
            )
    return out


def transform_candidate(
    project: Path,
    candidate: Candidate,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
    prompt = _TRANSFORM_PROMPT.format(function=candidate.function, file=candidate.file)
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


def validate(project: Path) -> tuple[bool, str]:
    """Minimal internal check: the transformed crate must compile.

    Authoritative correctness (test vectors) is checked at the pipeline
    level by the orchestrator's per-stage vector verification."""
    build = subprocess.run(
        ["cargo", "build", "--release"],
        cwd=project,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        return False, f"build failed:\n{build.stderr[-3000:]}"
    return True, ""


def run_stage(envelope: dict[str, Any]) -> dict[str, Any]:
    config = envelope.get("config", {})
    src = Path(envelope["inputs"]["rust_project"])
    dst = Path(envelope["outputs"]["rust_project"])
    manifest = tomllib.loads((src / "proctor.toml").read_text(encoding="utf-8"))
    max_repair = int(config.get("max_repair_iterations", 3))

    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage_id": STAGE_ID,
        "stage_version": STAGE_VERSION,
        "config_used": config,
    }

    candidates = identify_candidates(src, manifest, config)
    if not candidates:
        return {
            **base,
            **_tail(),
            "status": "skipped",
            "metrics": {"candidates": 0},
            "metadata": {"reason": "no candidate abstractions found"},
            "error": None,
        }

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    applied: list[dict[str, str]] = []
    for candidate in candidates:
        transform_candidate(dst, candidate, manifest, config)
        ok, detail = validate(dst)
        attempts = 0
        while not ok and attempts < max_repair:
            repair_candidate(dst, candidate, detail, config)
            ok, detail = validate(dst)
            attempts += 1
        if ok:
            applied.append({"kind": candidate.kind, "function": candidate.function})

    ok, detail = validate(dst)
    shutil.rmtree(dst / "target", ignore_errors=True)

    if not ok or not applied:
        reason = detail or "no candidate transformed cleanly"
        if config.get("on_give_up", "skip") == "fail":
            return {
                **base,
                **_tail(),
                "status": "failure",
                "metrics": {"candidates": len(candidates), "applied": len(applied)},
                "error": f"abstraction recovery did not validate: {reason[:500]}",
            }
        shutil.rmtree(dst, ignore_errors=True)  # fail-open: forward input
        return {
            **base,
            **_tail(),
            "status": "skipped",
            "metrics": {"candidates": len(candidates), "applied": 0},
            "metadata": {"reason": f"gave up: {reason[:500]}"},
            "error": None,
        }

    return {
        **base,
        **_tail(),
        "status": "success",
        "outputs": {"rust_project": str(dst), "rule_set": None},
        "metrics": {"candidates": len(candidates), "applied": len(applied)},
        "metadata": {"abstractions_applied": applied, "turns": _TURNS["n"]},
        "error": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    envelope = json.loads(args.input.read_text(encoding="utf-8"))
    try:
        output = run_stage(envelope)
    except Exception as exc:  # never die without an envelope
        output = {
            "schema_version": SCHEMA_VERSION,
            "status": "failure",
            "stage_id": STAGE_ID,
            "stage_version": STAGE_VERSION,
            "error": f"{type(exc).__name__}: {exc}",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return 0 if output["status"] != "failure" else 1


if __name__ == "__main__":
    sys.exit(main())
