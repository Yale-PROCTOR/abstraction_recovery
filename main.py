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
# Prompt versions (bump when a prompt changes). v2: identify/transform
# generalized — dropped the test-case-specific stb_ds/`arr*` names (cases are
# unseen) and broadened from dynamic-array->Vec to the full family of C data
# structures -> std collections (Vec/VecDeque/HashMap/HashSet/BinaryHeap/
# BTreeMap/BTreeSet); repair reworded. transform v3: change ONLY the data
# structure's definition + usage, leave all other code untouched even if
# unidiomatic/unsafe (other stages own those). identify v3: strict candidate
# judgment -- reject structures with no faithful std match (Bloom filter, pool,
# intrusive), APIs that expose internal node pointers or the raw backing store
# (get_buffer / thin opaque + struct_size), or that span multiple files.
_PROMPT_VERSION = {"identify": 3, "transform": 3, "repair": 2}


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


def _tail() -> dict[str, Any]:
    return {"models": _models(), "usage": _USAGE, "prompts": _PROMPTS}


# --- identify / transform / repair ---------------------------------------

_IDENTIFY_PROMPT = """\
This Rust crate was produced by C2Rust + CRAT (automatic C->Rust
translation), so it is raw, unsafe, C-idiom code -- and it often
re-implements a well-known data structure by hand.

Find a MINIMAL set of well-contained C-style data structures that a Rust
standard-library collection could replace WITHOUT changing the crate's
`extern "C"` public API. Recognize these patterns and the `kind` to report:

  - growable/dynamic array, manual stack (LIFO)      -> vec        (Vec)
  - queue, deque, ring / circular buffer             -> vecdeque   (VecDeque)
  - singly / doubly linked list                      -> vec  or  vecdeque
  - hash table / hash map                            -> hashmap    (HashMap)
  - hash set                                         -> hashset    (HashSet)
  - priority queue / binary heap                     -> binaryheap (BinaryHeap)
  - ordered / balanced-BST map (AVL, red-black, ...) -> btreemap   (BTreeMap)
  - ordered / balanced-BST set                       -> btreeset   (BTreeSet)

Prefer a structure with a clear implementation boundary (its own type and
functions in one place) whose semantics a std collection preserves exactly.

Be a STRICT judge: report a candidate ONLY if it is a clean, self-contained,
layout-independent swap. Do NOT report a structure when ANY of these hold --
a missed recovery is free, but a bad one costs correctness or adds unsafe:

  - No faithful std match: its defining behavior isn't one a std collection
    provides -- a Bloom filter, memory pool / arena, or an intrusive /
    self-referential structure. A std collection would fake or lose the
    semantics, so leave it alone.
  - The public API hands out or accepts POINTERS INTO its internal
    nodes/slots (returns `*mut Node`, callers walk `->next`, etc.). Backing
    that with a std collection either breaks the API or forces a pointless
    `malloc`->one-element-`Vec` swap that only adds code and unsafe -- skip it.
  - Its internal LAYOUT is externally observable: the API exposes the raw
    backing store (a `*_get_buffer` / `*_raw` / `*_data` accessor returning
    the internal array), OR the type is opaque with only a `*_struct_size`
    plus a thin op set (push/pop/enqueue) and no field accessors -- meaning
    callers or a test harness read its exact buffer / indices / capacity. A
    std collection lays memory out differently, so the swap cannot match.
  - It is woven through application logic or spread across several files
    rather than being one self-contained module.

When unsure, DO NOT report it.

Output ONLY a JSON array (no prose). Each item:
{{"file": "<path relative to crate root>",
  "function": "<a representative fn of the structure, or its core type's ctor>",
  "kind": "<vec|vecdeque|hashmap|hashset|binaryheap|btreemap|btreeset>",
  "description": "<one line: what it is and where>"}}
No candidates -> []. At most {max} items.
"""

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

#: candidate `kind` -> the Rust std collection the transform targets.
_KIND_TARGET = {
    "vec": "Vec",
    "vecdeque": "VecDeque",
    "hashmap": "HashMap",
    "hashset": "HashSet",
    "binaryheap": "BinaryHeap",
    "btreemap": "BTreeMap",
    "btreeset": "BTreeSet",
}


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
    target = _KIND_TARGET.get(candidate.kind, "Vec")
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

    candidates: list[Candidate] = []
    applied: list[dict[str, str]] = []
    give_up = ""
    try:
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
    except ClaudeError as exc:
        # The claude CLI crashed or ran out of turns (e.g. max_turns). Treat it
        # as a give-up: fall through to the give-up handling below so we NEVER
        # leave partially-edited, non-building code behind — fail-open restores
        # the input crate, matching the "recovery can never sink a run" contract.
        give_up = f"claude error: {exc}"

    if give_up:
        ok, detail = False, give_up
    elif dst.exists():
        ok, detail = validate(dst)
    else:
        ok, detail = False, "no output produced"
    shutil.rmtree(dst / "target", ignore_errors=True)

    if not ok or not applied:
        reason = detail or "no candidate transformed cleanly"
        # Either way, don't hand a broken crate downstream: drop our output dir
        # so the orchestrator forwards the (validating) input crate.
        shutil.rmtree(dst, ignore_errors=True)
        if config.get("on_give_up", "skip") == "fail":
            return {
                **base,
                **_tail(),
                "status": "failure",
                "metrics": {"candidates": len(candidates), "applied": len(applied)},
                "error": f"abstraction recovery did not validate: {reason[:500]}",
            }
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
