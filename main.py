#!/usr/bin/env python3
"""Abstraction recovery stage — entry point + shared orchestration.

Identifies a minimal set of C-idiom data structures in a C2Rust+CRAT project
and transforms them into idiomatic Rust abstractions (std collections, and
data-carrying `enum`s for tagged unions), with a bounded cargo-build repair
loop and fail-open semantics.

The identify / transform / repair work is done by a pluggable BACKEND, chosen
by `config.backend`:
  - "claude" (default): the Claude Code agentic CLI — claude_abstraction_recovery.py
  - "opencode": an agentic OpenAI/GPT CLI (OpenCode) — opencode_abstraction_recovery.py
  - "llm": a single-prompt OpenAI/GPT loop — llm_abstraction_recovery.py

This module owns only the backend-independent orchestration: fail-open, the
copy-input -> transform -> validate -> repair loop, and the output envelope.

Contract (docs/stage-contract.md): fail-open. Identify candidates in the INPUT
project; no candidates -> "skipped" (orchestrator forwards input unchanged).
Otherwise copy input -> output, transform the copy, validate (cargo build) with
a bounded repair loop; on give-up, `on_give_up` decides skip (default,
fail-open) vs fail. A backend crash is caught and also fails open.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

import quality
from common import (
    SCHEMA_VERSION,
    STAGE_ID,
    STAGE_VERSION,
    SYMBOLIC_ANALYZERS,
    BackendError,
    Candidate,
    active_modules,
    validate,
)


def _symbolic_enabled(name: str, config: dict[str, Any]) -> bool:
    """Whether family ``name``'s symbolic analyzer should run: per-family
    ``symbolic_<name>`` (default: the global ``symbolic``, default True), with the
    legacy ``symbolic_tagged_union`` still honored for enums."""
    if name == "enums" and not config.get("symbolic_tagged_union", True):
        return False
    return bool(config.get(f"symbolic_{name}", config.get("symbolic", True)))


_BACKENDS: dict[str, Any] = {}


def _backend(name: str):
    """Load (and cache) the backend module named by `config.backend`."""
    if name not in _BACKENDS:
        if name == "llm":
            import llm_abstraction_recovery as mod
        elif name == "opencode":
            import opencode_abstraction_recovery as mod
        else:
            import claude_abstraction_recovery as mod
        _BACKENDS[name] = mod
    return _BACKENDS[name]


def _refine_loop(
    backend: Any, src: Path, dst: Path, candidate: Candidate, config: dict[str, Any]
) -> None:
    """Self-diagnostic quality descent (opt-in via ``quality_gate``): while the
    symbolic panel flags avoidable unsafe / facade residue in the just-recovered
    file, re-prompt the backend with a critique and re-validate. Fail-open: a
    refine that errors or breaks the build reverts to the last building version
    and stops, so the descent can never sink a valid recovery."""
    max_q = int(config.get("max_quality_iterations", 2))
    threshold = config.get("residual_threshold")
    scope = config.get("quality_scope", "touched")
    target_file = dst / candidate.file
    refine = getattr(backend, "refine_candidate", None) or backend.repair_candidate
    for _ in range(max_q):
        report = quality.assess(src, dst, candidate.file, scope=scope)
        if not report.needs_repair(residual_threshold=threshold):
            break
        critique = report.render_critique()
        if not critique:
            break
        snapshot = (
            target_file.read_text(encoding="utf-8", errors="replace")
            if target_file.is_file()
            else None
        )
        try:
            refine(dst, candidate, critique, config)
        except BackendError:
            if snapshot is not None:
                target_file.write_text(snapshot, encoding="utf-8")
            break
        ok, _detail = validate(dst)
        if not ok:
            # the refine broke the build -> restore the last building version
            if snapshot is not None:
                target_file.write_text(snapshot, encoding="utf-8")
            break


def run_stage(envelope: dict[str, Any]) -> dict[str, Any]:
    config = envelope.get("config", {})
    backend = _backend(str(config.get("backend", "claude")))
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
    # Which abstraction families to look for (modular; config.abstractions,
    # default all). Narrows the identify prompt (via the backend), the kinds we
    # keep, and which families' symbolic analyzers run.
    active = active_modules(config)
    active_kinds = {k for m in active for k in m.kinds}

    try:
        candidates = backend.identify_candidates(src, manifest, config)
        # Drop any candidate whose kind isn't in an active family (the model may
        # volunteer kinds we didn't ask for).
        candidates = [c for c in candidates if c.kind in active_kinds]
        max_candidates = int(config.get("max_candidates", 1))
        # Symbolic DETECTION hints: deterministic candidates each active family's
        # analyzer surfaces that the LLM scan can miss or mis-rank (the big AST
        # node for enums, the core error-returning API for result, ...). Merge
        # them with the LLM candidates (dedup by file+function); `symbolic_first`
        # puts them ahead (an analyzer-focused run), off by default.
        symbolic: list[Candidate] = []
        for m in active:
            analyzer = SYMBOLIC_ANALYZERS.get(m.name)
            if analyzer and _symbolic_enabled(m.name, config):
                symbolic += analyzer(src, limit=max_candidates)
        if symbolic:
            seen = {(c.file, c.function) for c in symbolic}
            llm = [c for c in candidates if (c.file, c.function) not in seen]
            first = config.get(
                "symbolic_first", config.get("tagged_union_first", False)
            )
            candidates = (symbolic + llm if first else llm + symbolic)[:max_candidates]
        if not candidates:
            return {
                **base,
                **backend.tail(),
                "status": "skipped",
                "metrics": {"candidates": 0},
                "metadata": {"reason": "no candidate abstractions found"},
                "error": None,
            }

        if dst.exists():
            shutil.rmtree(dst)
        # symlinks=True: copy symlinks as-is rather than following them. The
        # test_generation stage leaves a `translated_rust -> .` self-alias in its
        # output; following it recurses forever (ELOOP). discipline_repair's copy
        # already guards against this; mirror that tolerance here.
        shutil.copytree(src, dst, symlinks=True)

        for candidate in candidates:
            backend.transform_candidate(dst, candidate, manifest, config)
            ok, detail = validate(dst)
            attempts = 0
            while not ok and attempts < max_repair:
                backend.repair_candidate(dst, candidate, detail, config)
                ok, detail = validate(dst)
                attempts += 1
            if ok:
                applied.append({"kind": candidate.kind, "function": candidate.function})
                if config.get("quality_gate"):
                    _refine_loop(backend, src, dst, candidate, config)
    except BackendError as exc:
        # The backend crashed or ran out of budget (claude max_turns, an LLM/API
        # error, a bad reply). Treat it as a give-up: fall through to the give-up
        # handling below so we NEVER leave partially-edited, non-building code
        # behind -- fail-open restores the input crate ("recovery can never sink
        # a run").
        give_up = f"{type(exc).__name__}: {exc}"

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
                **backend.tail(),
                "status": "failure",
                "metrics": {"candidates": len(candidates), "applied": len(applied)},
                "error": f"abstraction recovery did not validate: {reason[:500]}",
            }
        return {
            **base,
            **backend.tail(),
            "status": "skipped",
            "metrics": {"candidates": len(candidates), "applied": 0},
            "metadata": {"reason": f"gave up: {reason[:500]}"},
            "error": None,
        }

    # Non-gating quality panel (best-effort; no-op if the tools aren't built).
    metrics: dict[str, Any] = {"candidates": len(candidates), "applied": len(applied)}
    metadata: dict[str, Any] = {
        "abstractions_applied": applied,
        **backend.extra_metadata(),
    }
    try:
        panel = quality.assess(src, dst, scope=config.get("quality_scope", "touched"))
        if panel.available:
            metrics["residual_unsafe"] = panel.residual_unsafe
            metadata["recovery_quality"] = panel.to_dict()
    except Exception:
        pass

    return {
        **base,
        **backend.tail(),
        "status": "success",
        "outputs": {"rust_project": str(dst), "rule_set": None},
        "metrics": metrics,
        "metadata": metadata,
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
