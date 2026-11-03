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
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import quality
from abstractions.base import Abstraction, module_for_kind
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
    backend: Any, base: Path, dst: Path, candidate: Candidate, config: dict[str, Any]
) -> list[dict[str, str]]:
    """Self-diagnostic quality descent (opt-in via ``quality_gate``): while
    ``quality.assess`` finds problems in the just-recovered crate, re-prompt the
    backend with its critique and re-validate. ``base`` is the crate as it was
    before this candidate, so only this candidate's edits are judged.

    Fail-open: a refine that errors or breaks the build is undone (the whole
    crate, not just the candidate's file, since an agentic backend may edit
    others) and the loop stops, so the descent never sinks a valid recovery.

    Returns one record per refine attempted: the critique sent, and its
    ``outcome`` -- ``kept``, ``build_failed`` or ``backend_error`` (both undone)
    -- so a run shows why it refined and what came of it."""
    max_q = int(config.get("max_quality_iterations", 2))
    threshold = config.get("residual_threshold")
    refine = getattr(backend, "refine_candidate", None) or backend.repair_candidate
    log: list[dict[str, str]] = []
    for _ in range(max_q):
        report = quality.assess(base, dst, candidate.file)
        if not report.needs_repair(residual_threshold=threshold):
            break
        critique = report.render_critique()
        if not critique:
            break
        record = {"critique": critique[:2000], "outcome": "kept"}
        log.append(record)
        with _Snapshot(dst) as snap:
            try:
                refine(dst, candidate, critique, config)
            except BackendError:
                snap.restore()
                record["outcome"] = "backend_error"
                break
            ok, _detail = validate(dst)
            if not ok:
                snap.restore()  # the refine broke the build
                record["outcome"] = "build_failed"
                break
    return log


class _Snapshot:
    """A copy of a crate (without ``target/``) that can be restored in place.
    Restoring keeps ``target/`` so the next build stays incremental."""

    def __init__(self, crate: Path) -> None:
        self.crate = crate
        self._dir = Path(tempfile.mkdtemp(prefix="absrec-snapshot-"))
        self.copy = self._dir / "crate"
        shutil.copytree(
            crate,
            self.copy,
            symlinks=True,
            ignore=lambda d, names: ["target"] if Path(d) == crate else [],
        )

    def restore(self) -> None:
        for child in self.crate.iterdir():
            if child.name == "target":
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        shutil.copytree(self.copy, self.crate, symlinks=True, dirs_exist_ok=True)

    def __enter__(self) -> _Snapshot:
        return self

    def __exit__(self, *exc: object) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)


def _select_candidates(
    llm: list[Candidate],
    symbolic: list[Candidate],
    active: list[Abstraction],
    limit: int,
    symbolic_first: bool,
) -> list[Candidate]:
    """Pick up to ``limit`` candidates fairly across families.

    Each family's candidates keep their order (the LLM's ranking, or the
    analyzer's score), with ``symbolic_first`` deciding whether the analyzer's
    or the LLM's come first. Then the families take turns: every family's best
    candidate, then every family's second best, and so on. Within one turn the
    preferred source goes first, then registry order. Scores can't be compared
    across families (each analyzer scores on its own scale), so this is what
    keeps the first registered family from taking every slot."""
    seen: set[tuple[str, str]] = set()
    tagged: list[tuple[Candidate, bool]] = []
    for c, is_symbolic in [(c, True) for c in symbolic] + [(c, False) for c in llm]:
        if (c.file, c.function) not in seen:  # a duplicate keeps the analyzer's
            seen.add((c.file, c.function))
            tagged.append((c, is_symbolic))
    per_family: dict[str, list[tuple[Candidate, bool]]] = {m.name: [] for m in active}
    for c, is_symbolic in tagged:
        fam = module_for_kind(active, c.kind)
        if fam is not None:
            per_family[fam.name].append((c, is_symbolic))
    for items in per_family.values():
        items.sort(key=lambda t: t[1] != symbolic_first)  # stable: keeps order
    out: list[Candidate] = []
    turn = 0
    while len(out) < limit:
        this_turn = [items[turn] for items in per_family.values() if len(items) > turn]
        if not this_turn:
            break
        this_turn.sort(key=lambda t: t[1] != symbolic_first)
        out += [c for c, _ in this_turn][: limit - len(out)]
        turn += 1
    return out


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
    applied: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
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
        # node for enums, the core error-returning API for result, ...). They are
        # merged with the LLM candidates by `_select_candidates`.
        symbolic: list[Candidate] = []
        for m in active:
            analyzer = SYMBOLIC_ANALYZERS.get(m.name)
            if analyzer and _symbolic_enabled(m.name, config):
                symbolic += analyzer(src, limit=max_candidates)
        first = bool(
            config.get("symbolic_first", config.get("tagged_union_first", False))
        )
        candidates = _select_candidates(
            candidates, symbolic, active, max_candidates, first
        )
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

        # Each candidate starts from the crate as the previous ones left it. One
        # that still doesn't build after its repairs, or crashes the backend, is
        # undone, so it can't sink the candidates already recovered.
        for candidate in candidates:
            with _Snapshot(dst) as snap:
                try:
                    backend.transform_candidate(dst, candidate, manifest, config)
                    ok, detail = validate(dst)
                    attempts = 0
                    while not ok and attempts < max_repair:
                        backend.repair_candidate(dst, candidate, detail, config)
                        ok, detail = validate(dst)
                        attempts += 1
                except BackendError as exc:
                    ok, detail = False, f"{type(exc).__name__}: {exc}"
                if not ok:
                    snap.restore()
                    rejected.append(
                        {
                            "kind": candidate.kind,
                            "function": candidate.function,
                            "reason": detail[:300],
                        }
                    )
                    continue
                entry: dict[str, Any] = {
                    "kind": candidate.kind,
                    "function": candidate.function,
                }
                if config.get("quality_gate"):
                    # Judge this candidate against the crate as it was before
                    # it, so earlier candidates' edits don't count as wandering.
                    log = _refine_loop(backend, snap.copy, dst, candidate, config)
                    entry["refines"] = sum(r["outcome"] == "kept" for r in log)
                    entry["refine_log"] = log
                applied.append(entry)
    except BackendError as exc:
        # Identify crashed or ran out of budget (an LLM/API error, a bad reply).
        # Give up: the handling below never leaves partially-edited code behind
        # -- fail-open forwards the input crate ("recovery can never sink a run").
        # A crash during one candidate is handled per candidate, above.
        give_up = f"{type(exc).__name__}: {exc}"

    if give_up:
        ok, detail = False, give_up
    elif dst.exists():
        ok, detail = validate(dst)
    else:
        ok, detail = False, "no output produced"
    shutil.rmtree(dst / "target", ignore_errors=True)

    if not ok or not applied:
        reason = detail or (
            rejected[-1]["reason"] if rejected else "no candidate transformed cleanly"
        )
        # Either way, don't hand a broken crate downstream: drop our output dir
        # so the orchestrator forwards the (validating) input crate.
        shutil.rmtree(dst, ignore_errors=True)
        if config.get("on_give_up", "skip") == "fail":
            return {
                **base,
                **backend.tail(),
                "status": "failure",
                "metrics": _counts(candidates, applied, rejected),
                "metadata": {"abstractions_rejected": rejected},
                "error": f"abstraction recovery did not validate: {reason[:500]}",
            }
        return {
            **base,
            **backend.tail(),
            "status": "skipped",
            "metrics": {**_counts(candidates, applied, rejected), "applied": 0},
            "metadata": {
                "reason": f"gave up: {reason[:500]}",
                "abstractions_rejected": rejected,
            },
            "error": None,
        }

    # Only stage facts here: proctor measures the result (unsafe, lines, ABI)
    # itself after every stage.
    return {
        **base,
        **backend.tail(),
        "status": "success",
        "outputs": {"rust_project": str(dst), "rule_set": None},
        "metrics": _counts(candidates, applied, rejected),
        "metadata": {
            "abstractions_applied": applied,
            "abstractions_rejected": rejected,
            **backend.extra_metadata(),
        },
        "error": None,
    }


def _counts(
    candidates: list[Candidate], applied: list[Any], rejected: list[Any]
) -> dict[str, int]:
    return {
        "candidates": len(candidates),
        "applied": len(applied),
        "rejected": len(rejected),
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
