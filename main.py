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

Flow: the active families' symbolic analyzers scan the INPUT project; their
candidates go to the backend's identify call as hints; its reply is a plan
(every candidate accepted or declined, the accepted ones in the order to
apply), and the accepted ones are transformed in that order.

Contract (docs/stage-contract.md): fail-open. No accepted candidate ->
"skipped" (orchestrator forwards input unchanged).
Otherwise copy input -> output, transform the copy, validate (cargo build) with
a bounded repair loop; on give-up, `on_give_up` decides skip (default,
fail-open) vs fail. A backend crash is caught and also fails open.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
import tomllib
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import quality
from abstractions.base import Plan
from validation import FinalValidation, ValidationDeadline
from common import (
    SCHEMA_VERSION,
    STAGE_ID,
    STAGE_VERSION,
    SYMBOLIC_ANALYZERS,
    BATCHED_KINDS,
    BackendError,
    Candidate,
    active_modules,
    batch_candidate,
    decline_reason,
    declined_members,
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
    backend: Any,
    base: Path,
    dst: Path,
    candidate: Candidate,
    config: dict[str, Any],
    manifest: dict[str, Any],
    tidy: Callable[[], None] = lambda: None,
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
    -- so a run shows why it refined and what came of it. ``tidy`` runs after
    each refine, before its build check (it drops added test files)."""
    max_q = int(config.get("max_quality_iterations", 2))
    threshold = config.get("residual_threshold")
    log: list[dict[str, str]] = []
    for _ in range(max_q):
        report = quality.assess(base, dst)
        if not report.needs_repair(residual_threshold=threshold):
            break
        critique = report.render_critique()
        if not critique:
            break
        record = {"critique": critique, "outcome": "kept"}
        log.append(record)
        with _Snapshot(dst) as snap:
            try:
                backend.refine_candidate(dst, candidate, critique, config, manifest)
                tidy()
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

    def changed(self) -> bool:
        """Whether the crate differs from the snapshot, ignoring ``target/`` and
        ``Cargo.lock`` (a build alone rewrites those)."""
        return _tree(self.crate) != _tree(self.copy)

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


#: seconds kept free under the stage timeout for the final build and the output.
_TIME_MARGIN_S = 300


class _Budget:
    """Cost and time limits on the candidate loop, which has no candidate cap.

    Before each candidate it asks whether one more, as costly and as slow as the
    worst so far, still fits; a limit that is None never stops the loop.
    ``spent`` reads the backend's running cost."""

    def __init__(self, max_usd: float | None, max_s: float | None, spent: Any) -> None:
        self.max_usd, self.max_s, self._spent = max_usd, max_s, spent
        self._start = time.monotonic()
        self._worst_usd = self._worst_s = 0.0
        self._mark = (0.0, 0.0)

    @classmethod
    def from_envelope(cls, envelope: dict[str, Any], backend: Any) -> _Budget:
        config = envelope.get("config", {})
        framework = envelope.get("framework") or {}
        max_usd = config.get("max_usd", (framework.get("budget") or {}).get("max_usd"))
        max_s = config.get("time_budget_s")
        if max_s is None and framework.get("timeout_s"):
            max_s = max(float(framework["timeout_s"]) - _TIME_MARGIN_S, 0.0)

        def spent() -> float:
            return float(backend.tail().get("usage", {}).get("cost_usd") or 0.0)

        return cls(
            None if max_usd is None else float(max_usd),
            None if max_s is None else float(max_s),
            spent,
        )

    def stop_reason(self) -> str | None:
        """Why the next candidate shouldn't start, or None if it fits."""
        usd, elapsed = self._spent(), time.monotonic() - self._start
        if self.max_usd is not None and usd + self._worst_usd > self.max_usd:
            return f"cost budget: ${usd:.2f} spent of ${self.max_usd:.2f}"
        if self.max_s is not None and elapsed + self._worst_s > self.max_s:
            return f"time budget: {elapsed:.0f}s used of {self.max_s:.0f}s"
        return None

    def begin(self) -> None:
        self._mark = (self._spent(), time.monotonic())

    def end(self) -> None:
        usd, t = self._mark
        self._worst_usd = max(self._worst_usd, self._spent() - usd)
        self._worst_s = max(self._worst_s, time.monotonic() - t)


def _checkpoint(
    crate: Path, root: Path, n: int, candidate: Candidate
) -> dict[str, Any]:
    """Save the crate after the ``n``-th applied candidate (without ``target/``)
    under ``root``, so the gate can verify each step: candidates build on each
    other, so a regression is pinned to the first checkpoint that has it.
    Returns the metadata entry; ``path`` is relative to the artifacts dir."""
    name = f"{n:02d}-{candidate.kind}-{re.sub(r'[^A-Za-z0-9_]+', '_', candidate.function)[:60]}"
    shutil.copytree(
        crate,
        root / name,
        symlinks=True,
        ignore=lambda d, names: ["target"] if Path(d) == crate else [],
    )
    return {
        "index": n,
        "kind": candidate.kind,
        "function": candidate.function,
        "path": f"checkpoints/{name}",
    }


def _where(c: Candidate) -> dict[str, str]:
    return {"kind": c.kind, "function": c.function}


def _next_step(queue: list[Candidate], size: int) -> list[Candidate]:
    """Pop the next step off ``queue``: its head, plus up to ``size`` - 1 of the
    candidates right after it with the same batched kind and file."""
    step = [queue.pop(0)]
    head = step[0]
    while (
        head.kind in BATCHED_KINDS
        and len(step) < size
        and queue
        and (queue[0].kind, queue[0].file) == (head.kind, head.file)
    ):
        step.append(queue.pop(0))
    return step


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` except ``target/`` and ``Cargo.lock``, by path."""
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.relative_to(root).parts[0] not in ("target", "Cargo.lock")
    }


#: Cargo's directories for test, benchmark and example targets. Files a backend
#: adds there aren't part of the recovery: they would only add their own code
#: (often `unsafe` calls into the C API) to what the crate is measured on.
_TEST_DIRS = ("tests", "benches", "examples")


def _drop_added_tests(src: Path, crate: Path) -> list[str]:
    """Delete files under ``_TEST_DIRS`` in ``crate`` that ``src`` doesn't have,
    and directories left empty; return the deleted files' paths."""
    removed: list[str] = []
    for d in _TEST_DIRS:
        top = crate / d
        if not top.is_dir():
            continue
        for p in sorted(top.rglob("*"), reverse=True):
            rel = p.relative_to(crate)
            if p.is_dir() and not p.is_symlink():
                if not any(p.iterdir()) and not (src / rel).exists():
                    p.rmdir()
            elif not (src / rel).exists():
                p.unlink()
                removed.append(rel.as_posix())
        if not any(top.iterdir()) and not (src / d).exists():
            top.rmdir()
    return sorted(removed)


def _present(crate: Path, name: str) -> bool:
    """Whether the crate's source still mentions ``name`` (a function or type).
    A name that isn't a plain identifier counts as present, so it is tried."""
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        return True
    word = re.compile(rf"\b{name}\b")
    return any(
        word.search(p.read_text(encoding="utf-8", errors="replace"))
        for p in crate.rglob("*.rs")
        if "target" not in p.relative_to(crate).parts
    )


def _plan_rows(plan: Plan, inactive: list[Candidate]) -> list[dict[str, str]]:
    """The identify plan as stage metadata: accepted (in apply order), declined,
    analyzer hints the reply left out, and candidates of an inactive kind."""
    groups = [
        ("accept", plan.accepted),
        ("decline", plan.declined),
        ("not addressed", plan.unaddressed),
        ("kind not active", inactive),
    ]
    return [
        {
            "kind": c.kind,
            "file": c.file,
            "function": c.function,
            "source": c.source,
            "decision": decision,
            "reason": c.reason,
        }
        for decision, cands in groups
        for c in cands
    ]


def _hints(src: Path, active: list[Any], config: dict[str, Any]) -> list[Candidate]:
    """Every candidate the active families' symbolic analyzers find, no limit."""
    hints: list[Candidate] = []
    for m in active:
        analyzer = SYMBOLIC_ANALYZERS.get(m.name)
        if analyzer and _symbolic_enabled(m.name, config):
            hints += analyzer(src)
    return hints


def run_stage(envelope: dict[str, Any]) -> dict[str, Any]:
    config = envelope.get("config", {})
    backend = _backend(str(config.get("backend", "claude")))
    src = Path(envelope["inputs"]["rust_project"])
    dst = Path(envelope["outputs"]["rust_project"])
    artifacts = envelope["outputs"].get("artifacts_dir")
    checkpoints_dir = Path(artifacts) / "checkpoints" if artifacts else None
    manifest = tomllib.loads((src / "proctor.toml").read_text(encoding="utf-8"))
    max_repair = int(config.get("max_repair_iterations", 3))
    validation = FinalValidation(envelope)
    budget = _Budget.from_envelope(envelope, backend)
    batch_size = int(config.get("batch_size", 8))

    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage_id": STAGE_ID,
        "stage_version": STAGE_VERSION,
        "config_used": config,
    }

    candidates: list[Candidate] = []
    plan_rows: list[dict[str, str]] = []
    applied: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    declined: list[dict[str, str]] = []
    not_attempted: list[dict[str, str]] = []
    revived: list[dict[str, str]] = []
    tests_removed: list[str] = []

    def drop_tests() -> None:
        tests_removed.extend(_drop_added_tests(src, dst))
        validation.restore_oracle(dst)

    checkpoints: list[dict[str, Any]] = []
    budget_stop: str | None = None
    give_up = ""
    # Which abstraction families to look for (modular; config.abstractions,
    # default all). Narrows the identify prompt (via the backend), the kinds we
    # keep, and which families' symbolic analyzers run.
    active = active_modules(config)
    active_kinds = {k for m in active for k in m.kinds}

    try:
        with validation.bounded():
            validation.prepare()
        # The analyzers surface what an LLM scan misses or mis-ranks (the big
        # AST node for enums, the core error-returning API for result, ...). The
        # model sees them as hints and judges them like its own finds.
        hints = _hints(src, active, config)
        plan = backend.identify_candidates(src, manifest, config, hints)
        # The model may volunteer kinds we didn't ask for; record and skip them.
        candidates = [c for c in plan.accepted if c.kind in active_kinds]
        inactive = [c for c in plan.accepted if c.kind not in active_kinds]
        plan_rows = _plan_rows(plan, inactive)
        if not candidates:
            return {
                **base,
                **backend.tail(),
                "status": "skipped",
                "metrics": {"candidates": 0},
                "metadata": {
                    "reason": "no candidate abstractions found",
                    "plan": plan_rows,
                    "test_validation": validation.report,
                },
                "error": None,
            }

        if dst.exists():
            shutil.rmtree(dst)
        # symlinks=True: copy symlinks as-is rather than following them. The
        # test_generation stage leaves a `translated_rust -> .` self-alias in its
        # output; following it recurses forever (ELOOP). discipline_repair's copy
        # already guards against this; mirror that tolerance here.
        if validation.has_oracle:
            validation.copy_project(dst)
        else:
            shutil.copytree(src, dst, symlinks=True)

        # Each step starts from the crate as the previous ones left it. A step is
        # one candidate, or consecutive same-file result/option candidates
        # transformed in one call. One that still doesn't build after its
        # repairs, or crashes the backend, is undone, so it can't sink the
        # candidates already recovered.
        # A candidate the model declines, or whose transform changes nothing, is
        # recorded as declined, not applied. One whose target an earlier step
        # removed is skipped without a call. A candidate the plan declined as
        # subsumed by one that then isn't applied is tried after it after all.
        # When the budget runs out, the rest of the plan is listed as not
        # attempted.
        queue = list(candidates)
        revivable = [
            c for c in plan.declined if c.subsumed_by and c.kind in active_kinds
        ]
        while queue:
            step = _next_step(queue, batch_size)
            budget_stop = budget.stop_reason()
            if budget_stop:
                not_attempted = [
                    {"kind": c.kind, "function": c.function} for c in step + queue
                ]
                break
            for c in [c for c in step if not _present(dst, c.function)]:
                step.remove(c)
                declined.append({**_where(c), "reason": "moot: no longer in the crate"})
            if not step:
                continue
            call = batch_candidate(step)
            failed: list[Candidate] = []
            budget.begin()  # measures this step's cost and time
            try:
                with _Snapshot(dst) as snap:
                    try:
                        reply = backend.transform_candidate(dst, call, manifest, config)
                        # Test files the model added aren't part of the recovery:
                        # drop them before "did it change anything" and every
                        # build check, so neither counts them.
                        drop_tests()
                        why = decline_reason(reply or "")
                        if (why is not None and len(step) == 1) or not snap.changed():
                            snap.restore()  # a decline may still have left edits
                            declined += [
                                {
                                    **_where(c),
                                    "reason": why or "the transform changed nothing",
                                }
                                for c in step
                            ]
                            failed = step
                            continue
                        ok, detail = validate(dst)
                        attempts = 0
                        while not ok and attempts < max_repair:
                            backend.repair_candidate(dst, call, detail, config)
                            drop_tests()
                            ok, detail = validate(dst)
                            attempts += 1
                    except BackendError as exc:
                        ok, detail = False, f"{type(exc).__name__}: {exc}"
                    if not ok:
                        snap.restore()
                        rejected += [
                            {**_where(c), "reason": detail[:300]} for c in step
                        ]
                        failed = step
                        continue
                    skipped = declined_members(reply or "", [c.function for c in step])
                    for c in step:
                        if c.function in skipped:
                            declined.append(
                                {**_where(c), "reason": skipped[c.function]}
                            )
                            failed.append(c)
                    refines: dict[str, Any] = {}
                    if config.get("quality_gate"):
                        # Judge this step against the crate as it was before it,
                        # so earlier steps' edits aren't counted as its own.
                        log = _refine_loop(
                            backend,
                            snap.copy,
                            dst,
                            call,
                            config,
                            manifest,
                            tidy=drop_tests,
                        )
                        refines = {
                            "refines": sum(r["outcome"] == "kept" for r in log),
                            "refine_log": log,
                        }
                    applied += [
                        {**_where(c), **refines} for c in step if c not in failed
                    ]
                    if checkpoints_dir is not None:
                        checkpoints.append(
                            _checkpoint(
                                dst, checkpoints_dir, len(checkpoints) + 1, call
                            )
                        )
            finally:
                budget.end()
                # A failed candidate's subsumed ones go next, so what it would
                # have covered is still recovered.
                back = [
                    r
                    for r in revivable
                    if r.subsumed_by in {c.function for c in failed}
                ]
                for r in back:
                    revivable.remove(r)
                    revived.append(_where(r))
                queue[:0] = back
    except (BackendError, ValidationDeadline) as exc:
        # Identify crashed or ran out of budget (an LLM/API error, a bad reply).
        # Give up: the handling below never leaves partially-edited code behind
        # -- fail-open forwards the input crate ("recovery can never sink a run").
        # A crash during one candidate is handled per candidate, above.
        give_up = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, ValidationDeadline):
            validation.timed_out()

    if give_up:
        ok, detail = False, give_up
    elif dst.exists():
        try:
            with validation.bounded() if validation.enabled else nullcontext():
                validation.restore_oracle(dst)
                ok, detail = validate(dst)
                if ok and applied and validation.enabled:
                    ok, detail = validation.finish(
                        dst, backend, manifest, validate, drop_tests
                    )
        except ValidationDeadline:
            ok, detail = False, validation.timed_out()
    else:
        ok, detail = False, "no output produced"
    shutil.rmtree(dst / "target", ignore_errors=True)

    if not ok or not applied:
        reason = detail or (
            rejected[-1]["reason"]
            if rejected
            else budget_stop
            or (
                "every candidate was declined"
                if declined
                else "no candidate transformed cleanly"
            )
        )
        # Either way, don't hand a broken crate downstream: drop our output dir
        # so the orchestrator forwards the (validating) input crate.
        shutil.rmtree(dst, ignore_errors=True)
        if config.get("on_give_up", "skip") == "fail":
            return {
                **base,
                **backend.tail(),
                "status": "failure",
                "metrics": _counts(candidates, applied, rejected, declined),
                "metadata": {
                    "abstractions_rejected": rejected,
                    "abstractions_declined": declined,
                    **_budget_meta(not_attempted, budget_stop),
                    "abstractions_revived": revived,
                    "plan": plan_rows,
                    "test_validation": validation.report,
                },
                "error": f"abstraction recovery did not validate: {reason[:500]}",
            }
        return {
            **base,
            **backend.tail(),
            "status": "skipped",
            "metrics": {
                **_counts(candidates, applied, rejected, declined),
                "applied": 0,
            },
            "metadata": {
                "reason": f"gave up: {reason[:500]}",
                "abstractions_rejected": rejected,
                "abstractions_declined": declined,
                **_budget_meta(not_attempted, budget_stop),
                "abstractions_revived": revived,
                "plan": plan_rows,
                "test_validation": validation.report,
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
        "metrics": _counts(candidates, applied, rejected, declined),
        "metadata": {
            "abstractions_applied": applied,
            "abstractions_rejected": rejected,
            "abstractions_declined": declined,
            **_budget_meta(not_attempted, budget_stop),
            "abstractions_revived": revived,
            "checkpoints": checkpoints,
            "tests_removed": tests_removed,
            "plan": plan_rows,
            "test_validation": validation.report,
            **backend.extra_metadata(),
        },
        "error": None,
    }


def _budget_meta(
    not_attempted: list[dict[str, str]], stop: str | None
) -> dict[str, Any]:
    """The candidates the budget left unattempted, and why, when it stopped."""
    if not stop:
        return {}
    return {"abstractions_not_attempted": not_attempted, "budget_stop": stop}


def _counts(
    candidates: list[Candidate],
    applied: list[Any],
    rejected: list[Any],
    declined: list[Any],
) -> dict[str, int]:
    return {
        "candidates": len(candidates),
        "applied": len(applied),
        "rejected": len(rejected),
        "declined": len(declined),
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
        framework = envelope.get("framework") if isinstance(envelope, dict) else None
        inputs = envelope.get("inputs") if isinstance(envelope, dict) else None
        source = inputs.get("rust_project") if isinstance(inputs, dict) else None
        try:
            no_fail = (
                isinstance(framework, dict)
                and framework.get("no_fail") is True
                and isinstance(source, str)
                and bool(source)
                and Path(source).is_dir()
            )
        except OSError:
            no_fail = False
        if no_fail:
            output.update(
                status="skipped",
                metadata={"no_fail": True, "skip_reason": output["error"]},
                error=None,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return 0 if output["status"] != "failure" else 1


if __name__ == "__main__":
    sys.exit(main())
