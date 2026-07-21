#!/usr/bin/env python3
"""Abstraction recovery stage — scaffold.

Contract: docs/stage-contract.md in the proctor repo. The shape below
implements the agreed fail-open design:

  1. identify candidate abstractions in the INPUT project (before
     copying anything);
  2. no candidates -> status "skipped": the orchestrator forwards the
     input project unchanged, the pipeline continues;
  3. candidates -> copy input to the output destination, transform the
     copy, then validate (cargo build + run_test.sh) with a bounded
     LLM repair loop;
  4. repair budget exhausted -> on_give_up = "skip" (default) cleans up
     and reports "skipped" so a failed recovery can never sink the run;
     "fail" reports a failure for experiments that measure success rate.

Everything marked TODO is the actual research work. The envelope
handling, validation loop, and reporting around it are done.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STAGE_ID = "abstraction_recovery"
STAGE_VERSION = "0.0.1"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Candidate:
    """A C-idiom implementation worth replacing with a Rust abstraction."""

    kind: str  # e.g. "vec", "linked_list", "hash_table"
    description: str
    # add: item paths, spans, evidence...


def identify_candidates(
    project: Path, manifest: dict[str, Any], config: dict[str, Any]
) -> list[Candidate]:
    """TODO: find C-idiom data structures (dynamic arrays first).

    Options: proctor's context index (`proctor.context`), syn-based
    heuristics, or an LLM survey pass. Runs against the INPUT project.
    """
    _ = (project, manifest, config)
    return []


def transform_candidate(
    project: Path,
    candidate: Candidate,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """TODO: replace the implementation, minimizing unrelated changes.

    Must respect existing wrapper entries in proctor.toml and update it
    when API-preserving wrappers are introduced (library targets).
    Raise on failure; the caller owns the repair loop.
    """
    raise NotImplementedError


def validate(project: Path, test_package: Path | None) -> tuple[bool, str]:
    """cargo build, then run_test.sh <test_data> <artifact> if tests exist."""
    build = subprocess.run(
        ["cargo", "build"], cwd=project, capture_output=True, text=True
    )
    if build.returncode != 0:
        return False, f"build failed:\n{build.stderr[-2000:]}"
    if test_package is None:
        return True, ""
    # minimal artifact location; use proctor.testing.runner if you
    # depend on the proctor package
    manifest = tomllib.loads((project / "proctor.toml").read_text(encoding="utf-8"))
    name = manifest["target_name"]
    if manifest["target_kind"] == "library":
        artifact = project / "target" / "debug" / f"lib{name}.so"
    else:
        artifact = project / "target" / "debug" / name
    test = subprocess.run(
        [
            str(Path(test_package) / "run_test.sh"),
            str(Path(test_package) / "test_data"),
            str(artifact),
        ],
        capture_output=True,
        text=True,
    )
    if test.returncode != 0:
        return False, f"tests failed (exit {test.returncode}):\n{test.stderr[-2000:]}"
    return True, ""


def run_stage(envelope: dict[str, Any]) -> dict[str, Any]:
    config = envelope.get("config", {})
    src = Path(envelope["inputs"]["rust_project"])
    dst = Path(envelope["outputs"]["rust_project"])
    test_package = envelope["inputs"].get("test_package")
    manifest = tomllib.loads((src / "proctor.toml").read_text(encoding="utf-8"))

    base = {
        "schema_version": SCHEMA_VERSION,
        "stage_id": STAGE_ID,
        "stage_version": STAGE_VERSION,
        "config_used": config,
        # fill these in when the LLM work lands (self-contained stages
        # must self-report; see the contract):
        "models": [],
        "usage": None,
        "prompts": [],
    }

    candidates = identify_candidates(src, manifest, config)
    if not candidates:
        return {
            **base,
            "status": "skipped",
            "metrics": {"candidates": 0},
            "metadata": {"reason": "no candidate abstractions found"},
            "error": None,
        }

    shutil.copytree(src, dst)
    applied: list[str] = []
    for candidate in candidates:
        # TODO: bounded repair loop per candidate:
        #   transform_candidate(...) -> validate(...) -> on failure,
        #   feed diagnostics back to the LLM, at most
        #   config["max_repair_iterations"] times; revert the candidate
        #   on exhaustion.
        transform_candidate(dst, candidate, manifest, config)
        applied.append(candidate.kind)

    ok, detail = validate(dst, Path(test_package) if test_package else None)
    shutil.rmtree(dst / "target", ignore_errors=True)
    if not ok:
        if config.get("on_give_up", "skip") == "fail":
            return {
                **base,
                "status": "failure",
                "metrics": {"candidates": len(candidates)},
                "error": f"abstraction recovery did not validate: {detail}",
            }
        shutil.rmtree(dst, ignore_errors=True)  # fail-open: forward input
        return {
            **base,
            "status": "skipped",
            "metrics": {"candidates": len(candidates), "applied": 0},
            "metadata": {"reason": f"gave up: {detail[:500]}"},
            "error": None,
        }

    return {
        **base,
        "status": "success",
        "outputs": {"rust_project": str(dst), "rule_set": None},
        "metrics": {"candidates": len(candidates), "applied": len(applied)},
        "metadata": {"abstractions_applied": applied},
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
