"""Phase 1 — error-handling (`result`) family + the modularized transform routing.

Covered:
- the result family is registered (kinds `result`, `option`);
- the identify prompt advertises result only when the family is active;
- transform routing is registry-driven (`common.agentic_transform_prompt` /
  `common.single_transform_prompt` dispatch by the candidate's kind), so each
  family owns its prompt and the backends are abstraction-agnostic;
- `result` has a single-shot prompt (not whole-crate) while `enum` is declined;
- claude uses the result prompt; the `llm` backend transforms `result`
  single-shot (writing the rewritten file).

NOT covered (by design): no real LLM/CLI runs — the runners are stubbed. The
compile result, test-vector equivalence, and cross-function `?` propagation (a
later refinement) are verified at the pipeline level, not here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import claude_abstraction_recovery as claude
import common
import llm_abstraction_recovery as llm
from common import Candidate


def _c(kind: str) -> Candidate:
    return Candidate(kind=kind, file="src/x.rs", function="foo", description="")


def test_result_family_registered() -> None:
    assert "result" in [m.name for m in common.REGISTRY]
    assert common.KIND_TARGET["result"] == "Result"
    assert common.KIND_TARGET["option"] == "Option"
    # error handling is per-fn boundary-preserving -> single-shot feasible
    assert "result" not in common.WHOLE_CRATE_KINDS
    assert "option" not in common.WHOLE_CRATE_KINDS


def test_identify_advertises_result_when_active() -> None:
    p = common.identify_prompt({"abstractions": ["result"]}, [])
    assert "result" in p and "Result" in p and "Option" in p
    c = common.identify_prompt({"abstractions": ["containers"]}, [])
    assert "-> result" not in c  # excluded when the family is inactive


def test_agentic_transform_routes_by_family() -> None:
    assert "Result" in common.agentic_transform_prompt(_c("result"))
    assert "Option" in common.agentic_transform_prompt(_c("option"))
    assert "foo" in common.agentic_transform_prompt(_c("result"))
    # the other families still route correctly through the registry
    assert "Vec" in common.agentic_transform_prompt(_c("vec"))
    assert "WHOLE-CRATE" in common.agentic_transform_prompt(_c("tagged_union"))


def test_single_transform_result_available_enum_declined() -> None:
    rp = common.single_transform_prompt(_c("result"), "// code")
    assert rp is not None and "Result" in rp and "// code" in rp
    # enums are whole-crate -> no single-shot prompt
    assert common.single_transform_prompt(_c("tagged_union"), "// code") is None


def test_claude_result_uses_result_prompt(tmp_path, monkeypatch) -> None:
    seen: dict[str, str] = {}

    def fake(prompt: str, cwd: Path, **kw: Any) -> dict[str, Any]:
        seen["prompt"] = prompt
        return {}

    monkeypatch.setattr(claude, "_run_claude", fake)
    claude.transform_candidate(tmp_path, _c("result"), {}, {})
    assert "Result" in seen["prompt"] and "foo" in seen["prompt"]


def test_llm_transforms_result_single_shot(tmp_path, monkeypatch) -> None:
    """result is NOT whole-crate, so the single-shot llm backend handles it."""
    proj = tmp_path / "p"
    (proj / "src").mkdir(parents=True)
    (proj / "src" / "x.rs").write_text("// in\n", encoding="utf-8")
    monkeypatch.setattr(llm, "_chat", lambda *a, **k: "```rust\npub fn foo() {}\n```")
    llm.transform_candidate(proj, Candidate("result", "src/x.rs", "foo", ""), {}, {})
    assert "foo" in (proj / "src" / "x.rs").read_text()
