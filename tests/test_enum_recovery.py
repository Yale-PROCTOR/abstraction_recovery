"""Tests for tagged-union -> enum recovery (identify kind + transform routing).

Covered:
- the enums family is registered with the right target + whole-crate flag
  (`tagged_union` -> `enum`, agentic-only);
- the identify prompt advertises `tagged_union` and candidates parse from JSON;
- transform routing picks the enum prompt for `tagged_union` and the collection
  prompt for a container kind (claude + opencode);
- the single-shot `llm` backend DECLINES `tagged_union` (whole-crate migration);
- a symbolic finder's candidates reach the identify call as hints.

NOT covered (by design): no real CLI/LLM runs — the backend runners are stubbed
to capture the assembled prompt. Correctness of the actual enum rewrite (the
whole-crate ripple, `cargo build`, and test-vector equivalence) is a
pipeline-level concern verified by the orchestrator, not here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import claude_abstraction_recovery as claude
import common
import llm_abstraction_recovery as llm
import opencode_abstraction_recovery as opencode
import pytest
from common import Candidate, Plan


def _cand(kind: str) -> Candidate:
    return Candidate(
        kind=kind, file="src/node.rs", function="new_node", description="AST node"
    )


def test_kind_target_and_whole_crate_set() -> None:
    assert common.KIND_TARGET["tagged_union"] == "enum"
    assert "tagged_union" in common.WHOLE_CRATE_KINDS
    assert "vec" not in common.WHOLE_CRATE_KINDS
    assert common.IDENTIFY_VERSION >= 7


def test_identify_prompt_advertises_tagged_union() -> None:
    assert "tagged_union" in common.IDENTIFY_PROMPT
    assert "enum" in common.IDENTIFY_PROMPT


def test_plan_from_json_parses_tagged_union() -> None:
    text = '[{"file":"src/node.rs","function":"new_node","kind":"tagged_union","description":"AST"}]'
    cands = common.plan_from_json(text, []).accepted
    assert len(cands) == 1 and cands[0].kind == "tagged_union"


def _capture_claude(monkeypatch) -> dict[str, str]:
    seen: dict[str, str] = {}

    def fake(prompt: str, cwd: Path, **kw: Any) -> dict[str, Any]:
        seen["prompt"] = prompt
        return {}

    monkeypatch.setattr(claude, "_run_claude", fake)
    return seen


def test_claude_tagged_union_uses_enum_prompt(tmp_path, monkeypatch) -> None:
    seen = _capture_claude(monkeypatch)
    claude.transform_candidate(tmp_path, _cand("tagged_union"), {}, {})
    assert "enum" in seen["prompt"]
    assert "WHOLE-CRATE" in seen["prompt"]
    assert "new_node" in seen["prompt"]


def test_claude_container_uses_collection_prompt(tmp_path, monkeypatch) -> None:
    seen = _capture_claude(monkeypatch)
    claude.transform_candidate(tmp_path, _cand("vec"), {}, {})
    # the container prompt names the target collection, not a whole-crate enum migration
    assert "Vec" in seen["prompt"]
    assert "WHOLE-CRATE" not in seen["prompt"]


def test_opencode_tagged_union_uses_enum_prompt(tmp_path, monkeypatch) -> None:
    seen: dict[str, str] = {}

    def fake(prompt: str, cwd: Path, **kw: Any) -> str:
        seen["prompt"] = prompt
        return ""

    monkeypatch.setattr(opencode, "_run_opencode", fake)
    opencode.transform_candidate(
        tmp_path, _cand("tagged_union"), {}, {"model": "openai/x"}
    )
    assert "enum" in seen["prompt"] and "WHOLE-CRATE" in seen["prompt"]


def test_llm_declines_tagged_union(tmp_path) -> None:
    with pytest.raises(llm.LlmError):
        llm.transform_candidate(tmp_path, _cand("tagged_union"), {}, {})


def _project(tmp_path):
    src = tmp_path / "src_crate"
    (src / "src").mkdir(parents=True)
    (src / "proctor.toml").write_text("[package]\nname='x'\n", encoding="utf-8")
    (src / "Cargo.toml").write_text("[package]\nname='x'\n", encoding="utf-8")
    (src / "src" / "lib.rs").write_text("// in\n", encoding="utf-8")
    return src, tmp_path / "out"


def test_symbolic_tagged_union_is_a_hint(tmp_path, monkeypatch) -> None:
    """The symbolic detector's tagged_union reaches identify as a hint, and the
    plan's order, not the detector's, decides what is transformed first."""
    import main

    src, dst = _project(tmp_path)
    container = Candidate(kind="vec", file="a.rs", function="f", description="c")
    tu = Candidate(
        kind="tagged_union",
        file="codegen.rs",
        function="Node",
        description="tu",
        source="analyzer",
    )
    seen: dict[str, Any] = {}

    def identify(project, manifest, config, hints):
        seen["hints"] = hints
        return Plan(accepted=[tu, container])

    monkeypatch.setattr(claude, "identify_candidates", identify)
    # patch the enums family's analyzer in the shared registry
    monkeypatch.setitem(common.SYMBOLIC_ANALYZERS, "enums", lambda *a, **k: [tu])
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    monkeypatch.setattr(main, "_present", lambda crate, name: True)
    done: list[str] = []

    def transform(project, cand, manifest, cfg):
        done.append(cand.kind)
        lib = project / "src" / "lib.rs"
        lib.write_text(lib.read_text(encoding="utf-8") + "// edit\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(claude, "transform_candidate", transform)

    # scope to containers+enums so other families' analyzers don't shell on the fixture
    main.run_stage(
        {
            "inputs": {"rust_project": str(src)},
            "outputs": {"rust_project": str(dst)},
            "config": {"backend": "claude", "abstractions": ["containers", "enums"]},
        }
    )
    assert seen["hints"] == [tu]
    assert done == ["tagged_union", "vec"]
