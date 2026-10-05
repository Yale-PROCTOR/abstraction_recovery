"""Tests for tagged-union -> enum recovery (identify kind + transform routing).

The backend runners are stubbed to capture the prompt, so no CLI/LLM runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import claude_abstraction_recovery as claude
import common
import llm_abstraction_recovery as llm
import opencode_abstraction_recovery as opencode
import pytest
from common import Candidate


def _cand(kind: str) -> Candidate:
    return Candidate(kind=kind, file="src/node.rs", function="new_node", description="AST node")


def test_kind_target_and_whole_crate_set() -> None:
    assert common.KIND_TARGET["tagged_union"] == "enum"
    assert "tagged_union" in common.WHOLE_CRATE_KINDS
    assert "vec" not in common.WHOLE_CRATE_KINDS
    assert common.IDENTIFY_VERSION >= 7


def test_identify_prompt_advertises_tagged_union() -> None:
    assert "tagged_union" in common.IDENTIFY_PROMPT
    assert "enum" in common.IDENTIFY_PROMPT


def test_candidates_from_json_parses_tagged_union() -> None:
    text = '[{"file":"src/node.rs","function":"new_node","kind":"tagged_union","description":"AST"}]'
    cands = common.candidates_from_json(text, 1)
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
