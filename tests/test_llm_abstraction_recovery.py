"""llm (single-shot OpenAI) backend.

Covered:
- code-block extraction variants (fenced rust / fenced plain / unfenced source /
  prose-with-no-code raises);
- identify parses candidates from the JSON reply, and returns [] when the crate
  has no `.rs` files;
- transform and repair write the rewritten/fixed file to disk;
- a transform targeting a missing file raises;
- `_chat` raises when `OPENAI_API_KEY` is unset.

NOT covered (by design): the OpenAI round-trip (`_chat`) is stubbed, so no
network / API key / real model output, and the retry-on-5xx/backoff path is not
exercised. Whole-crate declines live in the per-family tests; compile/vector
correctness is a pipeline-level concern."""

from pathlib import Path

import pytest

import common
import llm_abstraction_recovery as llm
from common import BackendError, Candidate


def _project(tmp: Path) -> Path:
    proj = tmp / "crate"
    (proj / "src").mkdir(parents=True)
    (proj / "src" / "list.rs").write_text(
        'pub struct L { p: *mut u8 }\npub unsafe extern "C" fn l_new() {}\n',
        encoding="utf-8",
    )
    return proj


def test_extract_code_variants():
    assert llm._extract_code("```rust\nfn a() {}\n```") == "fn a() {}"
    assert llm._extract_code("```\nstruct S;\n```") == "struct S;"
    # unfenced but plausibly source
    assert "fn main" in llm._extract_code("pub fn main() {}")
    # prose with no code -> error
    with pytest.raises(BackendError):
        llm._extract_code("Sure! I rewrote it for you.")


def test_identify_parses_candidates(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    reply = '[{"file": "src/list.rs", "function": "l_new", "kind": "vec", "description": "a list"}]'
    monkeypatch.setattr(llm, "_chat", lambda *a, **k: reply)

    cands = llm.identify_candidates(proj, {}, {}, []).accepted
    assert len(cands) == 1
    assert cands[0].file == "src/list.rs" and cands[0].kind == "vec"


def test_identify_empty_when_no_rs(tmp_path):
    proj = tmp_path / "empty"
    proj.mkdir()
    assert llm.identify_candidates(proj, {}, {}, []).accepted == []


def test_transform_writes_rewritten_file(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    cand = Candidate(kind="vec", file="src/list.rs", function="l_new", description="")
    monkeypatch.setattr(
        llm,
        "_chat",
        lambda *a, **k: "```rust\npub struct L { v: Vec<u8> }\n```",
    )

    llm.transform_candidate(proj, cand, {}, {})
    out = (proj / "src" / "list.rs").read_text()
    assert "Vec<u8>" in out and "*mut" not in out


def test_transform_missing_file_raises(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    cand = Candidate(kind="vec", file="src/nope.rs", function="f", description="")
    monkeypatch.setattr(llm, "_chat", lambda *a, **k: "```rust\nx\n```")
    with pytest.raises(BackendError):
        llm.transform_candidate(proj, cand, {}, {})


def test_repair_writes_fixed_file(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    cand = Candidate(kind="vec", file="src/list.rs", function="l_new", description="")
    monkeypatch.setattr(
        llm, "_chat", lambda *a, **k: "```rust\n// fixed\nfn ok() {}\n```"
    )

    llm.repair_candidate(proj, cand, "error[E0433]: boom", {})
    assert "fixed" in (proj / "src" / "list.rs").read_text()


def test_chat_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(BackendError):
        llm._chat("sys", "user", kind="identify", config={})


def test_transform_decline_leaves_the_file_alone(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    before = (proj / "src" / "list.rs").read_text(encoding="utf-8")
    monkeypatch.setattr(llm, "_chat", lambda *a, **k: "DECLINED: hands out nodes")
    cand = Candidate(kind="vec", file="src/list.rs", function="l_new", description="")
    reply = llm.transform_candidate(proj, cand, {}, {})
    assert common.decline_reason(reply) == "hands out nodes"
    assert (proj / "src" / "list.rs").read_text(encoding="utf-8") == before
