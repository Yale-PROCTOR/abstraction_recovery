"""Phase 2 — RAII family (manual `*_free` -> `Drop`, manual refcount -> `Rc`).

Covered:
- the raii family is registered (kinds `drop`, `rc`);
- the identify prompt advertises raii only when the family is active;
- agentic transform routing picks the raii prompt for both `drop` and `rc`;
- the single-shot `llm` backend DECLINES raii (whole-crate migration);
- the raii family's symbolic analyzer is wired into the registry.

NOT covered (by design): no real agent/`cargo` run. The actual `Drop`/`Rc`
migration and the internals of the free-site detector binary are not exercised
here — only the family's registry wiring and prompt/declines contract.
Correctness is verified at the pipeline level.
"""

from __future__ import annotations

import common
import llm_abstraction_recovery as llm
import pytest
from common import Candidate


def _c(kind: str) -> Candidate:
    return Candidate(kind=kind, file="src/x.rs", function="x_free", description="")


def test_raii_family_registered() -> None:
    assert "raii" in [m.name for m in common.REGISTRY]
    assert common.KIND_TARGET["drop"] == "Drop"
    assert common.KIND_TARGET["rc"] == "Rc"
    # ownership is a whole-crate migration -> agentic only
    assert "drop" in common.WHOLE_CRATE_KINDS
    assert "rc" in common.WHOLE_CRATE_KINDS


def test_identify_advertises_raii_when_active() -> None:
    p = common.identify_prompt({"abstractions": ["raii"]}, [])
    assert "drop" in p and "Drop" in p and "Rc" in p
    c = common.identify_prompt({"abstractions": ["containers"]}, [])
    assert "-> drop" not in c


def test_agentic_transform_routes_drop_and_rc() -> None:
    dp = common.agentic_transform_prompt(_c("drop"))
    assert "Drop" in dp and "Box::from_raw" in dp and "x_free" in dp
    rp = common.agentic_transform_prompt(_c("rc"))
    assert "Rc" in rp


def test_llm_declines_raii() -> None:
    with pytest.raises(llm.LlmError):
        llm.transform_candidate("/tmp", _c("drop"), {}, {})
    # agentic-only: no single-shot transform prompt
    assert common.single_transform_prompt(_c("drop"), "// code") is None


def test_raii_analyzer_registered() -> None:
    assert common.SYMBOLIC_ANALYZERS.get("raii") is common.find_free_sites
