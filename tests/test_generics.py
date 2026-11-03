"""Phase 3 — generics family (hand-monomorphized copies -> one generic core).

Covered:
- the generics family is registered (kind `generic`);
- the identify prompt advertises generics only when the family is active;
- agentic transform routing picks the generics prompt for a `generic` candidate;
- the single-shot `llm` backend DECLINES `generic` (whole-crate migration);
- the `generic` family's symbolic analyzer is wired into the registry.

NOT covered (by design): no real agent/`cargo` run. The actual copy
reconciliation into one generic core, and the internals of the clone-family
detector binary, are not exercised here — only the family's registry wiring and
prompt/declines contract. Correctness is verified at the pipeline level.
"""

from __future__ import annotations

import common
import llm_abstraction_recovery as llm
import pytest
from common import Candidate


def _c(kind: str = "generic") -> Candidate:
    return Candidate(
        kind=kind, file="src/array_int.rs", function="array_int_new", description=""
    )


def test_generics_family_registered() -> None:
    assert "generics" in [m.name for m in common.REGISTRY]
    assert common.KIND_TARGET["generic"] == "generics"
    assert "generic" in common.WHOLE_CRATE_KINDS  # whole-crate reconciliation


def test_identify_advertises_generics_when_active() -> None:
    p = common.identify_prompt({"abstractions": ["generics"]}, [])
    assert "generic" in p and "Generic<T>" in p
    c = common.identify_prompt({"abstractions": ["containers"]}, [])
    assert "-> generic" not in c


def test_agentic_transform_routes_generic() -> None:
    gp = common.agentic_transform_prompt(_c())
    assert "Array<T>" in gp and "array_int_new" in gp


def test_llm_declines_generics() -> None:
    with pytest.raises(llm.LlmError):
        llm.transform_candidate("/tmp", _c(), {}, {})
    assert common.single_transform_prompt(_c(), "// code") is None


def test_generics_analyzer_registered() -> None:
    assert common.SYMBOLIC_ANALYZERS.get("generics") is common.find_clone_families
