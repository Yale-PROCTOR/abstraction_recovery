"""Modular abstraction registry: `config.abstractions` picks which families.

Covered:
- the default registry is every family; `select` narrows to the named families
  and fails safe (empty / all-unknown -> all);
- the kind->target and whole-crate maps derive from the registry;
- the identify prompt narrows to exactly the active families' kinds/detail;
- with only `containers` active, a `tagged_union` candidate is dropped and the
  symbolic analyzer for the inactive family is skipped.

NOT covered (by design): no backend or live run — this exercises only the pure
assembly/selection logic over the registry (prompt text, kept kinds, active
analyzers). Backend behavior lives in the per-backend / per-family tests.
"""

from __future__ import annotations

import pytest

import claude_abstraction_recovery as claude
import common
import main
from abstractions import rules
from common import Candidate, Plan


def test_registry_default_is_all() -> None:
    assert [m.name for m in common.active_modules({})] == [
        "containers",
        "enums",
        "result",
        "raii",
        "generics",
    ]


def test_select_narrows_and_fails_safe() -> None:
    assert [
        m.name for m in common.active_modules({"abstractions": ["containers"]})
    ] == ["containers"]
    # unknown names -> fail-safe to all (never an empty scan)
    assert [m.name for m in common.active_modules({"abstractions": ["nope"]})] == [
        "containers",
        "enums",
        "result",
        "raii",
        "generics",
    ]


def test_kind_maps_derived_from_registry() -> None:
    assert common.KIND_TARGET["vec"] == "Vec"
    assert common.KIND_TARGET["tagged_union"] == "enum"
    # whole-crate (agentic-only) kinds: tagged-union enum, raii ownership, generics
    assert common.WHOLE_CRATE_KINDS == frozenset(
        {"tagged_union", "drop", "rc", "generic"}
    )


def test_plan_from_json_rejects_missing_or_unknown_kind() -> None:
    # a well-formed candidate naming a registered kind parses
    ok = common.plan_from_json('[{"file": "a.rs", "function": "f", "kind": "vec"}]', [])
    assert ok.accepted and ok.accepted[0].kind == "vec"
    # NO explicit kind -> error (never silently defaulted to vec / containers)
    with pytest.raises(common.BackendError):
        common.plan_from_json('[{"file": "a.rs", "function": "f"}]', [])
    # a kind outside every registered family -> error
    with pytest.raises(common.BackendError):
        common.plan_from_json(
            '[{"file": "a.rs", "function": "f", "kind": "treap"}]', []
        )


def test_plan_from_json_splits_decisions_and_tracks_hints() -> None:
    hints = [
        Candidate("result", "a.rs", "f_err", "status", source="analyzer"),
        Candidate("drop", "a.rs", "s_free", "", source="analyzer"),
    ]
    reply = """[
      {"file": "a.rs", "function": "s_new", "kind": "vec", "decision": "accept",
       "reason": "owns its buffer"},
      {"file": "a.rs", "function": "s_new", "kind": "vec", "decision": "accept"},
      {"file": "a.rs", "function": "f_err", "kind": "result", "decision": "decline",
       "reason": "subsumed by s_new"}
    ]"""
    plan = common.plan_from_json(reply, hints)
    assert [(c.function, c.reason) for c in plan.accepted] == [
        ("s_new", "owns its buffer")  # the repeat is dropped
    ]
    assert [(c.function, c.source) for c in plan.declined] == [("f_err", "analyzer")]
    assert [c.function for c in plan.unaddressed] == ["s_free"]
    with pytest.raises(common.BackendError):
        common.plan_from_json(
            '[{"file": "a.rs", "function": "f", "kind": "vec", "decision": "maybe"}]',
            [],
        )


def test_identify_prompt_lists_hints() -> None:
    hint = Candidate("result", "src/a.rs", "f_err", "status via st", source="analyzer")
    prompt = common.identify_prompt({}, [hint])
    assert "result | src/a.rs | f_err | status via st" in prompt
    assert "hints, not instructions" in prompt
    assert "hints, not instructions" not in common.identify_prompt({}, [])
    assert "@@" not in prompt and "{" in prompt  # markers filled, braces unescaped


def test_transform_prompt_dispatch_by_kind() -> None:
    # each family owns its transform prompt; common dispatches by kind.
    vec = Candidate(kind="vec", file="a.rs", function="f", description="")
    tu = Candidate(kind="tagged_union", file="n.rs", function="Node", description="")
    # agentic: container kind -> collection prompt (names the target); tagged
    # union -> the whole-crate enum prompt.
    assert "Vec" in common.agentic_transform_prompt(vec)
    assert "WHOLE-CRATE" in common.agentic_transform_prompt(tu)
    # single-shot: containers have one; the agentic-only enum family declines.
    assert common.single_transform_prompt(vec, "// code") is not None
    assert common.single_transform_prompt(tu, "// code") is None
    # an unregistered kind raises rather than defaulting to a container / Vec.
    bad = Candidate(kind="treap", file="a.rs", function="f", description="")
    with pytest.raises(common.BackendError):
        common.agentic_transform_prompt(bad)


def test_identify_prompt_narrows_to_active_families() -> None:
    allp = common.identify_prompt({}, [])
    assert "vec" in allp and "tagged_union" in allp
    conly = common.identify_prompt({"abstractions": ["containers"]}, [])
    assert "vec" in conly and "tagged_union" not in conly
    eonly = common.identify_prompt({"abstractions": ["enums"]}, [])
    assert "tagged_union" in eonly and "-> vec" not in eonly


def _project(tmp_path):
    src = tmp_path / "src_crate"
    (src / "src").mkdir(parents=True)
    (src / "proctor.toml").write_text("[package]\nname='x'\n", encoding="utf-8")
    (src / "Cargo.toml").write_text("[package]\nname='x'\n", encoding="utf-8")
    (src / "src" / "lib.rs").write_text("// in\n", encoding="utf-8")
    return src, tmp_path / "out"


def test_containers_only_drops_tagged_union_and_skips_symbolic(
    tmp_path, monkeypatch
) -> None:
    """With abstractions=["containers"], a volunteered tagged_union is dropped and
    the tagged-union symbolic analyzer never runs (enums inactive)."""
    src, dst = _project(tmp_path)
    monkeypatch.setattr(
        claude,
        "identify_candidates",
        lambda *a, **k: Plan(
            accepted=[Candidate("tagged_union", "n.rs", "Node", "tu")]
        ),
    )
    called = {"symbolic": False}

    def fake_find(*a, **k):
        called["symbolic"] = True
        return [Candidate("tagged_union", "n.rs", "Node", "tu")]

    monkeypatch.setitem(common.SYMBOLIC_ANALYZERS, "enums", fake_find)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    done: list[str] = []
    monkeypatch.setattr(
        claude, "transform_candidate", lambda p, c, m, cfg: done.append(c.kind)
    )

    out = main.run_stage(
        {
            "inputs": {"rust_project": str(src)},
            "outputs": {"rust_project": str(dst)},
            "config": {
                "backend": "claude",
                "abstractions": ["containers"],
            },
        }
    )
    assert called["symbolic"] is False  # enums inactive -> analyzer skipped
    assert done == []  # tagged_union dropped -> nothing transformed
    assert out["status"] == "skipped"


def test_finder_searches_submodule_tools_first() -> None:
    # The per-family detection analyzers (detect_result_sentinels, etc.) live in
    # the submodule's own tools/, so _finder_bin MUST search it -- and first, so a
    # submodule tool shadows a same-named parent one. A single parent-only root
    # silently orphans every family detector (a real regression this guards).
    roots = [str(p) for p in common._TOOL_DIRS]
    assert len(roots) >= 2
    assert roots[0].replace("\\", "/").endswith("abstraction-recovery/tools")
    assert any(
        r.replace("\\", "/").endswith("/tools") and "abstraction-recovery" not in r
        for r in roots
    )


def test_every_transform_prompt_offers_a_decline() -> None:
    for kind in ("vec", "tagged_union", "result", "drop", "generic"):
        c = Candidate(kind=kind, file="a.rs", function="f", description="")
        assert "DECLINED: <one-line reason>" in common.agentic_transform_prompt(c)
    vec = Candidate(kind="vec", file="a.rs", function="f", description="")
    assert "DECLINED: <one-line reason>" in common.single_transform_prompt(vec, "x")


def test_decline_reason_reads_the_last_declined_line() -> None:
    assert common.decline_reason("Rewrote it.") is None
    assert common.decline_reason("`DECLINED: nodes escape`") == "nodes escape"
    assert common.decline_reason("**DECLINED:** x\nDECLINED: y") == "y"
    assert common.decline_reason("DECLINED:") == "declined"


def test_transform_prompts_allow_boundary_unsafe_and_batches() -> None:
    one = Candidate(kind="result", file="a.rs", function="f", description="")
    assert "UNSAFE ONLY AT THE API" in common.agentic_transform_prompt(one)
    assert "names several functions" not in common.agentic_transform_prompt(one)
    two = common.batch_candidate([one, Candidate("result", "a.rs", "g", "")])
    assert two.function == "f, g"
    assert "DECLINED: <function>:" in common.agentic_transform_prompt(two)
    single = common.single_transform_prompt(two, "x")
    assert single is not None and "names several functions" in single


def test_declined_members_reads_per_function_lines() -> None:
    reply = "ok\nDECLINED: `g`: no chain\nDECLINED: h: not a member"
    assert common.declined_members(reply, ["f", "g"]) == {"g": "no chain"}


def test_plan_from_json_reads_subsumed_by() -> None:
    plan = common.plan_from_json(
        '[{"file": "a.rs", "function": "ins", "kind": "result",'
        ' "decision": "decline", "subsumed_by": "heap_new"}]',
        [],
    )
    assert plan.declined[0].subsumed_by == "heap_new"


def test_contract_comes_from_the_manifest() -> None:
    exe = common.contract({"target_kind": "executable", "api_functions": []})
    assert "PROGRAM" in exe
    lib = common.contract(
        {"target_kind": "library", "api_functions": ["a_new", "a_free"]}
    )
    assert "`a_new`, `a_free`" in lib and "internal" in lib
    assert common.contract({}) == common.contract(None) == ""


def test_every_prompt_leads_with_the_contract() -> None:
    manifest = {"target_kind": "library", "api_functions": ["f"]}
    c = Candidate(kind="result", file="a.rs", function="f", description="")
    for prompt in (
        common.identify_prompt({}, [], manifest),
        common.agentic_transform_prompt(c, manifest),
        common.single_transform_prompt(c, "x", manifest),
    ):
        assert prompt is not None and prompt.startswith(
            "CONTRACT. This crate is a LIBRARY"
        )
    assert not common.agentic_transform_prompt(c).startswith("CONTRACT")


def test_family_rules_render() -> None:
    res = Candidate(kind="result", file="a.rs", function="f", description="")
    assert "`(|| { ... })()`" in common.agentic_transform_prompt(res)
    drop = Candidate(kind="drop", file="a.rs", function="f", description="")
    text = common.agentic_transform_prompt(drop)
    assert "NOT moved to `Box`" in text and "clear that node's link" in text
    vec = Candidate(kind="vec", file="a.rs", function="f", description="")
    assert "rewrite each one to iterate" in common.agentic_transform_prompt(vec)


def test_every_transform_keeps_unsafe_at_the_api() -> None:
    for kind in ("vec", "tagged_union", "result", "drop", "generic"):
        c = Candidate(kind=kind, file="a.rs", function="f", description="")
        assert "SAFE INSIDE, UNSAFE ONLY AT THE API" in common.agentic_transform_prompt(
            c
        )
    vec = Candidate(kind="vec", file="a.rs", function="f", description="")
    assert "SAFE INSIDE, UNSAFE ONLY AT THE API" in (
        common.single_transform_prompt(vec, "x") or ""
    )


def test_every_family_template_has_one_rules_slot() -> None:
    for m in common.REGISTRY:
        for template in (m.transform_agentic, m.transform_single):
            if template is not None:
                assert template.count(rules.SLOT) == 1, m.name


def test_rules_render_in_order_and_batch_rules_only_for_batches() -> None:
    one = rules.render(single=False, batch=False)
    assert one.index("SAFE INSIDE") < one.index("KEEP THE API, CHANGE THE INSIDE")
    assert one.index("KEEP THE API, CHANGE THE INSIDE") < one.index(
        "NO NEW MEMORY ERRORS"
    )
    assert one.index("NO NEW MEMORY ERRORS") < one.index("C VARIADIC CALLS")
    assert one.index("C VARIADIC CALLS") < one.index("Decline only if")
    assert "names several functions" not in one
    assert "names several functions" in rules.render(single=True, batch=True)
    assert "instead of the file" in rules.render(single=True, batch=False)


def test_plan_ranks_by_impact_and_an_exposed_type_still_recovers() -> None:
    prompt = common.identify_prompt({}, [])
    assert "HIGHEST IMPACT FIRST" in prompt
    assert "STRUCTURE FIRST" not in prompt
    # an exposed type is converted at the boundary, not a reason to decline
    assert "because a public function takes or returns the type" in prompt
    assert "C struct then stays" not in prompt  # module docstring stays out
    assert "the conversion cannot round-" in prompt


def test_a_new_rule_reaches_every_transform_prompt(monkeypatch) -> None:
    extra = rules.Rule(name="x", agentic="- Keep `{function}` short.\n")
    monkeypatch.setattr(rules, "RULES", (*rules.RULES, extra))
    for kind in ("vec", "tagged_union", "result", "drop", "generic"):
        c = Candidate(kind=kind, file="a.rs", function="f", description="")
        assert "- Keep `f` short." in common.agentic_transform_prompt(c)


def test_call_timeouts_come_from_config_or_the_backend_default() -> None:
    assert common.call_timeout({}, "identify", 300) == 300
    cfg = {"identify_timeout_s": 1800, "transform_timeout_s": 2400}
    assert common.call_timeout(cfg, "identify", 300) == 1800
    assert common.call_timeout(cfg, "transform", 900) == 2400
    assert common.call_timeout(cfg, "repair", 900) == 2400


def test_refine_prompt_says_the_crate_builds_and_keeps_the_rules() -> None:
    """An agentic refine gets its critique with the transform's rules and the
    crate's contract, not the build-repair prompt."""
    c = Candidate("vec", "src/arraylist.rs", "arraylist_new", "")
    manifest = {"target_kind": "library", "api_functions": ["arraylist_new"]}
    prompt = common.agentic_refine_prompt(
        c, "- `src/arraylist.rs` still has ...", manifest
    )
    assert "builds, but a check of the change" in prompt
    assert "not compiling" not in prompt
    assert "- `src/arraylist.rs` still has ..." in prompt
    assert "KEEP THE API" in prompt
    assert prompt.startswith(common.contract(manifest))
    assert "follow the rule" in prompt
    assert "{function}" not in prompt and "@@" not in prompt
    assert "DECLINED" not in prompt  # a refine's reply isn't read


def test_refine_prompt_sends_the_whole_critique() -> None:
    c = Candidate("vec", "src/a.rs", "f", "")
    critique = "- exported functions were removed\n" + "- a facade\n" * 500
    assert critique in common.agentic_refine_prompt(c, critique)


def test_allocator_and_comparator_calls_are_not_the_contract() -> None:
    """A configurable allocator or the comparator's call order isn't a reason
    to decline a container, in the plan or in the transform."""
    c = Candidate("vec", "src/a.rs", "f", "")
    assert "not a reason to decline" in common.agentic_transform_prompt(c)
    assert "comparator" in common.agentic_transform_prompt(c)
    assert "NOT part of the contract" in common.identify_prompt({}, [], {})
