"""Modular abstraction registry: `config.abstractions` picks which families to
look for. The identify prompt, the kept candidate kinds, and the symbolic
analyzers all narrow to the active families; kind maps derive from the registry.
"""

from __future__ import annotations

import claude_abstraction_recovery as claude
import common
import main
from common import Candidate


def test_registry_default_is_all() -> None:
    assert [m.name for m in common.active_modules({})] == ["containers", "enums"]


def test_select_narrows_and_fails_safe() -> None:
    assert [
        m.name for m in common.active_modules({"abstractions": ["containers"]})
    ] == ["containers"]
    # unknown names -> fail-safe to all (never an empty scan)
    assert [m.name for m in common.active_modules({"abstractions": ["nope"]})] == [
        "containers",
        "enums",
    ]


def test_kind_maps_derived_from_registry() -> None:
    assert common.KIND_TARGET["vec"] == "Vec"
    assert common.KIND_TARGET["tagged_union"] == "enum"
    assert common.WHOLE_CRATE_KINDS == frozenset({"tagged_union"})


def test_identify_prompt_narrows_to_active_families() -> None:
    allp = common.identify_prompt({}, 1)
    assert "vec" in allp and "tagged_union" in allp
    conly = common.identify_prompt({"abstractions": ["containers"]}, 1)
    assert "vec" in conly and "tagged_union" not in conly
    eonly = common.identify_prompt({"abstractions": ["enums"]}, 1)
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
        lambda *a, **k: [Candidate("tagged_union", "n.rs", "Node", "tu")],
    )
    called = {"symbolic": False}

    def fake_find(*a, **k):
        called["symbolic"] = True
        return [Candidate("tagged_union", "n.rs", "Node", "tu")]

    monkeypatch.setattr(main, "find_tagged_unions", fake_find)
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
                "max_candidates": 1,
            },
        }
    )
    assert called["symbolic"] is False  # enums inactive -> analyzer skipped
    assert done == []  # tagged_union dropped -> nothing transformed
    assert out["status"] == "skipped"
