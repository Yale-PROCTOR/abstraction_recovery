"""quality.assess / QualityReport: the critique the refine loop sends to the LLM.

The three tools (diff_metrics, facade_signals, measure_unsafety) are stubbed
at ``quality._json_tool``, so these tests cover how their output is combined
and when a refine is triggered, not the tools themselves (each has its own
cargo tests)."""

from pathlib import Path
from typing import Any

import quality


def _signals(**after: int) -> dict[str, Any]:
    return {
        "raw_ptr_fields": 0,
        "malloc_free": 0,
        "unsafe_outside_boundary": 0,
        **after,
    }


def _stub(monkeypatch, *, diff=None, files=None, unsafe=(10, 4)):
    """diff_metrics -> ``diff``; facade_signals -> ``files``; measure_unsafety ->
    ``unsafe`` = (score in the input crate, score in the recovered crate)."""

    def fake(name, args, timeout_s=300):
        if name == "diff_metrics":
            return diff
        if name == "facade_signals":
            return None if files is None else {"files": files}
        if name == "measure_unsafety":
            return {"unsafe_score": unsafe[1] if "/dst/" in args[1] else unsafe[0]}
        raise AssertionError(name)

    monkeypatch.setattr(quality, "_json_tool", fake)


def _crates(tmp_path: Path, *rels: str) -> tuple[Path, Path]:
    src, dst = tmp_path / "src", tmp_path / "dst"
    for root in (src, dst):
        for rel in rels:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text("", encoding="utf-8")
    return src, dst


def test_facade_triggers_a_refine_and_is_explained(tmp_path, monkeypatch):
    src, dst = _crates(tmp_path, "src/heap.rs")
    _stub(
        monkeypatch,
        diff={"touched_files": ["src/heap.rs"], "abi": {}},
        files={
            "src/heap.rs": {
                "before": _signals(raw_ptr_fields=3, malloc_free=4),
                "after": _signals(raw_ptr_fields=1, malloc_free=2),
                "newly_adopted": ["BinaryHeap"],
            }
        },
    )
    r = quality.assess(src, dst, "src/heap.rs")
    assert r.available and r.needs_repair()
    assert (r.residual_unsafe, r.net_unsafe) == (4, -6)
    text = r.render_critique()
    assert "now uses BinaryHeap" in text and "1 raw-pointer" in text
    assert "Residual `unsafe` in the touched file(s) is 4 (-6 vs the input)" in text


def test_clean_recovery_needs_no_refine(tmp_path, monkeypatch):
    src, dst = _crates(tmp_path, "src/heap.rs")
    _stub(
        monkeypatch,
        diff={"touched_files": ["src/heap.rs"], "abi": {}},
        files={
            "src/heap.rs": {
                "before": _signals(raw_ptr_fields=3),
                "after": _signals(
                    into_from_raw=5
                ),  # Box::into_raw at the boundary is fine
                "newly_adopted": ["Vec"],
            }
        },
    )
    r = quality.assess(src, dst, "src/heap.rs")
    assert not r.needs_repair() and r.render_critique() == ""
    assert r.needs_repair(residual_threshold=3)  # an explicit threshold still applies


def test_added_allocation_triggers_a_refine_and_mentions_new_unsafe(
    tmp_path, monkeypatch
):
    src, dst = _crates(tmp_path, "src/a.rs")
    _stub(
        monkeypatch,
        diff={"touched_files": ["src/a.rs"], "abi": {}},
        files={
            "src/a.rs": {
                "before": _signals(malloc_free=1),
                "after": _signals(malloc_free=2, unsafe_outside_boundary=3),
                "newly_adopted": [],
            }
        },
    )
    r = quality.assess(src, dst, "src/a.rs")
    assert r.needs_repair()
    text = r.render_critique()
    assert "more malloc/free than before (1 -> 2)" in text
    assert "3 more `unsafe`" in text


def test_abi_breaks_and_wandering_are_critiqued(tmp_path, monkeypatch):
    src, dst = _crates(tmp_path, "src/a.rs", "src/b.rs")
    _stub(
        monkeypatch,
        diff={
            "touched_files": ["src/a.rs", "src/b.rs"],
            "abi": {
                "removed": ["old_fn"],
                "changed": [{"name": "scale"}],
                "types_changed": [
                    {"name": "Point", "kind": "layout", "by_value": True},
                    # behind a pointer: the stage can't tell if C reads it
                    {"name": "Handle", "kind": "layout", "by_value": False},
                    {"name": "u32 -> Status", "kind": "int_to_enum", "by_value": True},
                ],
            },
        },
        files={
            rel: {"before": _signals(), "after": _signals(), "newly_adopted": []}
            for rel in ("src/a.rs", "src/b.rs")
        },
    )
    r = quality.assess(src, dst, "src/a.rs")
    assert r.abi_layouts == ["Point"] and r.wandering_files == ["src/b.rs"]
    text = r.render_critique()
    for expected in ("old_fn", "scale", "Point", "src/b.rs"):
        assert expected in text


def test_missing_tool_is_fail_open(tmp_path, monkeypatch):
    src, dst = _crates(tmp_path, "src/a.rs")
    _stub(monkeypatch, diff=None)
    r = quality.assess(src, dst, "src/a.rs")
    assert not r.available and not r.needs_repair() and r.render_critique() == ""
    _stub(monkeypatch, diff={"touched_files": ["src/a.rs"], "abi": {}}, files=None)
    assert not quality.assess(src, dst, "src/a.rs").available


def test_new_internal_unsafe_alone_does_not_trigger(tmp_path, monkeypatch):
    # e.g. `Box::from_raw` in a recovered `impl Drop`: needed, not avoidable
    src, dst = _crates(tmp_path, "src/slist.rs")
    _stub(
        monkeypatch,
        diff={"touched_files": ["src/slist.rs"], "abi": {}},
        files={
            "src/slist.rs": {
                "before": _signals(unsafe_outside_boundary=1),
                "after": _signals(unsafe_outside_boundary=2),
                "newly_adopted": [],
            }
        },
    )
    r = quality.assess(src, dst, "src/slist.rs")
    assert r.files[0].added_unsafe == 1 and not r.needs_repair()
