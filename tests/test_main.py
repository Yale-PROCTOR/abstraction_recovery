"""run_stage: the fail-open contract + the quality-descent loop.

Covered:
- fail-open — a backend crash / max_turns, or a transform that won't validate,
  NEVER leaves partially-edited code behind: the stage drops its output dir and
  reports `skipped` (or `failure` under `on_give_up=fail`) so the orchestrator
  forwards the input crate; the success path keeps the output dir;
- one candidate at a time — a candidate that doesn't build after its repairs,
  or crashes the backend, is undone and the others are kept;
- candidate selection — families take turns, so one family can't take every
  slot;
- quality descent — the gate is off by default (no refine); when on, it
  refines until clean, stops at `max_quality_iterations`, and reverts a refine
  that breaks the build to the last building version;
- stage output — only stage facts (counts, applied / rejected candidates); no
  quality panel, since proctor measures every stage itself.

NOT covered (by design): all boundaries are stubbed — the backend module's
identify/transform/repair, `cargo build` (`main.validate`), and the quality
tool binaries (`quality.assess`). So no real CLI/LLM/cargo runs and no real
metric computation; prompt content is covered by the per-family tests."""

from pathlib import Path

import claude_abstraction_recovery as claude
import main


def _src(tmp: Path) -> Path:
    src = tmp / "src_crate"
    (src / "src").mkdir(parents=True)
    (src / "proctor.toml").write_text("[package]\nname = 'x'\n", encoding="utf-8")
    (src / "Cargo.toml").write_text("[package]\nname = 'x'\n", encoding="utf-8")
    (src / "src" / "lib.rs").write_text("// input\n", encoding="utf-8")
    return src


def _envelope(src: Path, dst: Path, cfg=None) -> dict:
    return {
        "inputs": {"rust_project": str(src)},
        "outputs": {"rust_project": str(dst)},
        "config": cfg or {},
    }


def _cand() -> "main.Candidate":
    return main.Candidate(kind="vec", file="a.rs", function="f", description="d")


def test_backend_crash_fails_open(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: [_cand()])

    def boom(*a, **k):
        raise claude.ClaudeError(
            "claude exited 1: Reached maximum number of turns (30)"
        )

    monkeypatch.setattr(claude, "transform_candidate", boom)

    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "skipped"  # not "failure"
    assert not dst.exists()  # no partial crate left behind
    assert "gave up" in out["metadata"]["reason"]


def test_validate_fail_fails_open(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: [_cand()])
    monkeypatch.setattr(claude, "transform_candidate", lambda *a, **k: None)
    monkeypatch.setattr(claude, "repair_candidate", lambda *a, **k: None)
    monkeypatch.setattr(main, "validate", lambda p: (False, "build failed"))

    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "skipped"
    assert not dst.exists()


def test_crash_with_on_give_up_fail_reports_failure_but_no_partial(
    tmp_path, monkeypatch
):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: [_cand()])

    def boom(*a, **k):
        raise claude.ClaudeError("boom")

    monkeypatch.setattr(claude, "transform_candidate", boom)

    out = main.run_stage(_envelope(src, dst, {"on_give_up": "fail"}))
    assert out["status"] == "failure"
    assert not dst.exists()  # still no broken crate handed downstream


def test_success_keeps_output(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: [_cand()])
    monkeypatch.setattr(claude, "transform_candidate", lambda *a, **k: None)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))

    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "success"
    assert dst.exists()
    assert out["outputs"]["rust_project"] == str(dst)


# --- quality-descent loop (M3) + panel attach (M2) ---------------------------

import quality  # noqa: E402


def _dirty() -> "quality.QualityReport":
    return quality.QualityReport(
        available=True,
        files=[
            quality.FileSignals(
                file="src/lib.rs", after={"malloc_free": 5}, newly_adopted=["Vec"]
            )
        ],
    )


def _clean() -> "quality.QualityReport":
    return quality.QualityReport(available=True)


def _seq(reports):
    it = iter(reports)

    def fake(src, dst, candidate_file=None, **kw):
        try:
            return next(it)
        except StopIteration:
            return reports[-1]

    return fake


def _stub_ok_transform(monkeypatch):
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: [_cand()])
    monkeypatch.setattr(claude, "transform_candidate", lambda *a, **k: None)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))


def test_quality_gate_off_by_default_no_refine(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    _stub_ok_transform(monkeypatch)
    monkeypatch.setattr(quality, "assess", lambda *a, **k: _dirty())
    calls = []
    monkeypatch.setattr(
        claude, "refine_candidate", lambda *a, **k: calls.append(1), raising=False
    )
    out = main.run_stage(_envelope(src, dst))  # no quality_gate
    assert out["status"] == "success"
    assert calls == []  # descent not triggered


def test_quality_gate_refines_then_stops_when_clean(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    _stub_ok_transform(monkeypatch)
    monkeypatch.setattr(quality, "assess", _seq([_dirty(), _clean(), _clean()]))
    calls = []
    monkeypatch.setattr(
        claude, "refine_candidate", lambda *a, **k: calls.append(1), raising=False
    )
    out = main.run_stage(_envelope(src, dst, {"quality_gate": True}))
    assert out["status"] == "success"
    assert len(calls) == 1  # refined once; next assess was clean
    applied = out["metadata"]["abstractions_applied"][0]
    assert applied["refines"] == 1
    [record] = applied["refine_log"]  # the critique that triggered it is kept
    assert record["outcome"] == "kept" and "malloc/free" in record["critique"]


def test_quality_gate_stops_at_max_iterations(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    _stub_ok_transform(monkeypatch)
    monkeypatch.setattr(quality, "assess", lambda *a, **k: _dirty())  # never clean
    calls = []
    monkeypatch.setattr(
        claude, "refine_candidate", lambda *a, **k: calls.append(1), raising=False
    )
    out = main.run_stage(
        _envelope(src, dst, {"quality_gate": True, "max_quality_iterations": 3})
    )
    assert out["status"] == "success"
    assert len(calls) == 3  # capped


def test_refine_build_break_reverts_to_last_building_version(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    cand = main.Candidate(kind="vec", file="src/lib.rs", function="f", description="d")
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: [cand])
    monkeypatch.setattr(claude, "transform_candidate", lambda *a, **k: None)
    monkeypatch.setattr(quality, "assess", lambda *a, **k: _dirty())

    # validate: True on the main-loop build (1), False right after refine (2),
    # True again on the final re-validate (3).
    n = {"i": 0}

    def fake_validate(p):
        n["i"] += 1
        return (n["i"] != 2, "" if n["i"] != 2 else "build failed")

    monkeypatch.setattr(main, "validate", fake_validate)

    def bad_refine(project, candidate, critique, config):
        (project / candidate.file).write_text("BROKEN\n", encoding="utf-8")

    monkeypatch.setattr(claude, "refine_candidate", bad_refine, raising=False)

    out = main.run_stage(_envelope(src, dst, {"quality_gate": True}))
    assert out["status"] == "success"
    # the build-breaking refine was reverted -> the last building version stands.
    assert (dst / "src" / "lib.rs").read_text(encoding="utf-8") == "// input\n"
    applied = out["metadata"]["abstractions_applied"][0]
    assert applied["refines"] == 0
    assert [r["outcome"] for r in applied["refine_log"]] == ["build_failed"]


def test_output_has_stage_facts_not_a_quality_panel(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    _stub_ok_transform(monkeypatch)
    out = main.run_stage(_envelope(src, dst))
    assert out["metrics"] == {"candidates": 1, "applied": 1, "rejected": 0}
    assert "recovery_quality" not in out["metadata"]
    assert out["metadata"]["abstractions_applied"] == [{"kind": "vec", "function": "f"}]


# --- one candidate at a time ---------------------------------------------------


def _two_candidates(monkeypatch, second_transform):
    """Two candidates: the first edits src/lib.rs and builds; the second is
    ``second_transform``. ``validate`` passes unless lib.rs says BROKEN."""
    a = main.Candidate(kind="vec", file="src/lib.rs", function="a", description="")
    b = main.Candidate(kind="vec", file="src/lib.rs", function="b", description="")
    monkeypatch.setattr(claude, "identify_candidates", lambda *x, **k: [a, b])

    def transform(project, cand, manifest, cfg):
        if cand.function == "a":
            (project / "src" / "lib.rs").write_text(
                "// a recovered\n", encoding="utf-8"
            )
        else:
            second_transform(project)

    monkeypatch.setattr(claude, "transform_candidate", transform)
    monkeypatch.setattr(claude, "repair_candidate", lambda *x, **k: None)

    def validate(project):
        text = (project / "src" / "lib.rs").read_text(encoding="utf-8")
        return ("BROKEN" not in text, "build failed")

    monkeypatch.setattr(main, "validate", validate)


def test_failing_candidate_is_undone_and_earlier_one_kept(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"

    def breaks(project):
        (project / "src" / "lib.rs").write_text("BROKEN\n", encoding="utf-8")
        (project / "src" / "extra.rs").write_text("// stray\n", encoding="utf-8")

    _two_candidates(monkeypatch, breaks)
    out = main.run_stage(_envelope(src, dst, {"max_candidates": 2}))
    assert out["status"] == "success"
    assert (dst / "src" / "lib.rs").read_text(encoding="utf-8") == "// a recovered\n"
    assert not (dst / "src" / "extra.rs").exists()  # the whole candidate is undone
    assert out["metrics"] == {"candidates": 2, "applied": 1, "rejected": 1}
    assert out["metadata"]["abstractions_rejected"][0]["function"] == "b"


def test_backend_crash_in_one_candidate_keeps_the_others(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"

    def crashes(project):
        (project / "src" / "lib.rs").write_text("half-edited\n", encoding="utf-8")
        raise main.BackendError("max_turns")

    _two_candidates(monkeypatch, crashes)
    out = main.run_stage(_envelope(src, dst, {"max_candidates": 2}))
    assert out["status"] == "success"
    assert (dst / "src" / "lib.rs").read_text(encoding="utf-8") == "// a recovered\n"
    assert "max_turns" in out["metadata"]["abstractions_rejected"][0]["reason"]


def test_quality_baseline_is_the_crate_before_each_candidate(tmp_path, monkeypatch):
    # Otherwise a later candidate's critique calls the earlier ones' edits
    # wandering and asks the backend to undo them.
    src, dst = _src(tmp_path), tmp_path / "out"

    def second(project):
        (project / "src" / "b.rs").write_text("// b recovered\n", encoding="utf-8")

    _two_candidates(monkeypatch, second)
    baselines = []

    def assess(before, after, candidate_file=None, **kw):
        baselines.append((before / "src" / "lib.rs").read_text(encoding="utf-8"))
        return _clean()

    monkeypatch.setattr(quality, "assess", assess)
    out = main.run_stage(
        _envelope(src, dst, {"max_candidates": 2, "quality_gate": True})
    )
    assert out["metrics"]["applied"] == 2
    assert baselines == ["// input\n", "// a recovered\n"]


def test_all_candidates_rejected_falls_back_to_input(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: [_cand()])
    monkeypatch.setattr(claude, "transform_candidate", lambda *a, **k: None)
    monkeypatch.setattr(claude, "repair_candidate", lambda *a, **k: None)
    monkeypatch.setattr(main, "validate", lambda p: (False, "build failed: E0308"))
    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "skipped" and not dst.exists()
    assert "E0308" in out["metadata"]["reason"]
    assert out["metrics"]["rejected"] == 1


def test_snapshot_restore_keeps_target_dir(tmp_path):
    crate = _src(tmp_path)
    (crate / "target").mkdir()
    (crate / "target" / "cache").write_text("built", encoding="utf-8")
    with main._Snapshot(crate) as snap:
        (crate / "src" / "lib.rs").write_text("changed", encoding="utf-8")
        (crate / "new.rs").write_text("new", encoding="utf-8")
        snap.restore()
    assert (crate / "src" / "lib.rs").read_text(encoding="utf-8") == "// input\n"
    assert not (crate / "new.rs").exists()
    assert (crate / "target" / "cache").read_text(encoding="utf-8") == "built"


# --- candidate selection -------------------------------------------------------


def test_families_take_turns(tmp_path):
    from common import REGISTRY

    def c(kind, fn):
        return main.Candidate(kind=kind, file=f"{fn}.rs", function=fn, description="")

    symbolic = [
        c("result", "r1"),
        c("result", "r2"),
        c("result", "r3"),
        c("drop", "d1"),
        c("drop", "d2"),
        c("generic", "g1"),
    ]
    picked = main._select_candidates([], symbolic, list(REGISTRY), 3, False)
    assert [x.function for x in picked] == ["r1", "d1", "g1"]
    picked = main._select_candidates([], symbolic, list(REGISTRY), 5, False)
    assert [x.function for x in picked] == ["r1", "d1", "g1", "r2", "d2"]


def test_selection_dedups_and_orders_sources_within_a_turn(tmp_path):
    from common import REGISTRY

    vec = main.Candidate(kind="vec", file="a.rs", function="f", description="llm")
    tu = main.Candidate(
        kind="tagged_union", file="n.rs", function="Node", description=""
    )
    dup = main.Candidate(
        kind="tagged_union", file="n.rs", function="Node", description="llm"
    )
    llm, sym = [vec, dup], [tu]
    assert main._select_candidates(llm, sym, list(REGISTRY), 1, False) == [vec]
    assert main._select_candidates(llm, sym, list(REGISTRY), 1, True) == [tu]
    both = main._select_candidates(llm, sym, list(REGISTRY), 5, False)
    assert both == [vec, tu]  # the duplicate keeps the analyzer's version
