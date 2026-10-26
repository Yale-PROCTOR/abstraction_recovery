"""run_stage: the fail-open contract + the quality-descent loop.

Covered:
- fail-open — a backend crash / max_turns, or a transform that won't validate,
  NEVER leaves partially-edited code behind: the stage drops its output dir and
  reports `skipped` (or `failure` under `on_give_up=fail`) so the orchestrator
  forwards the input crate; the success path keeps the output dir;
- quality descent (M3) — the gate is off by default (no refine); when on, it
  refines until clean, stops at `max_quality_iterations`, and reverts a refine
  that breaks the build to the last building version;
- quality panel (M2) — on success the symbolic panel is folded into the output
  `metrics` / `metadata`.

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
        facade_signal=5,
        per_file=[{"file": "src/lib.rs", "malloc_free": 5, "raw_ptr_fields": 0}],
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


def test_quality_panel_attached_on_success(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    _stub_ok_transform(monkeypatch)
    panel = quality.QualityReport(
        available=True,
        residual_unsafe=24,
        net_unsafe=-42,
        facade_signal=6,
        touched_files=["src/binary_heap.rs"],
    )
    monkeypatch.setattr(quality, "assess", lambda *a, **k: panel)
    out = main.run_stage(_envelope(src, dst))
    assert out["metrics"]["residual_unsafe"] == 24
    assert out["metadata"]["recovery_quality"]["facade_signal"] == 6
