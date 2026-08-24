"""Fail-open contract for run_stage: a backend crash / max_turns, or a
transform that won't validate, must NEVER leave partially-edited code behind —
the stage drops its output dir and reports skipped so the orchestrator forwards
the input crate. The backend's identify/transform/repair and `cargo build` are
stubbed (run_stage dispatches to the backend module, so we patch it there)."""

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
