"""run_stage: the fail-open contract + the quality-descent loop.

Covered:
- fail-open — a backend crash / max_turns, or a transform that won't validate,
  NEVER leaves partially-edited code behind: the stage drops its output dir and
  reports `skipped` (or `failure` under `on_give_up=fail`) so the orchestrator
  forwards the input crate; the success path keeps the output dir;
- one candidate at a time — a candidate that doesn't build after its repairs,
  or crashes the backend, is undone and the others are kept;
- the plan — analyzer candidates reach identify as hints; accepted
  candidates are transformed in the plan's order, declined ones never; the
  plan is recorded in the stage metadata;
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

import pytest

import claude_abstraction_recovery as claude
import main
from abstractions.base import Plan


_real_present = main._present


@pytest.fixture(autouse=True)
def _names_present(monkeypatch):
    """The fixture crate doesn't mention the stub candidates' names, which would
    make every candidate moot; the moot check has its own tests."""
    monkeypatch.setattr(main, "_present", lambda crate, name: True)


def _touch(project, *a, **k) -> str:
    """A stub transform that edits the crate (an unchanged crate is a decline)."""
    lib = project / "src" / "lib.rs"
    lib.write_text(lib.read_text(encoding="utf-8") + "// recovered\n", encoding="utf-8")
    return ""


def _recorder(done, attr="function"):
    """A stub transform that edits the crate and records each candidate."""

    def transform(project, cand, manifest, cfg):
        done.append(getattr(cand, attr))
        return _touch(project)

    return transform


def _plan(*cands):
    """A stubbed identify reply that accepts ``cands`` in order."""
    return lambda *a, **k: Plan(accepted=list(cands))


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
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))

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
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))
    monkeypatch.setattr(claude, "transform_candidate", _touch)
    monkeypatch.setattr(claude, "repair_candidate", lambda *a, **k: None)
    monkeypatch.setattr(main, "validate", lambda p: (False, "build failed"))

    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "skipped"
    assert not dst.exists()


def test_crash_with_on_give_up_fail_reports_failure_but_no_partial(
    tmp_path, monkeypatch
):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))

    def boom(*a, **k):
        raise claude.ClaudeError("boom")

    monkeypatch.setattr(claude, "transform_candidate", boom)

    out = main.run_stage(_envelope(src, dst, {"on_give_up": "fail"}))
    assert out["status"] == "failure"
    assert not dst.exists()  # still no broken crate handed downstream


def test_success_keeps_output(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))
    monkeypatch.setattr(claude, "transform_candidate", _touch)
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

    def fake(src, dst, **kw):
        try:
            return next(it)
        except StopIteration:
            return reports[-1]

    return fake


def _stub_ok_transform(monkeypatch):
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))
    monkeypatch.setattr(claude, "transform_candidate", _touch)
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
    monkeypatch.setattr(claude, "identify_candidates", _plan(cand))
    monkeypatch.setattr(claude, "transform_candidate", _touch)
    monkeypatch.setattr(quality, "assess", lambda *a, **k: _dirty())

    # validate: True on the main-loop build (1), False right after refine (2),
    # True again on the final re-validate (3).
    n = {"i": 0}

    def fake_validate(p):
        n["i"] += 1
        return (n["i"] != 2, "" if n["i"] != 2 else "build failed")

    monkeypatch.setattr(main, "validate", fake_validate)

    def bad_refine(project, candidate, critique, config, *a):
        (project / candidate.file).write_text("BROKEN\n", encoding="utf-8")

    monkeypatch.setattr(claude, "refine_candidate", bad_refine, raising=False)

    out = main.run_stage(_envelope(src, dst, {"quality_gate": True}))
    assert out["status"] == "success"
    # the build-breaking refine was reverted -> the last building version stands.
    assert (dst / "src" / "lib.rs").read_text(encoding="utf-8") == (
        "// input\n// recovered\n"
    )
    applied = out["metadata"]["abstractions_applied"][0]
    assert applied["refines"] == 0
    assert [r["outcome"] for r in applied["refine_log"]] == ["build_failed"]


def test_output_has_stage_facts_not_a_quality_panel(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    _stub_ok_transform(monkeypatch)
    out = main.run_stage(_envelope(src, dst))
    assert out["metrics"] == {
        "candidates": 1,
        "applied": 1,
        "rejected": 0,
        "declined": 0,
    }
    assert "recovery_quality" not in out["metadata"]
    assert out["metadata"]["abstractions_applied"] == [{"kind": "vec", "function": "f"}]


# --- one candidate at a time ---------------------------------------------------


def _two_candidates(monkeypatch, second_transform):
    """Two candidates: the first edits src/lib.rs and builds; the second is
    ``second_transform``. ``validate`` passes unless lib.rs says BROKEN."""
    a = main.Candidate(kind="vec", file="src/lib.rs", function="a", description="")
    b = main.Candidate(kind="vec", file="src/lib.rs", function="b", description="")
    monkeypatch.setattr(claude, "identify_candidates", _plan(a, b))

    def transform(project, cand, manifest, cfg):
        if cand.function == "a":
            (project / "src" / "lib.rs").write_text(
                "// a recovered\n", encoding="utf-8"
            )
        else:
            second_transform(project)
        return ""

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
    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "success"
    assert (dst / "src" / "lib.rs").read_text(encoding="utf-8") == "// a recovered\n"
    assert not (dst / "src" / "extra.rs").exists()  # the whole candidate is undone
    assert out["metrics"] == {
        "candidates": 2,
        "applied": 1,
        "rejected": 1,
        "declined": 0,
    }
    assert out["metadata"]["abstractions_rejected"][0]["function"] == "b"


def test_backend_crash_in_one_candidate_keeps_the_others(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"

    def crashes(project):
        (project / "src" / "lib.rs").write_text("half-edited\n", encoding="utf-8")
        raise main.BackendError("max_turns")

    _two_candidates(monkeypatch, crashes)
    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "success"
    assert (dst / "src" / "lib.rs").read_text(encoding="utf-8") == "// a recovered\n"
    assert "max_turns" in out["metadata"]["abstractions_rejected"][0]["reason"]


def test_quality_baseline_is_the_crate_before_each_candidate(tmp_path, monkeypatch):
    # Otherwise a later candidate is judged on the earlier ones' edits too.
    src, dst = _src(tmp_path), tmp_path / "out"

    def second(project):
        (project / "src" / "b.rs").write_text("// b recovered\n", encoding="utf-8")

    _two_candidates(monkeypatch, second)
    baselines = []

    def assess(before, after, **kw):
        baselines.append((before / "src" / "lib.rs").read_text(encoding="utf-8"))
        return _clean()

    monkeypatch.setattr(quality, "assess", assess)
    out = main.run_stage(_envelope(src, dst, {"quality_gate": True}))
    assert out["metrics"]["applied"] == 2
    assert baselines == ["// input\n", "// a recovered\n"]


def test_all_candidates_rejected_falls_back_to_input(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))
    monkeypatch.setattr(claude, "transform_candidate", _touch)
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


# --- the plan -------------------------------------------------------------------


def test_analyzer_hints_reach_identify_and_plan_order_is_transform_order(
    tmp_path, monkeypatch
):
    import common

    src, dst = _src(tmp_path), tmp_path / "out"
    hint = main.Candidate("result", "a.rs", "f_err", "status", source="analyzer")
    monkeypatch.setitem(common.SYMBOLIC_ANALYZERS, "result", lambda *a, **k: [hint])
    for fam in ("enums", "raii", "generics"):
        monkeypatch.setitem(common.SYMBOLIC_ANALYZERS, fam, lambda *a, **k: [])
    seen = {}
    vec = main.Candidate("vec", "a.rs", "s_new", "structure", reason="owns it")
    moot = main.Candidate("result", "a.rs", "f_err", "status", "analyzer", "moot")
    other = main.Candidate("drop", "a.rs", "s_free", "", source="analyzer")

    def identify(project, manifest, config, hints):
        seen["hints"] = hints
        return Plan(accepted=[vec], declined=[moot], unaddressed=[other])

    monkeypatch.setattr(claude, "identify_candidates", identify)
    done = []
    monkeypatch.setattr(claude, "transform_candidate", _recorder(done))
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))

    out = main.run_stage(_envelope(src, dst))
    assert seen["hints"] == [hint]
    assert done == ["s_new"]  # the declined hint is never transformed
    assert out["metadata"]["plan"] == [
        {
            "kind": "vec",
            "file": "a.rs",
            "function": "s_new",
            "source": "llm",
            "decision": "accept",
            "reason": "owns it",
        },
        {
            "kind": "result",
            "file": "a.rs",
            "function": "f_err",
            "source": "analyzer",
            "decision": "decline",
            "reason": "moot",
        },
        {
            "kind": "drop",
            "file": "a.rs",
            "function": "s_free",
            "source": "analyzer",
            "decision": "not addressed",
            "reason": "",
        },
    ]


def test_every_accepted_candidate_runs_in_plan_order(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    cands = [main.Candidate("drop", "a.rs", f"f{i}", "") for i in range(6)]
    monkeypatch.setattr(claude, "identify_candidates", _plan(*cands))
    done = []
    monkeypatch.setattr(claude, "transform_candidate", _recorder(done))
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    out = main.run_stage(_envelope(src, dst))
    assert done == [f"f{i}" for i in range(6)]  # no cap
    assert out["metrics"]["applied"] == 6


def test_plan_with_nothing_accepted_skips_and_keeps_the_plan(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    declined = main.Candidate("vec", "a.rs", "l_new", "", reason="hands out nodes")
    monkeypatch.setattr(
        claude, "identify_candidates", lambda *a, **k: Plan(declined=[declined])
    )
    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "skipped"
    assert out["metadata"]["plan"][0]["decision"] == "decline"
    assert out["metadata"]["plan"][0]["reason"] == "hands out nodes"


# --- declines, no-ops and moot candidates -------------------------------------


def test_declined_reply_is_undone_and_recorded(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))

    def declines(project, *a, **k):
        _touch(project)  # a stray edit, undone with the decline
        return "Looked at it.\n`DECLINED: callers hold pointers to the nodes`"

    monkeypatch.setattr(claude, "transform_candidate", declines)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "skipped" and not dst.exists()
    assert out["metadata"]["abstractions_declined"] == [
        {"kind": "vec", "function": "f", "reason": "callers hold pointers to the nodes"}
    ]
    assert "every candidate was declined" in out["metadata"]["reason"]


def test_transform_that_changes_nothing_is_declined_not_applied(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    a = main.Candidate("vec", "src/lib.rs", "a", "")
    b = main.Candidate("result", "src/lib.rs", "b", "")
    monkeypatch.setattr(claude, "identify_candidates", _plan(a, b))

    def transform(project, cand, manifest, cfg):
        if cand.function == "a":
            (project / "Cargo.lock").write_text("# build output\n", encoding="utf-8")
            return ""  # only Cargo.lock changed: no real edit
        return _touch(project)

    monkeypatch.setattr(claude, "transform_candidate", transform)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "success"
    assert out["metadata"]["abstractions_applied"] == [
        {"kind": "result", "function": "b"}
    ]
    assert out["metadata"]["abstractions_declined"] == [
        {"kind": "vec", "function": "a", "reason": "the transform changed nothing"}
    ]


def test_candidate_whose_target_is_gone_is_skipped_without_a_call(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(main, "_present", _real_present)
    src, dst = _src(tmp_path), tmp_path / "out"
    (src / "src" / "lib.rs").write_text("fn heap_new() {}\n", encoding="utf-8")
    gone = main.Candidate("result", "src/lib.rs", "heap_insert", "")
    kept = main.Candidate("vec", "src/lib.rs", "heap_new", "")
    monkeypatch.setattr(claude, "identify_candidates", _plan(kept, gone))
    done: list[str] = []
    monkeypatch.setattr(claude, "transform_candidate", _recorder(done))
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    out = main.run_stage(_envelope(src, dst))
    assert done == ["heap_new"]
    assert out["metadata"]["abstractions_declined"] == [
        {
            "kind": "result",
            "function": "heap_insert",
            "reason": "moot: no longer in the crate",
        }
    ]


def test_present_matches_whole_identifiers_outside_target(tmp_path):
    crate = _src(tmp_path)
    (crate / "src" / "lib.rs").write_text("fn heap_insert_all() {}\n", encoding="utf-8")
    (crate / "target").mkdir()
    (crate / "target" / "gen.rs").write_text("fn heap_insert() {}\n", encoding="utf-8")
    assert not _real_present(crate, "heap_insert")
    assert _real_present(crate, "heap_insert_all")
    assert _real_present(crate, "list_node_{int,double}")  # not an identifier: try it


# --- budget ---------------------------------------------------------------------


def test_cost_budget_stops_before_a_candidate_that_would_not_fit(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    cands = [main.Candidate("drop", "a.rs", f"f{i}", "") for i in range(4)]
    monkeypatch.setattr(claude, "identify_candidates", _plan(*cands))
    spent = {"usd": 0.0}
    monkeypatch.setattr(claude, "tail", lambda: {"usage": {"cost_usd": spent["usd"]}})

    def transform(project, cand, manifest, cfg):
        spent["usd"] += 1.0  # each candidate costs $1
        return _touch(project)

    monkeypatch.setattr(claude, "transform_candidate", transform)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    out = main.run_stage(_envelope(src, dst, {"max_usd": 2.5}))
    # f0 ($1), f1 ($2); a third would reach $3 > $2.50
    assert [a["function"] for a in out["metadata"]["abstractions_applied"]] == [
        "f0",
        "f1",
    ]
    assert [c["function"] for c in out["metadata"]["abstractions_not_attempted"]] == [
        "f2",
        "f3",
    ]
    assert out["metadata"]["budget_stop"].startswith("cost budget")


def test_time_budget_defaults_to_the_stage_timeout_less_a_margin(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))
    calls: list[str] = []
    monkeypatch.setattr(claude, "transform_candidate", _recorder(calls))
    env = _envelope(src, dst)
    env["framework"] = {"timeout_s": main._TIME_MARGIN_S}  # leaves no time
    out = main.run_stage(env)
    assert calls == [] and out["status"] == "skipped"
    assert out["metadata"]["budget_stop"].startswith("time budget")
    assert "time budget" in out["metadata"]["reason"]


def test_budget_config_overrides_the_framework_budget():
    env = {"config": {"max_usd": 3}, "framework": {"budget": {"max_usd": 9}}}
    budget = main._Budget.from_envelope(env, claude)
    assert budget.max_usd == 3.0 and budget.max_s is None
    env = {"config": {}, "framework": {"budget": {"max_usd": 9}, "timeout_s": 3600}}
    budget = main._Budget.from_envelope(env, claude)
    assert budget.max_usd == 9.0 and budget.max_s == 3600 - main._TIME_MARGIN_S
    assert main._Budget.from_envelope({"config": {}}, claude).stop_reason() is None


# --- checkpoints ----------------------------------------------------------------


def test_each_applied_candidate_leaves_a_checkpoint(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    art = tmp_path / "artifacts"
    a = main.Candidate("vec", "src/lib.rs", "s_new", "")
    b = main.Candidate("result", "src/lib.rs", "f::err", "")
    c = main.Candidate("drop", "src/lib.rs", "s_free", "")
    monkeypatch.setattr(claude, "identify_candidates", _plan(a, b, c))

    def transform(project, cand, manifest, cfg):
        if cand.function == "f::err":
            return "DECLINED: moot"  # no checkpoint for a decline
        (project / "target").mkdir(exist_ok=True)
        return _touch(project)

    monkeypatch.setattr(claude, "transform_candidate", transform)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    env = _envelope(src, dst)
    env["outputs"]["artifacts_dir"] = str(art)
    out = main.run_stage(env)
    cps = out["metadata"]["checkpoints"]
    assert [(c["index"], c["path"]) for c in cps] == [
        (1, "checkpoints/01-vec-s_new"),
        (2, "checkpoints/02-drop-s_free"),
    ]
    first = (art / cps[0]["path"] / "src" / "lib.rs").read_text(encoding="utf-8")
    assert first == "// input\n// recovered\n"
    last = (art / cps[1]["path"] / "src" / "lib.rs").read_text(encoding="utf-8")
    assert last == (dst / "src" / "lib.rs").read_text(encoding="utf-8")
    assert not (art / cps[0]["path"] / "target").exists()


def test_no_artifacts_dir_means_no_checkpoints(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    _stub_ok_transform(monkeypatch)
    out = main.run_stage(_envelope(src, dst))
    assert out["metadata"]["checkpoints"] == []


# --- batching and revival -----------------------------------------------------


def test_same_file_result_candidates_share_one_transform(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    r = [main.Candidate("result", "a.rs", f"f{i}", "") for i in range(3)]
    other = main.Candidate("result", "b.rs", "g", "")
    monkeypatch.setattr(claude, "identify_candidates", _plan(*r, other, r[0]))
    done: list[str] = []
    monkeypatch.setattr(claude, "transform_candidate", _recorder(done))
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    out = main.run_stage(_envelope(src, dst, {"batch_size": 2}))
    # a batch of two, the rest of a.rs, b.rs alone, and a.rs again
    assert done == ["f0, f1", "f2", "g", "f0"]
    assert [a["function"] for a in out["metadata"]["abstractions_applied"]] == [
        "f0",
        "f1",
        "f2",
        "g",
        "f0",
    ]


def test_batch_member_declines_are_recorded_and_the_rest_applied(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    r = [main.Candidate("result", "a.rs", f"f{i}", "") for i in range(3)]
    monkeypatch.setattr(claude, "identify_candidates", _plan(*r))

    def transform(project, cand, manifest, cfg):
        _touch(project)
        return "Done.\nDECLINED: `f1`: single check, nothing to collapse"

    monkeypatch.setattr(claude, "transform_candidate", transform)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    out = main.run_stage(_envelope(src, dst))
    meta = out["metadata"]
    assert [a["function"] for a in meta["abstractions_applied"]] == ["f0", "f2"]
    assert meta["abstractions_declined"] == [
        {
            "kind": "result",
            "function": "f1",
            "reason": "single check, nothing to collapse",
        }
    ]


def _subsumed(fn: str, by: str) -> "main.Candidate":
    return main.Candidate("result", "a.rs", fn, "", subsumed_by=by)


def test_failed_candidate_revives_what_it_subsumed(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    heap = main.Candidate("binaryheap", "a.rs", "heap_new", "")
    later = main.Candidate("drop", "a.rs", "other_free", "")
    plan = Plan(
        accepted=[heap, later],
        declined=[_subsumed("heap_insert", "heap_new"), _subsumed("x", "elsewhere")],
    )
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: plan)
    done: list[str] = []

    def transform(project, cand, manifest, cfg):
        done.append(cand.function)
        if cand.function == "heap_new":
            return "DECLINED: comparator"
        return _touch(project)

    monkeypatch.setattr(claude, "transform_candidate", transform)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    out = main.run_stage(_envelope(src, dst))
    assert done == ["heap_new", "heap_insert", "other_free"]
    assert out["metadata"]["abstractions_revived"] == [
        {"kind": "result", "function": "heap_insert"}
    ]


def test_applied_candidate_keeps_its_subsumed_ones_declined(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    heap = main.Candidate("binaryheap", "a.rs", "heap_new", "")
    plan = Plan(accepted=[heap], declined=[_subsumed("heap_insert", "heap_new")])
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: plan)
    done: list[str] = []
    monkeypatch.setattr(claude, "transform_candidate", _recorder(done))
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))
    out = main.run_stage(_envelope(src, dst))
    assert done == ["heap_new"]
    assert out["metadata"]["abstractions_revived"] == []


def test_rejected_candidate_revives_what_it_subsumed(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    heap = main.Candidate("binaryheap", "a.rs", "heap_new", "")
    plan = Plan(accepted=[heap], declined=[_subsumed("heap_insert", "heap_new")])
    monkeypatch.setattr(claude, "identify_candidates", lambda *a, **k: plan)
    done: list[str] = []
    monkeypatch.setattr(claude, "transform_candidate", _recorder(done))
    monkeypatch.setattr(claude, "repair_candidate", lambda *a, **k: None)
    builds = iter([False] * 4 + [True] * 10)  # heap_new never builds
    monkeypatch.setattr(main, "validate", lambda p: (next(builds), "error"))
    out = main.run_stage(_envelope(src, dst))
    assert done == ["heap_new", "heap_insert"]
    assert [a["function"] for a in out["metadata"]["abstractions_applied"]] == [
        "heap_insert"
    ]


def test_test_files_a_step_adds_are_removed(tmp_path):
    """Files a backend adds under tests/, benches/ or examples/ are deleted, with
    any directory that leaves empty; files the input crate already had stay."""
    src, crate = tmp_path / "src", tmp_path / "crate"
    for root in (src, crate):
        (root / "tests").mkdir(parents=True)
        (root / "tests" / "kept.rs").write_text("// from the input\n")
    (crate / "tests" / "added.rs").write_text("// added\n")
    (crate / "examples" / "demo").mkdir(parents=True)
    (crate / "examples" / "demo" / "main.rs").write_text("// added\n")
    (crate / "src").mkdir()
    (crate / "src" / "lib.rs").write_text("// the crate\n")

    removed = main._drop_added_tests(src, crate)

    assert removed == ["examples/demo/main.rs", "tests/added.rs"]
    assert (crate / "tests" / "kept.rs").exists()
    assert not (crate / "examples").exists()
    assert (crate / "src" / "lib.rs").exists()


def test_a_step_that_only_adds_a_test_file_changed_nothing(tmp_path, monkeypatch):
    """Added test files are dropped before the "did it change anything" check,
    so a transform that only writes a test is a decline, not a recovery."""
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))

    def add_test(project, *a, **k):
        (project / "tests").mkdir()
        (project / "tests" / "t.rs").write_text("// a test\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(claude, "transform_candidate", add_test)
    monkeypatch.setattr(main, "validate", lambda p: (True, ""))

    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "skipped"
    assert "every candidate was declined" in out["metadata"]["reason"]
    assert out["metadata"]["abstractions_declined"][0]["reason"] == (
        "the transform changed nothing"
    )


def test_added_test_files_are_dropped_before_the_build_check(tmp_path, monkeypatch):
    src, dst = _src(tmp_path), tmp_path / "out"
    monkeypatch.setattr(claude, "identify_candidates", _plan(_cand()))

    def recover_and_add_test(project, *a, **k):
        (project / "tests").mkdir()
        (project / "tests" / "t.rs").write_text("// a test\n", encoding="utf-8")
        return _touch(project)

    built: list[bool] = []

    def validate(p):
        built.append((p / "tests").exists())
        return True, ""

    monkeypatch.setattr(claude, "transform_candidate", recover_and_add_test)
    monkeypatch.setattr(main, "validate", validate)

    out = main.run_stage(_envelope(src, dst))
    assert out["status"] == "success"
    assert out["metadata"]["tests_removed"] == ["tests/t.rs"]
    assert built and not any(built)  # every build saw the crate without the test
