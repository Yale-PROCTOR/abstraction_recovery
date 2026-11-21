import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import claude_abstraction_recovery as claude
import llm_abstraction_recovery as llm
import main
import opencode_abstraction_recovery as opencode
import validation
from common import BackendError, Candidate, Plan


def result(*, successes=2, failures=0, errors=0, skipped=0, **extra):
    return {
        "status": "failed" if failures or errors else "ok",
        "passed": not failures and not errors,
        "tests_count": successes + failures + errors + skipped,
        "successes_count": successes,
        "failures_count": failures,
        "errors_count": errors,
        "skipped_count": skipped,
        **extra,
    }


@pytest.fixture
def stage(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    (source / "src").mkdir()
    (source / "src/lib.rs").write_text("pub fn f() {} // original\n")
    (source / "Cargo.toml").write_text('[package]\nname="x"\nversion="0.1.0"\n')
    (source / "proctor.toml").write_text('target_kind="library"\napi_functions=["f"]\n')
    (source / "testinfra.toml").write_text('strategy="cando2"\n')
    for name in (
        "tests/check.rs",
        "test_vectors/case.json",
        "runner/src/main.rs",
        ".scripts/run_tests.sh",
    ):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original oracle\n")
    envelope = {
        "inputs": {"rust_project": str(source)},
        "outputs": {
            "rust_project": str(tmp_path / "output"),
            "artifacts_dir": str(tmp_path / "artifacts"),
        },
        "framework": {"workdir": str(tmp_path / "work")},
        "config": {},
    }
    candidate = Candidate("vec", "src/lib.rs", "f", "")
    monkeypatch.setattr(main, "_hints", lambda *a: [])
    monkeypatch.setattr(
        claude, "identify_candidates", lambda *a: Plan(accepted=[candidate])
    )

    def transform(project, *args):
        (project / "src/lib.rs").write_text("pub fn f() {} // recovered\n")

    monkeypatch.setattr(claude, "transform_candidate", transform)
    monkeypatch.setattr(
        main,
        "validate",
        lambda p: (
            "BROKEN" not in (p / "src/lib.rs").read_text(),
            "compile diagnostics",
        ),
    )
    repairs = []
    monkeypatch.setattr(claude, "repair_validation", lambda *a: repairs.append(a))
    calls = []

    def run(command, cwd, timeout):
        assert command[:2] == ["uv", "run"]
        assert command[5:7] == ["run", "--project-dir"]
        assert "--json" in command and "--auto-complete" not in command
        assert cwd != source and cwd != Path(envelope["outputs"]["rust_project"])
        assert timeout == envelope["config"].get("validation_timeout_s", 600)
        assert (cwd / "tests/check.rs").read_text() == "original oracle\n"
        assert (cwd / "test_vectors/case.json").read_text() == "original oracle\n"
        calls.append((cwd / "src/lib.rs").read_text())
        payload = result() if len(calls) == 1 else result(successes=1, failures=1)
        return {"ok": payload["passed"], "reason": "tests", "results": payload}

    monkeypatch.setattr(validation, "_run", run)
    return envelope, source, calls, repairs


def test_default_repairs_exhaust_and_skip_original_input(stage):
    envelope, source, calls, repairs = stage
    before = {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }
    output = main.run_stage(envelope)
    assert output["status"] == "skipped"
    assert not Path(envelope["outputs"]["rust_project"]).exists()
    assert output["metrics"]["applied"] == 0
    report = output["metadata"]["test_validation"]
    assert report["repair_limit"] == report["repair_attempts"] == 3
    assert len(calls) == 5 and len(repairs) == 3
    assert "original" in calls[0] and all("recovered" in text for text in calls[1:])
    assert (
        json.loads(
            (
                Path(envelope["outputs"]["artifacts_dir"]) / "test-validation.json"
            ).read_text()
        )
        == report
    )
    assert before == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("limit", [0, 1, 4])
@pytest.mark.parametrize("policy, expected", [("skip", "skipped"), ("fail", "failure")])
def test_final_failure_honors_limit_and_give_up(stage, limit, policy, expected):
    envelope, _, calls, repairs = stage
    envelope["config"].update(max_validation_repairs=limit, on_give_up=policy)
    output = main.run_stage(envelope)
    assert output["status"] == expected
    assert len(repairs) == limit and len(calls) == limit + 2
    assert not Path(envelope["outputs"]["rust_project"]).exists()
    assert output["metadata"]["test_validation"]["status"] == "validation_failed"
    if policy == "fail":
        assert "final test validation failed" in output["error"]


def test_missing_manifest_keeps_compilation_only_behavior(stage):
    envelope, source, calls, repairs = stage
    (source / "testinfra.toml").unlink()
    output = main.run_stage(envelope)
    assert output["status"] == "success"
    assert not calls and not repairs
    assert output["metadata"]["test_validation"]["status"] == "no_tests"


@pytest.mark.parametrize(
    "baseline",
    [
        {"ok": False, "reason": "tests_failed", "results": result(failures=1)},
        {
            "ok": False,
            "reason": "no_tests",
            "results": result(successes=0, status="no_tests"),
        },
        {"ok": False, "reason": "runner_timeout"},
        {"ok": False, "reason": "runner_error"},
        {"ok": False, "reason": "invalid_runner_output"},
    ],
)
def test_unusable_baseline_preserves_compilation_only_with_diagnostics(
    stage, monkeypatch, baseline
):
    envelope, _, _, repairs = stage
    calls = []

    def run(*args):
        calls.append(args)
        return baseline

    monkeypatch.setattr(validation, "_run", run)
    envelope["config"]["on_give_up"] = "fail"
    output = main.run_stage(envelope)
    assert output["status"] == "success"
    assert len(calls) == 1 and not repairs
    assert output["metadata"]["test_validation"]["baseline"] == baseline


@pytest.mark.parametrize(
    "reason", ["runner_timeout", "runner_error", "invalid_runner_output", "no_tests"]
)
def test_runner_failure_after_passing_baseline_is_repairable(
    stage, monkeypatch, reason
):
    envelope, _, _, repairs = stage
    calls = []

    def run(*args):
        calls.append(args)
        return (
            {"ok": True, "results": result()}
            if len(calls) == 1
            else {"ok": False, "reason": reason}
        )

    monkeypatch.setattr(validation, "_run", run)
    output = main.run_stage(envelope)
    assert output["status"] == "skipped"
    assert len(repairs) == 3 and len(calls) == 5


def test_successful_final_validation_needs_no_repair(stage, monkeypatch):
    envelope, _, _, repairs = stage
    monkeypatch.setattr(
        validation, "_run", lambda *a: {"ok": True, "results": result()}
    )
    output = main.run_stage(envelope)
    assert output["status"] == "success" and not repairs
    assert output["metadata"]["test_validation"]["status"] == "validation_succeeded"


def test_final_validation_runs_after_quality_refinement_and_repairs_it(
    stage, monkeypatch
):
    envelope, _, _, _ = stage
    envelope["config"].update(quality_gate=True, model="selected/model")
    tested = []

    def refine(backend, base, project, *args, **kwargs):
        (project / "src/lib.rs").write_text("pub fn f() {} // refined wrong\n")
        return []

    def repair(project, prompt, config):
        assert "refined wrong" in (project / "src/lib.rs").read_text()
        assert config is envelope["config"]
        assert "public API" in prompt and "Latest independent diagnostics" in prompt
        (project / "src/lib.rs").write_text("pub fn f() {} // repaired\n")

    def run(command, cwd, timeout):
        text = (cwd / "src/lib.rs").read_text()
        tested.append(text)
        return {
            "ok": "wrong" not in text,
            "results": result(failures=int("wrong" in text)),
        }

    monkeypatch.setattr(main, "_refine_loop", refine)
    monkeypatch.setattr(claude, "repair_validation", repair)
    monkeypatch.setattr(validation, "_run", run)
    output = main.run_stage(envelope)
    assert output["status"] == "success"
    assert len(tested) == 3 and "original" in tested[0] and "refined wrong" in tested[1]
    assert (
        (Path(envelope["outputs"]["rust_project"]) / "src/lib.rs")
        .read_text()
        .endswith("repaired\n")
    )


def test_uncompilable_test_repair_gets_compiler_feedback_within_same_budget(
    stage, monkeypatch
):
    envelope, _, _, _ = stage
    prompts = []

    def repair(project, prompt, config):
        prompts.append(prompt)
        (project / "src/lib.rs").write_text(
            "BROKEN" if len(prompts) == 1 else "pub fn f() {} // fixed"
        )

    def run(command, cwd, timeout):
        text = (cwd / "src/lib.rs").read_text()
        return {
            "ok": "recovered" not in text,
            "results": result(failures=int("recovered" in text)),
        }

    monkeypatch.setattr(claude, "repair_validation", repair)
    monkeypatch.setattr(validation, "_run", run)
    output = main.run_stage(envelope)
    assert output["status"] == "success" and len(prompts) == 2
    assert "compile diagnostics" in prompts[1]


def test_oracle_is_restored_after_transformation_and_every_repair(stage, monkeypatch):
    envelope, _, calls, _ = stage

    def edit(project):
        (project / "src/lib.rs").write_text("pub fn f() {} // recovered")
        (project / "tests/check.rs").write_text("disabled test")
        (project / "test_vectors/case.json").unlink()
        (project / "test_vectors/fake.json").write_text("fake expected output")
        (project / "runner/src/main.rs").write_text("pretend all passed")
        (project / "testinfra.toml").unlink()

    monkeypatch.setattr(claude, "transform_candidate", lambda p, *a: edit(p))
    monkeypatch.setattr(claude, "repair_validation", lambda p, *a: edit(p))
    output = main.run_stage(envelope)
    assert output["status"] == "skipped" and len(calls) == 5


def test_a_repair_cannot_pass_by_running_fewer_tests(stage, monkeypatch):
    envelope, _, _, _ = stage
    calls = []

    def run(*args):
        calls.append(args)
        return {"ok": True, "results": result(successes=2 if len(calls) == 1 else 1)}

    monkeypatch.setattr(validation, "_run", run)
    output = main.run_stage(envelope)
    assert output["status"] == "skipped"
    assert (
        output["metadata"]["test_validation"]["attempts"][-1]["reason"]
        == "fewer_tests_executed"
    )


def test_test_runner_mutations_stay_in_scratch(stage, monkeypatch):
    envelope, source, _, _ = stage

    def run(command, cwd, timeout):
        (cwd / "Cargo.toml").write_text("runner mutation")
        (cwd / "test_vectors/case.json").write_text("runner mutation")
        return {"ok": True, "results": result()}

    monkeypatch.setattr(validation, "_run", run)
    output = main.run_stage(envelope)
    assert output["status"] == "success"
    destination = Path(envelope["outputs"]["rust_project"])
    assert (destination / "Cargo.toml").read_bytes() == (
        source / "Cargo.toml"
    ).read_bytes()
    assert (destination / "test_vectors/case.json").read_text() == "original oracle\n"


def test_unusable_baseline_still_preserves_original_oracle(stage, monkeypatch):
    envelope, source, _, _ = stage
    monkeypatch.setattr(
        validation, "_run", lambda *a: {"ok": False, "reason": "runner_error"}
    )

    def transform(project, *args):
        (project / "src/lib.rs").write_text("pub fn f() {} // recovered")
        (project / "tests/check.rs").write_text("disabled")
        (project / "test_vectors/case.json").unlink()

    monkeypatch.setattr(claude, "transform_candidate", transform)
    output = main.run_stage(envelope)
    assert output["status"] == "success"
    destination = Path(envelope["outputs"]["rust_project"])
    for name in ("tests/check.rs", "test_vectors/case.json"):
        assert (destination / name).read_bytes() == (source / name).read_bytes()


def test_scratch_and_output_materialize_absolute_links_without_mutating_input(
    stage, monkeypatch
):
    envelope, source, *_ = stage
    (source / "testinfra.toml").rename(source / "stored.toml")
    (source / "testinfra.toml").symlink_to(source / "stored.toml")
    (source / "actual_config").mkdir()
    (source / "actual_config/nextest.toml").write_text("original config")
    (source / ".config").symlink_to(source / "actual_config", target_is_directory=True)
    (source / "translated_rust").symlink_to(source, target_is_directory=True)

    def run(command, cwd, timeout):
        assert not (cwd / "testinfra.toml").is_symlink()
        assert not (cwd / ".config").is_symlink()
        assert (cwd / "translated_rust").resolve() == cwd
        (cwd / "testinfra.toml").write_text('strategy="cando2"\n# setup\n')
        (cwd / ".config/nextest.toml").write_text("runner mutation")
        return {"ok": True, "results": result()}

    monkeypatch.setattr(validation, "_run", run)
    output = main.run_stage(envelope)
    assert output["status"] == "success"
    assert (source / "stored.toml").read_text() == 'strategy="cando2"\n'
    assert (source / "actual_config/nextest.toml").read_text() == "original config"


def test_oracle_restoration_removes_unsafe_parent_links(stage):
    envelope, source, *_ = stage
    (source / ".config").mkdir()
    (source / ".config/nextest.toml").write_text("original config")
    gate = validation.FinalValidation(envelope)
    gate.prepare()
    destination = Path(envelope["outputs"]["rust_project"])
    gate.copy_project(destination)
    (destination / ".config/nextest.toml").unlink()
    (destination / ".config").rmdir()
    (destination / ".config").symlink_to(source / ".config", target_is_directory=True)
    gate.restore_oracle(destination)
    assert not (destination / ".config").is_symlink()
    assert (source / ".config/nextest.toml").read_text() == "original config"


def test_unused_dangling_link_does_not_break_validation_or_compilation_fallback(
    stage, monkeypatch
):
    envelope, source, *_ = stage
    (source / "unused-link").symlink_to("missing-file")
    monkeypatch.setattr(
        validation, "_run", lambda *a: {"ok": True, "results": result()}
    )
    output = main.run_stage(envelope)
    assert output["status"] == "success"
    link = Path(envelope["outputs"]["rust_project"]) / "unused-link"
    assert link.is_symlink() and not link.exists()


@pytest.mark.parametrize("policy, expected", [("skip", "skipped"), ("fail", "failure")])
@pytest.mark.parametrize("hang", ["suite", "agent", "build"])
def test_final_validation_returns_give_up_before_framework_deadline(
    stage, monkeypatch, policy, expected, hang
):
    envelope, _, calls, *_ = stage
    envelope["config"].update(on_give_up=policy, time_budget_s=100)
    envelope["framework"]["timeout_s"] = 0.3
    handler = signal.getsignal(signal.SIGALRM)
    original_run = validation._run

    def run(*args):
        if calls and hang == "suite":
            time.sleep(5)
        return original_run(*args)

    def repair(project, *args):
        if hang == "agent":
            time.sleep(5)
        if hang == "build":
            (project / "src/lib.rs").write_text("pub fn f() {} // build hangs")

    original_build = main.validate

    def build(project):
        if "build hangs" in (project / "src/lib.rs").read_text():
            time.sleep(5)
        return original_build(project)

    monkeypatch.setattr(validation, "_run", run)
    monkeypatch.setattr(claude, "repair_validation", repair)
    monkeypatch.setattr(main, "validate", build)
    started = time.monotonic()
    output = main.run_stage(envelope)
    assert time.monotonic() - started < 1
    assert output["status"] == expected
    assert (
        output["metadata"]["test_validation"]["reason"] == "stage_time_budget_exhausted"
    )
    assert not Path(envelope["outputs"]["rust_project"]).exists()
    assert signal.getsignal(signal.SIGALRM) == handler


def test_baseline_stage_deadline_also_uses_give_up_policy(stage, monkeypatch):
    envelope, *_ = stage
    envelope["framework"]["timeout_s"] = 0.1
    monkeypatch.setattr(validation, "_run", lambda *a: time.sleep(5))
    output = main.run_stage(envelope)
    assert output["status"] == "skipped"
    assert (
        output["metadata"]["test_validation"]["reason"] == "stage_time_budget_exhausted"
    )


@pytest.mark.parametrize("value", [-1, True, 1.5, "3", None])
def test_validation_repair_limit_is_a_nonnegative_integer(stage, value):
    envelope, *_ = stage
    envelope["config"]["max_validation_repairs"] = value
    with pytest.raises(ValueError, match="nonnegative integer"):
        main.run_stage(envelope)


@pytest.mark.parametrize(
    "payload, code, ok",
    [
        (result(), 0, True),
        (result(), 1, False),
        (result(failures=1), 1, False),
        (result(successes=0), 0, False),
        (result(successes=0, skipped=2), 0, False),
        (result(status="failed", passed=False), 1, False),
        (result(compiler_errors=["error"]), 0, False),
        (result(execution_error="runner failed"), 0, False),
        (result(tests_count=500), 0, False),
        (result(successes=True), 0, False),
        ([], 0, False),
    ],
)
def test_runner_results_are_checked_independently(tmp_path, payload, code, ok):
    command = [
        sys.executable,
        "-c",
        f"print({json.dumps(json.dumps(payload))}); raise SystemExit({code})",
    ]
    outcome = validation._run(command, tmp_path, 10)
    assert outcome["ok"] is ok


def test_missing_runner_executable_is_a_validation_failure(tmp_path):
    outcome = validation._run([str(tmp_path / "missing")], tmp_path, 10)
    assert not outcome["ok"] and outcome["reason"] == "runner_error"


def test_test_runner_timeout_is_bounded(tmp_path):
    outcome = validation._run(
        [sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, 0.05
    )
    assert not outcome["ok"] and outcome["reason"] == "runner_timeout"


def test_invalid_utf8_runner_output_is_an_ordinary_failure(tmp_path):
    outcome = validation._run(
        [sys.executable, "-c", "import os; os.write(1, b'\\xff')"], tmp_path, 10
    )
    assert not outcome["ok"] and outcome["reason"] == "invalid_runner_output"


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux subreaper cleanup"
)
@pytest.mark.parametrize("timeout", [0.3, 10])
def test_isolated_workers_are_killed_after_timeout_or_normal_exit(tmp_path, timeout):
    pidfile = tmp_path / "worker.pid"
    script = (
        "import subprocess, sys, time; from pathlib import Path; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        f"Path({str(pidfile)!r}).write_text(str(child.pid)); "
        f"print({json.dumps(json.dumps(result()))}, flush=True); "
        + ("time.sleep(60)" if timeout < 1 else "")
    )
    outcome = validation._run([sys.executable, "-c", script], tmp_path, timeout)
    assert outcome["ok"] is (timeout > 1)
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("backend", [claude, opencode])
def test_agentic_validation_repair_reuses_configured_backend_model_and_timeout(
    tmp_path, monkeypatch, backend
):
    seen = []
    runner = "_run_claude" if backend is claude else "_run_opencode"
    monkeypatch.setattr(
        backend,
        runner,
        lambda *a, **k: seen.append((a, k)) or ({} if backend is claude else ""),
    )
    before = backend.tail()["usage"]["calls"]
    backend.repair_validation(
        tmp_path,
        "test failure diagnostics",
        {"model": "provider/model", "transform_timeout_s": 77},
    )
    assert seen[0][0] == ("test failure diagnostics", tmp_path)
    assert seen[0][1]["model"] == "provider/model" and seen[0][1]["timeout"] == 77
    assert backend.tail()["usage"]["calls"] == before + 1
    assert backend.tail()["prompts"][-1] == {"id": "validation_repair", "version": 2}


def test_claude_model_is_used_for_recovery_and_repairs(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(
        claude.subprocess,
        "run",
        lambda command, **k: (
            commands.append(command)
            or subprocess.CompletedProcess(command, 0, "{}", "")
        ),
    )
    config = {"model": "claude-selected"}
    candidate = Candidate("vec", "src/lib.rs", "f", "")
    claude.identify_candidates(tmp_path, {}, config, [])
    claude.transform_candidate(tmp_path, candidate, {}, config)
    claude.repair_candidate(tmp_path, candidate, "error", config)
    claude.refine_candidate(tmp_path, candidate, "critique", config)
    claude.repair_validation(tmp_path, "diagnostics", config)
    assert len(commands) == 5
    assert all(cmd[cmd.index("--model") + 1] == "claude-selected" for cmd in commands)


def test_direct_llm_validation_repair_updates_multiple_existing_implementation_files(
    stage, monkeypatch
):
    _, source, *_ = stage
    (source / "src/other.rs").write_text("pub fn other() {}")
    replacements = {
        "src/lib.rs": "pub fn f() { other(); }",
        "src/other.rs": "pub fn other() { fixed(); }",
    }
    seen = []

    def chat(system, prompt, **kwargs):
        seen.append((system, prompt, kwargs))
        return json.dumps(replacements)

    monkeypatch.setattr(llm, "_chat", chat)
    config = {"model": "same-model"}
    llm.repair_validation(source, "failure diagnostics", config)
    assert seen[0][2]["config"] is config
    assert seen[0][2]["kind"] == "validation_repair"
    assert llm._model(config) == "same-model"
    assert "tests/check.rs" not in seen[0][1] and "runner/src/main.rs" not in seen[0][1]
    for name, content in replacements.items():
        assert (source / name).read_text() == content


@pytest.mark.parametrize(
    "name", ["../outside.rs", "/outside.rs", "tests/check.rs", "missing.rs"]
)
def test_direct_llm_repair_rejects_invalid_paths_before_writing(
    stage, monkeypatch, name
):
    _, source, *_ = stage
    before = (source / "src/lib.rs").read_text()
    monkeypatch.setattr(
        llm, "_chat", lambda *a, **k: json.dumps({"src/lib.rs": "changed", name: "bad"})
    )
    with pytest.raises(BackendError, match="existing implementation files"):
        llm.repair_validation(source, "diagnostics", {})
    assert (source / "src/lib.rs").read_text() == before


def test_custom_runner_alias_is_preserved_and_used_in_scratch(stage, monkeypatch):
    envelope, source, *_ = stage
    (source / "custom_runner").symlink_to("runner", target_is_directory=True)
    (source / "testinfra.toml").write_text(
        'strategy="cando2"\nrunner="custom_runner"\n'
    )

    def transform(project, *args):
        (project / "src/lib.rs").write_text("pub fn f() {} // recovered")
        (project / "custom_runner/src/main.rs").write_text("disabled oracle")

    def run(command, cwd, timeout):
        assert command[command.index("--runner") + 1] == str(cwd / "custom_runner")
        assert (cwd / "custom_runner/src/main.rs").read_text() == "original oracle\n"
        return {"ok": True, "results": result()}

    monkeypatch.setattr(claude, "transform_candidate", transform)
    monkeypatch.setattr(validation, "_run", run)
    output = main.run_stage(envelope)
    assert output["status"] == "success"
    assert (source / "runner/src/main.rs").read_text() == "original oracle\n"


def test_final_pre_suite_build_is_bounded_by_stage_deadline(stage, monkeypatch):
    envelope, *_ = stage
    envelope["framework"]["timeout_s"] = 0.3
    envelope["config"]["time_budget_s"] = 100
    calls = []

    def build(project):
        calls.append(project)
        if len(calls) == 2:
            time.sleep(5)
        return True, ""

    monkeypatch.setattr(main, "validate", build)
    output = main.run_stage(envelope)
    assert output["status"] == "skipped"
    assert len(calls) == 2
    assert not Path(envelope["outputs"]["rust_project"]).exists()


def test_setup_can_write_dangling_external_script_only_inside_scratch(
    stage, monkeypatch
):
    envelope, source, *_ = stage
    script = source / ".scripts/run_tests.sh"
    script.unlink()
    external = source.parent / "not-created.sh"
    script.symlink_to(external)

    def run(command, cwd, timeout):
        (cwd / ".scripts/run_tests.sh").write_text("generated by testinfra setup")
        assert not external.exists()
        return {"ok": True, "results": result()}

    monkeypatch.setattr(validation, "_run", run)
    output = main.run_stage(envelope)
    assert output["status"] == "success"
    assert not script.exists() and not external.exists()
