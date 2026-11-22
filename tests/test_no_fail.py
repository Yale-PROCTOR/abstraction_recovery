import json
import sys
from pathlib import Path

import pytest

import claude_abstraction_recovery as claude
import main
from common import BackendError, Candidate, Plan


@pytest.fixture
def envelope(tmp_path, monkeypatch):
    source = tmp_path / "input"
    (source / "src").mkdir(parents=True)
    (source / "Cargo.toml").write_text('[package]\nname="x"\nversion="0.1.0"\n')
    (source / "proctor.toml").write_text('target_kind="library"\napi_functions=["f"]\n')
    (source / "src/lib.rs").write_text("pub fn f() {}\npub fn g() {}\n")
    monkeypatch.setattr(
        claude,
        "identify_candidates",
        lambda *a: Plan(accepted=[Candidate("vec", "src/lib.rs", "f", "")]),
    )

    def transform(project, *args):
        with (project / "src/lib.rs").open("a") as stream:
            stream.write("// recovered\n")

    monkeypatch.setattr(claude, "transform_candidate", transform)
    monkeypatch.setattr(main, "validate", lambda project: (True, ""))
    return {
        "inputs": {"rust_project": str(source)},
        "outputs": {"rust_project": str(tmp_path / "output")},
        "framework": {},
        "config": {"symbolic": False, "max_repair_iterations": 0},
    }


def invoke(envelope, tmp_path, monkeypatch):
    input_path = tmp_path / "stage_input.json"
    output_path = tmp_path / "stage_output.json"
    input_path.write_text(json.dumps(envelope))
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--input", str(input_path), "--output", str(output_path)],
    )
    code = main.main()
    return code, json.loads(output_path.read_text())


def files(project):
    return {
        path.relative_to(project): path.read_bytes()
        for path in project.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("settings", [{}, {"no_fail": False}, {"no_fail": True}])
@pytest.mark.parametrize(
    "problem", ["missing_manifest", "invalid_manifest", "bad_config"]
)
def test_setup_exceptions_honor_no_fail(
    envelope, tmp_path, monkeypatch, settings, problem
):
    envelope["framework"] = settings
    envelope["config"]["on_give_up"] = "fail"
    source = Path(envelope["inputs"]["rust_project"])
    if problem == "missing_manifest":
        (source / "proctor.toml").unlink()
    elif problem == "invalid_manifest":
        (source / "proctor.toml").write_text("invalid TOML [")
    else:
        envelope["config"]["max_validation_repairs"] = -1
    before = files(source)

    code, output = invoke(envelope, tmp_path, monkeypatch)

    if settings.get("no_fail"):
        assert code == 0 and output["status"] == "skipped"
        assert output["error"] is None
        assert output["metadata"]["no_fail"] is True
        assert output["metadata"]["skip_reason"]
    else:
        assert code == 1 and output["status"] == "failure"
        assert output["error"]
    assert "rust_project" not in output.get("outputs", {})
    assert files(source) == before


@pytest.mark.parametrize("no_fail", [False, True])
def test_exception_after_recovery_preserves_original_input(
    envelope, tmp_path, monkeypatch, no_fail
):
    def crash():
        raise RuntimeError("cannot collect final metadata")

    monkeypatch.setattr(claude, "extra_metadata", crash)
    envelope["framework"]["no_fail"] = no_fail
    source = Path(envelope["inputs"]["rust_project"])
    before = files(source)

    code, output = invoke(envelope, tmp_path, monkeypatch)

    assert code == (0 if no_fail else 1)
    assert output["status"] == ("skipped" if no_fail else "failure")
    reason = output["metadata"]["skip_reason"] if no_fail else output["error"]
    assert reason == "RuntimeError: cannot collect final metadata"
    assert "rust_project" not in output.get("outputs", {})
    assert (
        "recovered"
        in (Path(envelope["outputs"]["rust_project"]) / "src/lib.rs").read_text()
    )
    assert files(source) == before


@pytest.mark.parametrize("no_fail", [False, True])
@pytest.mark.parametrize("policy", ["skip", "fail"])
def test_no_fail_does_not_override_give_up_policy(
    envelope, tmp_path, monkeypatch, no_fail, policy
):
    envelope["framework"]["no_fail"] = no_fail
    envelope["config"]["on_give_up"] = policy
    monkeypatch.setattr(main, "validate", lambda project: (False, "build failed"))

    code, output = invoke(envelope, tmp_path, monkeypatch)

    assert code == (1 if policy == "fail" else 0)
    assert output["status"] == ("failure" if policy == "fail" else "skipped")
    assert not Path(envelope["outputs"]["rust_project"]).exists()


@pytest.mark.parametrize("no_fail", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_normal_recoveries_are_unchanged(
    envelope, tmp_path, monkeypatch, no_fail, partial
):
    if partial:
        first = Candidate("vec", "src/lib.rs", "f", "")
        second = Candidate("vec", "src/lib.rs", "g", "")
        monkeypatch.setattr(
            claude, "identify_candidates", lambda *a: Plan(accepted=[first, second])
        )
        transform = claude.transform_candidate

        def recover(project, candidate, *args):
            if candidate.function == "g":
                raise BackendError("candidate rejected")
            return transform(project, candidate, *args)

        monkeypatch.setattr(claude, "transform_candidate", recover)
    envelope["framework"]["no_fail"] = no_fail

    code, output = invoke(envelope, tmp_path, monkeypatch)

    assert code == 0 and output["status"] == "success"
    assert output["metrics"]["applied"] == 1
    assert output["metrics"]["rejected"] == int(partial)
    assert output["outputs"]["rust_project"] == envelope["outputs"]["rust_project"]


@pytest.mark.parametrize(
    "settings", [None, [], "invalid", {"no_fail": "true"}, {"no_fail": 1}]
)
def test_invalid_framework_settings_do_not_enable_fallback(
    envelope, tmp_path, monkeypatch, settings
):
    envelope["framework"] = settings
    (Path(envelope["inputs"]["rust_project"]) / "proctor.toml").unlink()
    code, output = invoke(envelope, tmp_path, monkeypatch)
    assert code == 1 and output["status"] == "failure"


@pytest.mark.parametrize(
    "inputs", [None, [], {}, {"rust_project": ""}, {"rust_project": None}]
)
def test_an_unavailable_input_cannot_be_forwarded(
    envelope, tmp_path, monkeypatch, inputs
):
    envelope["framework"]["no_fail"] = True
    envelope["inputs"] = inputs
    code, output = invoke(envelope, tmp_path, monkeypatch)
    assert code == 1 and output["status"] == "failure"


def test_input_inspection_error_preserves_the_original_failure(
    envelope, tmp_path, monkeypatch
):
    source = Path(envelope["inputs"]["rust_project"])
    (source / "proctor.toml").unlink()
    envelope["framework"]["no_fail"] = True
    original_is_dir = Path.is_dir

    def is_dir(path):
        if path == source:
            raise PermissionError("cannot inspect input")
        return original_is_dir(path)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    code, output = invoke(envelope, tmp_path, monkeypatch)
    assert code == 1 and output["status"] == "failure"
    assert output["error"].startswith("FileNotFoundError:")


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_no_fail_does_not_swallow_cancellation(
    envelope, tmp_path, monkeypatch, interruption
):
    def stop(*args):
        raise interruption()

    monkeypatch.setattr(claude, "identify_candidates", stop)
    envelope["framework"]["no_fail"] = True
    with pytest.raises(interruption):
        invoke(envelope, tmp_path, monkeypatch)
    assert not (tmp_path / "stage_output.json").exists()
