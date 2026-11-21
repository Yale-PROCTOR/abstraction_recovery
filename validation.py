"""Final validation against the input project's existing testinfra oracle."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Callable, Iterator

from abstractions.rules import RECOVERY_BOUNDARIES
from common import BackendError, contract


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _copy(
    source: Path, destination: Path, ancestors: dict[Path, Path] | None = None
) -> None:
    if source.is_symlink() and not source.exists():
        resolved = source.resolve()
        for original, copied in (ancestors or {}).items():
            if resolved.is_relative_to(original):
                destination.symlink_to(
                    os.path.relpath(
                        copied / resolved.relative_to(original), destination.parent
                    )
                )
                return
        missing = (
            Path(tempfile.mkdtemp(prefix=".link-target-", dir=destination.parent))
            / destination.name
        )
        destination.symlink_to(os.path.relpath(missing, destination.parent))
    elif source.is_dir():
        ancestors = ancestors or {}
        resolved = source.resolve()
        if resolved in ancestors:
            destination.symlink_to(
                os.path.relpath(ancestors[resolved], destination.parent),
                target_is_directory=True,
            )
            return
        destination.mkdir(parents=True)
        for child in source.iterdir():
            if child.name not in ("target", ".git", ".venv"):
                _copy(
                    child,
                    destination / child.name,
                    {**ancestors, resolved: destination},
                )
        shutil.copystat(source, destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _children() -> set[int]:
    children: set[int] = set()
    for task in Path("/proc/self/task").iterdir():
        with suppress(FileNotFoundError):
            children.update(int(pid) for pid in (task / "children").read_text().split())
    return children


@contextmanager
def _reap_workers() -> Iterator[None]:
    # testinfra gives Cargo/vector workers separate sessions. Adopt their orphans
    # on Linux so they can be killed even after leaving the runner's group.
    libc = ctypes.CDLL(None) if sys.platform.startswith("linux") else None
    previous = ctypes.c_int()
    adopting = (
        libc is not None
        and libc.prctl(37, ctypes.byref(previous), 0, 0, 0) == 0
        and libc.prctl(36, 1, 0, 0, 0) == 0
    )
    before = _children() if adopting else set()
    try:
        yield
    finally:
        if adopting:
            try:
                for _ in range(32):
                    children = _children() - before
                    if not children:
                        break
                    for pid in children:
                        with suppress(ProcessLookupError):
                            os.kill(pid, signal.SIGKILL)
                    for pid in children:
                        with suppress(ChildProcessError):
                            os.waitpid(pid, 0)
            finally:
                libc.prctl(36, previous.value, 0, 0, 0)


def _run(command: list[str], cwd: Path, timeout: int) -> dict[str, Any]:
    try:
        with (
            tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out,
            tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as err,
            _reap_workers(),
        ):
            timed_out = False
            with subprocess.Popen(
                command,
                cwd=cwd,
                stdout=out,
                stderr=err,
                start_new_session=True,
            ) as process:
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            out.seek(0)
            err.seek(0)
            stdout, stderr = out.read(), err.read()
        result: dict[str, Any] = {
            "ok": False,
            "returncode": process.returncode,
            "stderr": stderr[-12000:],
        }
        if timed_out:
            return {**result, "reason": "runner_timeout", "stdout": stdout[-12000:]}
    except OSError as exc:
        return {"ok": False, "reason": "runner_error", "error": str(exc)}
    try:
        payload = json.loads(stdout)
        counts = ("successes_count", "failures_count", "errors_count", "skipped_count")
        if not isinstance(payload, dict) or any(
            type(payload.get(name)) is not int or payload[name] < 0
            for name in (*counts, "tests_count")
        ):
            raise ValueError("invalid test counts")
        if sum(payload[name] for name in counts) != payload["tests_count"]:
            raise ValueError("inconsistent test counts")
    except (ValueError, TypeError):
        return {**result, "reason": "invalid_runner_output", "stdout": stdout[-12000:]}
    ok = (
        process.returncode == 0
        and payload.get("status") == "ok"
        and payload.get("passed") is True
        and payload["successes_count"] > 0
        and payload["failures_count"] == payload["errors_count"] == 0
        and not payload.get("compiler_errors")
        and not payload.get("execution_error")
    )
    return {
        **result,
        "ok": ok,
        "reason": "tests_passed" if ok else "validation_failed",
        "results": payload,
    }


class ValidationDeadline(RuntimeError):
    pass


class FinalValidation:
    def __init__(self, envelope: dict[str, Any]) -> None:
        self.config = envelope.get("config", {})
        self.source = Path(envelope["inputs"]["rust_project"])
        self.has_oracle = (self.source / "testinfra.toml").is_file()
        self.workdir = (envelope.get("framework") or {}).get("workdir")
        stage_timeout = (envelope.get("framework") or {}).get("timeout_s")
        # Leave time to remove rejected output and write the stage envelope.
        self.deadline = (
            time.monotonic() + stage_timeout - min(5, stage_timeout / 10)
            if stage_timeout
            else None
        )
        artifacts = envelope["outputs"].get("artifacts_dir")
        self.report_path = (
            Path(artifacts) / "test-validation.json" if artifacts else None
        )
        self.limit = self.config.get("max_validation_repairs", 3)
        self.timeout = self.config.get("validation_timeout_s", 600)
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError("max_validation_repairs must be a nonnegative integer")
        if type(self.timeout) is not int or self.timeout <= 0:
            raise ValueError("validation_timeout_s must be a positive integer")
        testinfra = self.config.get("testinfra_dir", "../test-infrastructure")
        if not isinstance(testinfra, str) or not testinfra:
            raise ValueError("testinfra_dir must be a nonempty string")
        self.testinfra = (Path(__file__).parent / testinfra).resolve()
        self.enabled = False
        self.runner: Path | None = None
        self.protected = [
            Path(name)
            for name in (
                "testinfra.toml",
                "proctor.toml",
                "tests",
                "test_vectors",
                "runner",
                ".scripts",
                ".config/nextest.toml",
            )
        ]
        self.report: dict[str, Any] = {
            "status": "not_checked",
            "repair_limit": self.limit,
            "repair_attempts": 0,
            "baseline": None,
            "attempts": [],
        }

    def _save(self) -> None:
        if self.report_path is not None:
            self.report_path.parent.mkdir(parents=True, exist_ok=True)
            self.report_path.write_text(json.dumps(self.report, indent=2) + "\n")

    @contextmanager
    def bounded(self) -> Iterator[None]:
        if self.deadline is None or not self.has_oracle:
            yield
            return
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise ValidationDeadline(
                "stage time budget exhausted during test validation"
            )

        def expired(signum: int, frame: Any) -> None:
            raise ValidationDeadline(
                "stage time budget exhausted during test validation"
            )

        handler = signal.signal(signal.SIGALRM, expired)
        timer = signal.setitimer(signal.ITIMER_REAL, remaining)
        started = time.monotonic()
        try:
            with _reap_workers():
                yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
            if timer[0]:
                signal.setitimer(
                    signal.ITIMER_REAL,
                    max(0.001, timer[0] - (time.monotonic() - started)),
                    timer[1],
                )

    def timed_out(self) -> str:
        self.report.update(
            status="validation_failed", reason="stage_time_budget_exhausted"
        )
        self._save()
        return "stage time budget exhausted during test validation"

    def _test(self, project: Path) -> dict[str, Any]:
        if self.workdir:
            Path(self.workdir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="test-validation-", dir=self.workdir
        ) as tmp:
            scratch = Path(tmp) / "rust"
            _copy(project, scratch)
            command = [
                "uv",
                "run",
                "--directory",
                str(self.testinfra),
                "testinfra",
                "run",
                "--project-dir",
                str(scratch),
                "--json",
            ]
            if self.runner is not None:
                command += ["--runner", str(scratch / self.runner)]
            outcome = _run(command, scratch, self.timeout)
            baseline = self.report["baseline"]
            if outcome["ok"] and baseline and baseline["ok"]:
                before = baseline["results"]
                executed = sum(
                    before[name]
                    for name in ("successes_count", "failures_count", "errors_count")
                )
                if outcome["results"]["successes_count"] < executed:
                    outcome.update(ok=False, reason="fewer_tests_executed")
            return outcome

    def prepare(self) -> None:
        if not self.has_oracle:
            self.report.update(status="no_tests", reason="testinfra_manifest_missing")
        else:
            try:
                manifest = tomllib.loads((self.source / "testinfra.toml").read_text())
                runner = manifest.get("runner") or manifest.get("cando2", {}).get(
                    "runner"
                )
                if runner:
                    declared = Path(os.path.abspath(self.source / runner))
                    self.runner = declared.relative_to(self.source.absolute())
                    resolved = declared.resolve().relative_to(self.source.resolve())
                    if not self.runner.parts:
                        raise ValueError(
                            "runner must be a directory inside the project"
                        )
                    for path in (self.runner, resolved):
                        if path not in self.protected:
                            self.protected.append(path)
                baseline = self._test(self.source)
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                baseline = {"ok": False, "reason": "baseline_error", "error": str(exc)}
            self.report["baseline"] = baseline
            self.enabled = baseline["ok"]
            self.report.update(
                status="ready" if self.enabled else "baseline_failed",
                reason="baseline_passed" if self.enabled else "compilation_only",
            )
        self._save()

    def restore_oracle(self, project: Path) -> None:
        if not self.has_oracle:
            return
        for relative in self.protected:
            for depth in range(1, len(relative.parts)):
                parent = project.joinpath(*relative.parts[:depth])
                if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                    _remove(parent)
                    parent.mkdir()
            destination = project / relative
            _remove(destination)
            original = self.source / relative
            if original.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                _copy(original, destination)

    def copy_project(self, destination: Path) -> None:
        _copy(self.source, destination)

    def finish(
        self,
        project: Path,
        backend: Any,
        manifest: dict[str, Any],
        build: Callable[[Path], tuple[bool, str]],
        tidy: Callable[[], None],
    ) -> tuple[bool, str]:
        if not self.enabled:
            return True, ""
        try:
            outcome = self._test(project)
        except OSError as exc:
            outcome = {"ok": False, "reason": "runner_error", "error": str(exc)}
        self.report["attempts"].append(outcome)
        for attempt in range(1, self.limit + 1):
            if outcome["ok"]:
                break
            prompt = (
                contract(manifest)
                + RECOVERY_BOUNDARIES.agentic
                + f"""Repair the implementation of this Rust project after abstraction recovery.
Preserve its observable behavior, public API and recovered abstractions that satisfy
RECOVERY BOUNDARIES.
Only edit implementation files and necessary Cargo build configuration.
Do not edit tests, test vectors, expected outputs, runners, testinfra.toml or proctor.toml.
Do not weaken or bypass the oracle. Run `cargo build --release` to check your edits.
The stage independently rebuilds and runs the original test suite afterward.
This is final validation repair {attempt} of {self.limit}.

Latest independent diagnostics:
{json.dumps(outcome, indent=2)}
"""
            )
            self.report["repair_attempts"] = attempt
            repair: dict[str, Any] = {}
            try:
                backend.repair_validation(project, prompt, self.config)
            except (BackendError, OSError) as exc:
                repair["error"] = f"{type(exc).__name__}: {exc}"
            try:
                tidy()
                ok, detail = build(project)
                outcome = (
                    self._test(project)
                    if ok
                    else {
                        "ok": False,
                        "reason": "build_failed",
                        "diagnostics": detail,
                    }
                )
            except (OSError, subprocess.SubprocessError) as exc:
                outcome = {"ok": False, "reason": "validation_error", "error": str(exc)}
            outcome["repair"] = repair
            self.report["attempts"].append(outcome)
            self._save()
        self.report.update(
            status="validation_succeeded" if outcome["ok"] else "validation_failed",
            reason="tests_passed" if outcome["ok"] else "repair_limit_reached",
        )
        self._save()
        if outcome["ok"]:
            return True, ""
        return False, f"final test validation failed: {outcome['reason']}"
