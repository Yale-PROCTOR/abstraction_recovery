"""The opencode backend's CLI runner: retrying failed runs that may succeed later.

Covered:
- a run that fails because parallel runs raced to create OpenCode's database
  is retried, and the retry's output is used;
- a provider error that clears after a while (an unavailable service tier,
  credits a top-up hasn't reached yet) is retried after a wait, matched in
  the provider's messages only, and a failed attempt's usage is still counted;
- any other failure is reported at once, without a retry, with the provider's
  error message when the output has one.

- a run whose log says OpenCode gave up on the provider is stopped at once
  instead of waiting out the timeout.

NOT covered (by design): the real CLI; `_exec` and `time.sleep` are stubbed,
except in the test of `_exec` itself, which runs a stand-in script."""

import subprocess
import sys
import time

import pytest

import opencode_abstraction_recovery as oc

_OK = '{"type":"text","part":{"type":"text","text":"done"}}\n'


def _stub(monkeypatch, results):
    calls = []

    def run(cmd, cwd, timeout):
        calls.append(cmd)
        code, out, err = results[min(len(calls), len(results)) - 1]
        return subprocess.CompletedProcess(cmd, code, stdout=out, stderr=err)

    monkeypatch.setattr(oc, "_exec", run)
    monkeypatch.setattr(oc.time, "sleep", lambda s: None)
    return calls


def test_db_race_is_retried(tmp_path, monkeypatch):
    calls = _stub(
        monkeypatch,
        [(1, "", "Error: Unexpected error\n\ndatabase is locked\n"), (0, _OK, "")],
    )
    oc._run_opencode("p", tmp_path, model="openai/gpt-5.6", timeout=10)
    assert len(calls) == 2


def test_other_failures_are_not_retried(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, [(1, "", "Error: invalid API key\n")])
    with pytest.raises(oc.OpencodeError, match="invalid API key"):
        oc._run_opencode("p", tmp_path, model="openai/gpt-5.6", timeout=10)
    assert len(calls) == 1


def test_api_error_message_is_reported_not_the_header_dump(tmp_path, monkeypatch):
    err = (
        'Error: {"statusCode":429,"message":"You have no credits remaining."}'
        + ',"responseHeaders":{"x-request-id":"req_1"' * 50
    )
    _stub(monkeypatch, [(1, "", err)])
    with pytest.raises(oc.OpencodeError) as exc:
        oc._run_opencode("p", tmp_path, model="openai/gpt-5.6", timeout=10)
    assert str(exc.value) == "opencode exited 1: You have no credits remaining."


def test_a_run_that_gave_up_on_the_provider_is_stopped_early(tmp_path):
    hang = (
        "import sys, time;"
        " print('ERROR error.error=\"AI_RetryError: Failed after 3 attempts.'"
        " ' Last error: Free usage limit reached.\"', file=sys.stderr, flush=True);"
        " time.sleep(60)"
    )
    start = time.monotonic()
    proc = oc._exec([sys.executable, "-c", hang], tmp_path, timeout=30)
    assert time.monotonic() - start < 10
    assert proc.returncode != 0
    assert oc._api_error(proc.stderr) == "Free usage limit reached."


@pytest.mark.parametrize(
    "message",
    [
        "Flex processing is temporarily unavailable. Please try again later.",
        "You have no credits remaining. Add credits to continue.",
    ],
)
def test_transient_provider_errors_are_retried(tmp_path, monkeypatch, message):
    calls = _stub(
        monkeypatch, [(1, "", f'Error: {{"message":"{message}"}}\n'), (0, _OK, "")]
    )
    assert oc._run_opencode("p", tmp_path, model="openai/gpt-5.6", timeout=10) == "done"
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("message", "retries"),
    [
        ("Flex processing is temporarily unavailable.", 3),
        ("You have no credits remaining.", 1),
    ],
)
def test_a_transient_error_that_persists_is_reported(
    tmp_path, monkeypatch, message, retries
):
    """Credits get one retry, so an empty account fails fast."""
    calls = _stub(monkeypatch, [(1, "", f'{{"message":"{message}"}}')])
    with pytest.raises(oc.OpencodeError, match=message.split()[-1].rstrip(".")):
        oc._run_opencode("p", tmp_path, model="openai/gpt-5.6", timeout=10)
    assert len(calls) == 1 + retries


def test_the_marker_in_tool_output_is_not_a_provider_error(tmp_path, monkeypatch):
    calls = _stub(
        monkeypatch,
        [(1, "", "cargo: Resource temporarily unavailable (os error 11)\n")],
    )
    with pytest.raises(oc.OpencodeError):
        oc._run_opencode("p", tmp_path, model="openai/gpt-5.6", timeout=10)
    assert len(calls) == 1


def test_a_failed_attempt_is_still_billed(tmp_path, monkeypatch):
    step = '{"type":"step_finish","part":{"cost":0.25,"tokens":{"input":100}}}\n'
    _stub(
        monkeypatch,
        [
            (1, step, '{"message":"Flex processing is temporarily unavailable."}'),
            (0, step + _OK, ""),
        ],
    )
    before = oc._USAGE["cost_usd"]
    oc._run_opencode("p", tmp_path, model="openai/gpt-5.6", timeout=10)
    assert oc._USAGE["cost_usd"] - before == pytest.approx(0.5)


def test_refine_sends_the_refine_prompt(tmp_path, monkeypatch):
    calls = _stub(monkeypatch, [(0, _OK, "")])
    (tmp_path / "proctor.toml").write_text('target_kind = "executable"\n')
    c = oc.Candidate("vec", "src/a.rs", "f", "")
    oc.refine_candidate(tmp_path, c, "- facade", {})
    prompt = calls[0][2]
    assert "builds, but a check of the change" in prompt
    assert "- facade" in prompt
    assert prompt.startswith("CONTRACT. This crate is a PROGRAM")
