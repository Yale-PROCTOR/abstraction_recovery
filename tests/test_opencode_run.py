"""The opencode backend's CLI runner: retrying OpenCode's start-up DB race.

Covered:
- a run that fails because parallel runs raced to create OpenCode's database
  is retried, and the retry's output is used;
- any other failure is reported at once, without a retry, with the provider's
  error message when the output has one.

NOT covered (by design): the real CLI; `subprocess.run` and `time.sleep` are
stubbed."""

import subprocess

import pytest

import opencode_abstraction_recovery as oc

_OK = '{"type":"text","part":{"type":"text","text":"done"}}\n'


def _stub(monkeypatch, results):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        code, out, err = results[min(len(calls), len(results)) - 1]
        return subprocess.CompletedProcess(cmd, code, stdout=out, stderr=err)

    monkeypatch.setattr(oc.subprocess, "run", run)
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
