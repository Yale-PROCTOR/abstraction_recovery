"""OpenCode (agentic CLI) backend for abstraction_recovery.

Drives the **OpenCode** CLI (`opencode run`) to identify / transform / repair a
C-idiom data structure in a C2Rust+CRAT crate. Mirrors the claude backend's
agentic contract (the agent reads/edits files in the crate directly; ``main``
only checks the build between calls), but runs on an OpenAI model via OpenCode,
so it needs only ``OPENAI_API_KEY`` (OpenCode reads it from the env) and no
Anthropic credits.

Interface ``main.run_stage`` dispatches to:
    identify_candidates(project, manifest, config, hints) -> Plan
    transform_candidate(project, candidate, manifest, config) -> str    # edits in place; the reply
    repair_candidate(project, candidate, errors, config) -> None        # edits in place
    tail() -> dict            # {models, usage, prompts} for the output envelope
    extra_metadata() -> dict  # backend-specific success metadata

Model id is OpenCode's ``provider/model`` form; ``config.model`` (or
``config.llm_model``, auto-prefixed with ``openai/``) selects it, default
``openai/gpt-5.6``.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from common import (
    IDENTIFY_VERSION,
    BackendError,
    Candidate,
    Plan,
    agentic_refine_prompt,
    agentic_transform_prompt,
    call_timeout,
    identify_prompt,
    plan_from_json,
)
from telemetry import Telemetry

# The repair prompt is backend-agnostic and shared with the claude backend; the
# per-family transform prompts come from the registry via agentic_transform_prompt.
from claude_abstraction_recovery import _REPAIR_PROMPT


class OpencodeError(BackendError):
    pass


# Parallel runs in a fresh container race to create OpenCode's shared SQLite
# database; the loser exits with one of these. Retrying after a pause works,
# because by then the winner has finished creating it.
_DB_RACE = ("database is locked", "Failed query:")
_DB_RACE_RETRIES = 3

# Provider errors that clear on their own, each with the waits before its
# retries: a service tier that is briefly unavailable, and a credit balance a
# top-up hasn't reached yet. Credits get one retry, so an account that is really
# out of credit fails fast. They are matched in the provider's error messages
# only, not in the whole log, which also holds the agent's tool output.
_TRANSIENT_WAITS_S = {
    "temporarily unavailable": (30, 60, 120),
    "no credits remaining": (60,),
}


def _retry_wait(err: str, retries: dict[str, int]) -> float | None:
    """Seconds to wait before retrying a failed run, or None not to retry.
    ``retries`` counts the retries so far per cause and is updated."""
    if any(m in err for m in _DB_RACE):
        n = retries.get("db race", 0)
        if n < _DB_RACE_RETRIES:
            retries["db race"] = n + 1
            return 5 * (n + 1)
        return None
    messages = " ".join(_provider_messages(err))
    for marker, waits in _TRANSIENT_WAITS_S.items():
        if marker in messages:
            n = retries.get(marker, 0)
            if n < len(waits):
                retries[marker] = n + 1
                return waits[n]
            return None
    return None


# Sandbox permission config OpenCode reads from the crate dir: allow its tools
# (read/edit/bash) inside the project, deny escaping to other directories
# (except /tmp). Mirrors the test_generation / discipline_repair opencode driver.
_SANDBOX_CONFIG = """\
{
  "$schema": "https://opencode.ai/config.json",
  "permission": {
    "*": "allow",
    "external_directory": { "*": "deny", "/tmp/**": "allow" }
  }
}
"""


def _ensure_config(project: Path) -> None:
    cfg = project / "opencode.json"
    if not cfg.exists() and not (project / ".opencode.json").exists():
        cfg.write_text(_SANDBOX_CONFIG, encoding="utf-8")


def _model(config: dict[str, Any]) -> str:
    m = str(config.get("model") or config.get("llm_model") or "gpt-5.6")
    return m if "/" in m else f"openai/{m}"


#: the provider's error text in OpenCode's output: an API error body's
#: "message", or a log line's error.error="..."
_API_MESSAGE = re.compile(
    r'"message":\s*"((?:[^"\\]|\\.){1,500})"|error\.error="(?:\w+: )?((?:[^"\\]|\\.){1,500})"'
)

#: logged when OpenCode has given up on the provider. It then hangs instead of
#: exiting, so the call is stopped as soon as this appears.
_GAVE_UP = "AI_RetryError"


def _provider_messages(err: str) -> list[str]:
    """The provider's error messages in a failed run's output, deduplicated."""
    found = [a or b for a, b in _API_MESSAGE.findall(err)]
    found = [m.removeprefix("Failed after 3 attempts. Last error: ") for m in found]
    return list(dict.fromkeys(found))


def _api_error(err: str) -> str:
    """The part of a failed run's output that says why: the provider's error
    messages when there are any (they sit before a long dump of response
    headers), else the output's tail."""
    found = _provider_messages(err)
    return "; ".join(found) if found else err[-1000:]


def _exec(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    """Run ``cmd``, stopping it early if its log says OpenCode gave up on the
    provider (``_GAVE_UP``); raises ``subprocess.TimeoutExpired`` after
    ``timeout`` seconds."""
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    out: list[str] = []
    err: list[str] = []
    gave_up = threading.Event()

    def read_err() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            err.append(line)
            if _GAVE_UP in line:
                gave_up.set()

    def read_out() -> None:
        assert proc.stdout is not None
        out.extend(proc.stdout)

    readers = [threading.Thread(target=f, daemon=True) for f in (read_err, read_out)]
    for t in readers:
        t.start()
    deadline = time.monotonic() + timeout
    while proc.poll() is None and not gave_up.is_set():
        if time.monotonic() > deadline:
            proc.kill()
            proc.wait()
            raise subprocess.TimeoutExpired(cmd, timeout)
        time.sleep(0.5)
    if proc.poll() is None:
        proc.kill()
    code = proc.wait()
    for t in readers:
        t.join(timeout=5)
    if gave_up.is_set():
        code = code or 1
    return subprocess.CompletedProcess(cmd, code, "".join(out), "".join(err))


def _run_opencode(
    prompt: str,
    cwd: Path,
    *,
    model: str,
    timeout: int,
) -> str:
    """Run `opencode run` headless in `cwd`, returning the agent's final text.

    OpenCode emits a JSONL event stream (`--format json`): one JSON object per
    line. We concatenate the assistant `text` parts for the return value and
    accumulate token/cost telemetry from `step_finish` parts. File edits happen
    inside the agent (like the claude backend); the text matters only for the
    identify pass, which is asked to print a JSON array."""
    _ensure_config(cwd)
    cmd = [
        "opencode",
        "run",
        prompt,
        "--model",
        model,
        "--format",
        "json",
        "--print-logs",
        "--dir",
        str(cwd.resolve()),
    ]
    retries: dict[str, int] = {}
    while True:
        try:
            proc = _exec(cmd, cwd, timeout)
        except FileNotFoundError as exc:
            raise OpencodeError("opencode CLI not found on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise OpencodeError(f"opencode timed out after {timeout}s") from exc
        if proc.returncode == 0:
            break
        # A failed attempt was still billed for the steps it finished.
        _account_usage(proc.stdout or "")
        wait = _retry_wait(proc.stderr or proc.stdout or "", retries)
        if wait is None:
            break
        time.sleep(wait)
    if proc.returncode != 0:
        err = proc.stderr or proc.stdout or ""
        raise OpencodeError(f"opencode exited {proc.returncode}: {_api_error(err)}")

    texts: list[str] = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = obj.get("part") or {}
        if obj.get("type") == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif obj.get("type") == "step_finish":
            _account_step(part)
            if isinstance(obj.get("error"), dict):
                raise OpencodeError(f"opencode reported an error: {obj['error']}")
    return "".join(texts)


# Self-reporting totals. The common {models, usage, prompts} accumulation lives
# in telemetry.Telemetry; opencode also tracks a cache-write / reasoning split
# (extra_usage), folded in by _account_step.
_TELEMETRY = Telemetry(
    provider="openai",
    default_model="opencode",
    prompt_versions={
        "identify": IDENTIFY_VERSION,
        "transform": 15,
        "repair": 3,
        "refine": 2,
        "validation_repair": 2,
    },
    extra_usage=("cached_write_tokens", "reasoning_tokens"),
)
_USAGE = _TELEMETRY.usage  # same dict the telemetry object accumulates into


def _account_usage(stdout: str) -> None:
    """Fold the usage of every finished step in a run's JSON events."""
    for line in stdout.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "step_finish":
            _account_step(obj.get("part") or {})


def _account_step(part: dict[str, Any]) -> None:
    """Fold one `step_finish` event's tokens/cost into the running totals."""
    tokens = part.get("tokens") or {}
    cache = tokens.get("cache") or {}
    # Full billing-category split so a from-token cost recompute reconciles with
    # cost_usd: fresh `input` + cache `write` bill at the input rate, cache
    # `read` at the discounted cached rate, `output` + `reasoning` at the output
    # rate. Mirrors the test-infrastructure opencode agent's token accounting.
    _USAGE["input_tokens"] += int(tokens.get("input", 0) or 0)
    _USAGE["cached_input_tokens"] += int(cache.get("read", 0) or 0)
    _USAGE["cached_write_tokens"] += int(cache.get("write", 0) or 0)
    _USAGE["output_tokens"] += int(tokens.get("output", 0) or 0)
    _USAGE["reasoning_tokens"] += int(tokens.get("reasoning", 0) or 0)
    _USAGE["cost_usd"] += float(part.get("cost", 0.0) or 0.0)


def _account(kind: str, model: str) -> None:
    _TELEMETRY.account_call(kind)
    _TELEMETRY.record_model(model)


def tail() -> dict[str, Any]:
    """Models / usage / prompts for the output envelope."""
    return _TELEMETRY.tail()


def extra_metadata() -> dict[str, Any]:
    """Backend-specific success metadata."""
    return {"agent": "opencode"}


def identify_candidates(
    project: Path,
    manifest: dict[str, Any],
    config: dict[str, Any],
    hints: list[Candidate],
) -> Plan:
    model = _model(config)
    prompt = identify_prompt(config, hints, manifest)
    timeout = call_timeout(config, "identify", 300)
    text = _run_opencode(prompt, project, model=model, timeout=timeout)
    _account("identify", model)
    return plan_from_json(text, hints)


def transform_candidate(
    project: Path,
    candidate: Candidate,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> str:
    model = _model(config)
    prompt = agentic_transform_prompt(candidate, manifest)
    timeout = call_timeout(config, "transform", 900)
    text = _run_opencode(prompt, project, model=model, timeout=timeout)
    _account("transform", model)
    return text


def repair_candidate(
    project: Path, candidate: Candidate, errors: str, config: dict[str, Any]
) -> None:
    model = _model(config)
    prompt = _REPAIR_PROMPT.format(
        function=candidate.function, file=candidate.file, errors=errors[-3000:]
    )
    _run_opencode(
        prompt, project, model=model, timeout=call_timeout(config, "repair", 900)
    )
    _account("repair", model)


def refine_candidate(
    project: Path,
    candidate: Candidate,
    critique: str,
    config: dict[str, Any],
    manifest: dict[str, Any] | None = None,
) -> None:
    """Quality refine: the step builds, so this sends the critique with the
    transform's rules, not the build-repair prompt."""
    model = _model(config)
    prompt = agentic_refine_prompt(candidate, critique, manifest)
    _run_opencode(
        prompt, project, model=model, timeout=call_timeout(config, "repair", 900)
    )
    _account("refine", model)


def repair_validation(project: Path, prompt: str, config: dict[str, Any]) -> None:
    model = _model(config)
    _run_opencode(
        prompt, project, model=model, timeout=call_timeout(config, "repair", 900)
    )
    _account("validation_repair", model)
