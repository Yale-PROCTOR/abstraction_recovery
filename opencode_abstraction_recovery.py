"""OpenCode (agentic CLI) backend for abstraction_recovery.

Drives the **OpenCode** CLI (`opencode run`) to identify / transform / repair a
C-idiom data structure in a C2Rust+CRAT crate. Mirrors the claude backend's
agentic contract (the agent reads/edits files in the crate directly; ``main``
only checks the build between calls), but runs on an OpenAI model via OpenCode,
so it needs only ``OPENAI_API_KEY`` (OpenCode reads it from the env) and no
Anthropic credits.

Interface ``main.run_stage`` dispatches to:
    identify_candidates(project, manifest, config) -> list[Candidate]
    transform_candidate(project, candidate, manifest, config) -> None   # edits in place
    repair_candidate(project, candidate, errors, config) -> None        # edits in place
    tail() -> dict            # {models, usage, prompts} for the output envelope
    extra_metadata() -> dict  # backend-specific success metadata

Model id is OpenCode's ``provider/model`` form; ``config.model`` (or
``config.llm_model``, auto-prefixed with ``openai/``) selects it, default
``openai/gpt-5.6``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from common import (
    ENUM_TRANSFORM_PROMPT,
    IDENTIFY_PROMPT,
    IDENTIFY_VERSION,
    KIND_TARGET,
    BackendError,
    Candidate,
    candidates_from_json,
)

# Same agentic transform/repair prompts as the claude backend (they describe the
# task, not the agent); kept local so the two backends can diverge if needed.
from claude_abstraction_recovery import _REPAIR_PROMPT, _TRANSFORM_PROMPT


class OpencodeError(BackendError):
    pass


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
        "--dir",
        str(cwd.resolve()),
    ]
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError as exc:
        raise OpencodeError("opencode CLI not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise OpencodeError(f"opencode timed out after {timeout}s") from exc
    if proc.returncode != 0:
        raise OpencodeError(
            f"opencode exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1000:]}"
        )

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


# accumulated across all opencode calls (shapes match the stage_output contract)
_USAGE: dict[str, Any] = {
    "calls": 0,
    "input_tokens": 0,
    "cached_input_tokens": 0,
    "cached_write_tokens": 0,
    "output_tokens": 0,
    "reasoning_tokens": 0,
    "cost_usd": 0.0,
}
_MODELS: dict[str, str] = {}  # model id -> provider
_PROMPTS: list[dict[str, Any]] = []
_PROMPT_VERSION = {"identify": IDENTIFY_VERSION, "transform": 4, "repair": 2}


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
    _USAGE["calls"] += 1
    _MODELS[model] = "openai"
    _PROMPTS.append({"id": kind, "version": _PROMPT_VERSION.get(kind, 1)})


def _models() -> list[dict[str, str]]:
    if not _MODELS:
        return [{"provider": "openai", "model": "opencode"}]
    return [{"provider": prov, "model": name} for name, prov in _MODELS.items()]


def tail() -> dict[str, Any]:
    """Models / usage / prompts for the output envelope."""
    return {"models": _models(), "usage": _USAGE, "prompts": _PROMPTS}


def extra_metadata() -> dict[str, Any]:
    """Backend-specific success metadata."""
    return {"agent": "opencode"}


def identify_candidates(
    project: Path, manifest: dict[str, Any], config: dict[str, Any]
) -> list[Candidate]:
    limit = int(config.get("max_candidates", 1))
    model = _model(config)
    prompt = IDENTIFY_PROMPT.format(max=limit)
    text = _run_opencode(prompt, project, model=model, timeout=300)
    _account("identify", model)
    return candidates_from_json(text, limit)


def transform_candidate(
    project: Path,
    candidate: Candidate,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
    model = _model(config)
    if candidate.kind == "tagged_union":
        prompt = ENUM_TRANSFORM_PROMPT.format(
            function=candidate.function, file=candidate.file
        )
    else:
        target = KIND_TARGET.get(candidate.kind, "Vec")
        prompt = _TRANSFORM_PROMPT.format(
            function=candidate.function, file=candidate.file, target=target
        )
    _run_opencode(prompt, project, model=model, timeout=900)
    _account("transform", model)


def repair_candidate(
    project: Path, candidate: Candidate, errors: str, config: dict[str, Any]
) -> None:
    model = _model(config)
    prompt = _REPAIR_PROMPT.format(
        function=candidate.function, file=candidate.file, errors=errors[-3000:]
    )
    _run_opencode(prompt, project, model=model, timeout=900)
    _account("repair", model)
