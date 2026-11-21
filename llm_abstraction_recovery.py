"""Single-prompt LLM backend for abstraction_recovery (OpenAI / GPT).

The counterpart to the agentic ``claude`` backend. Instead of letting an agent
roam the crate, this drives GPT with tightly-scoped **single-shot** calls:

    identify  -> one call: the (grep-preselected) source files + analyzer hints -> a plan
    transform -> one call: the ONE target file -> its rewritten contents
    repair    -> one call: the broken file + cargo errors -> fixed contents

``main.run_stage`` supplies the loop: transform -> ``cargo build`` -> repair,
capped at ``max_repair_iterations``. Because the model only ever sees the file
you hand it, this can't wander into the tests, exhaust a turn budget, or edit
unrelated files -- the failure modes that dog the agentic backend.

Self-contained: talks to the OpenAI API over stdlib ``urllib`` (no SDK). Needs
``OPENAI_API_KEY`` in the environment. Model: ``config.llm_model`` or
``OPENAI_MODEL`` env, default ``gpt-4o``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from abstractions.rules import RECOVERY_BOUNDARIES
from common import (
    IDENTIFY_VERSION,
    KIND_TARGET,
    WHOLE_CRATE_KINDS,
    BackendError,
    Candidate,
    Plan,
    decline_reason,
    call_timeout,
    identify_prompt,
    plan_from_json,
    single_transform_prompt,
)
from telemetry import Telemetry


class LlmError(BackendError):
    pass


_API_URL = "https://api.openai.com/v1/chat/completions"
_DEFAULT_MODEL = "gpt-4o"
#: cap on how much source we stuff into the identify prompt (~char budget).
_IDENTIFY_CHAR_BUDGET = 120_000
_RETRY_STATUS = {429, 500, 502, 503, 504}

# Self-reporting totals. The common {models, usage, prompts} accumulation lives
# in telemetry.Telemetry; only the OpenAI usage-block folding is here. OpenAI
# doesn't return a dollar cost, so cost_usd stays 0.0.
_TELEMETRY = Telemetry(
    provider="openai",
    default_model=_DEFAULT_MODEL,
    prompt_versions={
        "identify": IDENTIFY_VERSION,
        "transform": 13,
        "repair": 2,
        "refine": 2,
        "validation_repair": 2,
    },
)
_USAGE = _TELEMETRY.usage  # same dict the telemetry object accumulates into


def tail() -> dict[str, Any]:
    return _TELEMETRY.tail()


def extra_metadata() -> dict[str, Any]:
    return {"llm_calls": _USAGE["calls"]}


def _model(config: dict[str, Any]) -> str:
    return str(
        config.get("model")
        or config.get("llm_model")
        or os.environ.get("OPENAI_MODEL")
        or _DEFAULT_MODEL
    )


def _chat(
    system: str, user: str, *, kind: str, config: dict[str, Any], timeout: int = 300
) -> str:
    """One chat-completion round trip. Accounts usage and returns the reply
    text. Raises LlmError on any transport / API / empty-reply failure so the
    orchestrator can fail open."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise LlmError("OPENAI_API_KEY not set in the environment")
    model = _model(config)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if "llm_temperature" in config:  # omit by default -> compatible with all models
        payload["temperature"] = config["llm_temperature"]
    if "llm_seed" in config:  # best-effort reproducibility (temperature-pinned models)
        payload["seed"] = config["llm_seed"]
    data = json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    last = ""
    for attempt in range(3):
        req = urllib.request.Request(
            _API_URL, data=data, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            last = exc.read().decode("utf-8", "replace")[-500:]
            if exc.code in _RETRY_STATUS and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise LlmError(f"OpenAI HTTP {exc.code}: {last}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise LlmError(f"OpenAI request failed: {exc}") from exc
    else:  # pragma: no cover - loop always breaks or raises
        raise LlmError(f"OpenAI request failed after retries: {last}")

    _account(kind, body)
    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LlmError(f"OpenAI reply had no message content: {body}") from exc
    if not text or not text.strip():
        raise LlmError("OpenAI returned an empty reply")
    return str(text)


def _account(kind: str, body: dict[str, Any]) -> None:
    _TELEMETRY.account_call(kind)
    usage = body.get("usage") or {}
    _USAGE["input_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
    _USAGE["output_tokens"] += int(usage.get("completion_tokens", 0) or 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    _USAGE["cached_input_tokens"] += int(cached or 0)
    _TELEMETRY.record_model(body.get("model", _DEFAULT_MODEL))


def _extract_code(text: str) -> str:
    """Pull the rewritten file out of a reply: prefer a fenced ```rust block,
    else the largest fenced block, else the whole reply if it looks like Rust."""
    import re

    blocks = re.findall(r"```(?:rust)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip("\n")
    stripped = text.strip()
    # No fence: accept only if it plausibly IS source (guards against prose).
    if any(tok in stripped for tok in ("fn ", "struct ", "impl ", "use ", "pub ")):
        return stripped
    raise LlmError("LLM reply contained no code block")


# --- prompts (single-shot: return the whole file, no agent, no cargo) --------

_TRANSFORM_SYS = (
    "You rewrite exactly one file of a Rust crate (C2Rust+CRAT output). You "
    "output only the complete rewritten file in a single ```rust code block, "
    "with no explanation, or a single DECLINED line when asked to decline."
)

_REPAIR_SYS = _TRANSFORM_SYS

_REPAIR_USER = (
    RECOVERY_BOUNDARIES.agentic
    + """\
Your `{target}` recovery of `{file}` left the crate not compiling.
`cargo build` reported:

{errors}

Current contents of `{file}`:
```rust
{content}
```

Fix ONLY what is needed so the crate compiles, keeping the `{target}` recovery
wherever compatible with RECOVERY BOUNDARIES and preserving the original
`extern "C"` signatures. Output the COMPLETE fixed contents of `{file}` and
NOTHING else.
"""
)

_REFINE_SYS = _TRANSFORM_SYS

_REFINE_USER = (
    RECOVERY_BOUNDARIES.agentic
    + """\
Your `{target}` recovery of `{file}` compiles, but a static-analysis pass found
avoidable, non-idiomatic residue:

{critique}

Current contents of `{file}`:
```rust
{content}
```

Address every point above consistent with RECOVERY BOUNDARIES, WITHOUT changing
observable behavior or any `extern "C"` / `#[no_mangle]` signature (keep those
byte-for-byte). Keep the
`{target}` recovery wherever compatible with those boundaries; drive the flagged
unsafe / raw-pointer / C-allocation residue toward zero by expressing it through
the safe `{target}` API. The crate MUST still compile. Output the COMPLETE
rewritten contents of `{file}` and NOTHING else.
"""
)


# --- backend interface -------------------------------------------------------


def _rs_files(project: Path) -> list[Path]:
    return [
        p
        for p in sorted(project.rglob("*.rs"))
        if "target" not in p.parts and p.name != "build.rs"
    ]


def _score(text: str) -> int:
    """How data-structure-ish a file looks (for identify preselection)."""
    return sum(
        text.count(tok)
        for tok in ("struct ", "malloc", "calloc", "free(", "*mut", "->", "typedef")
    )


def identify_candidates(
    project: Path,
    manifest: dict[str, Any],
    config: dict[str, Any],
    hints: list[Candidate],
) -> Plan:
    files = _rs_files(project)
    if not files:
        return Plan(unaddressed=list(hints))
    budget = int(config.get("identify_char_budget", _IDENTIFY_CHAR_BUDGET))
    read = [(p, p.read_text(encoding="utf-8", errors="replace")) for p in files]
    read.sort(key=lambda pc: _score(pc[1]), reverse=True)  # most likely first

    parts, used = [], 0
    for path, text in read:
        rel = path.relative_to(project).as_posix()
        chunk = f"// ==== FILE: {rel} ====\n{text}\n"
        if used + len(chunk) > budget and parts:
            break
        parts.append(chunk)
        used += len(chunk)

    user = (
        identify_prompt(config, hints, manifest)
        + "\n\nThe crate's source:\n"
        + "".join(parts)
    )
    reply = _chat(
        "You are a careful Rust code reviewer. Reply with ONLY the requested JSON.",
        user,
        kind="identify",
        config=config,
        timeout=call_timeout(config, "identify", 300),
    )
    return plan_from_json(reply, hints)


def transform_candidate(
    project: Path,
    candidate: Candidate,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> str:
    if candidate.kind in WHOLE_CRATE_KINDS:
        raise LlmError(
            f"'{candidate.kind}' recovery is a whole-crate migration that the "
            "single-shot llm backend cannot do; use an agentic backend "
            "(opencode / claude)"
        )
    path = project / candidate.file
    if not path.is_file():
        raise LlmError(f"candidate file not found: {candidate.file}")
    content = path.read_text(encoding="utf-8", errors="replace")
    user = single_transform_prompt(candidate, content, manifest)
    if user is None:  # agentic-only family without a single-shot prompt
        raise LlmError(
            f"'{candidate.kind}' has no single-shot transform; use an agentic backend"
        )
    reply = _chat(
        _TRANSFORM_SYS,
        user,
        kind="transform",
        config=config,
        timeout=call_timeout(config, "transform", 600),
    )
    if decline_reason(reply) is None:
        path.write_text(_extract_code(reply) + "\n", encoding="utf-8")
    return reply


def repair_candidate(
    project: Path, candidate: Candidate, errors: str, config: dict[str, Any]
) -> None:
    target = KIND_TARGET.get(candidate.kind, "Vec")
    path = project / candidate.file
    if not path.is_file():
        raise LlmError(f"candidate file not found: {candidate.file}")
    content = path.read_text(encoding="utf-8", errors="replace")
    reply = _chat(
        _REPAIR_SYS,
        _REPAIR_USER.format(
            file=candidate.file,
            target=target,
            errors=errors[-3000:],
            content=content,
        ),
        kind="repair",
        config=config,
        timeout=call_timeout(config, "transform", 600),
    )
    path.write_text(_extract_code(reply) + "\n", encoding="utf-8")


def refine_candidate(
    project: Path,
    candidate: Candidate,
    critique: str,
    config: dict[str, Any],
    manifest: dict[str, Any] | None = None,
) -> None:
    """Quality refine: a critique-driven rewrite of a compiling-but-non-idiomatic
    transform, to drive residual unsafe / facade residue down. Distinct from
    ``repair_candidate`` (whose prompt is about a build failure)."""
    target = KIND_TARGET.get(candidate.kind, "Vec")
    path = project / candidate.file
    if not path.is_file():
        raise LlmError(f"candidate file not found: {candidate.file}")
    content = path.read_text(encoding="utf-8", errors="replace")
    reply = _chat(
        _REFINE_SYS,
        _REFINE_USER.format(
            file=candidate.file,
            target=target,
            critique=critique[-4000:],
            content=content,
        ),
        kind="refine",
        config=config,
        timeout=call_timeout(config, "transform", 600),
    )
    path.write_text(_extract_code(reply) + "\n", encoding="utf-8")


def repair_validation(project: Path, prompt: str, config: dict[str, Any]) -> None:
    files = {
        path.relative_to(project).as_posix(): path.read_text(encoding="utf-8")
        for path in [project / "Cargo.toml", *_rs_files(project)]
        if path.is_file()
        and path.resolve().is_relative_to(project.resolve())
        and not {"tests", "test_vectors", "runner"}.intersection(
            path.relative_to(project).parts
        )
    }
    source = json.dumps(files)
    if len(source) > int(config.get("identify_char_budget", _IDENTIFY_CHAR_BUDGET)):
        raise LlmError(
            "project source exceeds the final validation repair context budget"
        )
    reply = _chat(
        "Return ONLY a JSON object mapping existing implementation file paths to their "
        "complete replacement contents. Include only files requiring changes.",
        prompt + "\nCurrent implementation files:\n" + source,
        kind="validation_repair",
        config=config,
        timeout=call_timeout(config, "repair", 600),
    )
    try:
        replacements = json.loads(reply)
    except ValueError as exc:
        raise LlmError("final validation repair returned invalid JSON") from exc
    if not isinstance(replacements, dict) or any(
        name not in files or not isinstance(content, str)
        for name, content in replacements.items()
    ):
        raise LlmError(
            "final validation repair must replace existing implementation files"
        )
    for name, content in replacements.items():
        (project / name).write_text(content, encoding="utf-8")
