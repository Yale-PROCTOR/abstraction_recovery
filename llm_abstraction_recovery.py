"""Single-prompt LLM backend for abstraction_recovery (OpenAI / GPT).

The counterpart to the agentic ``claude`` backend. Instead of letting an agent
roam the crate, this drives GPT with tightly-scoped **single-shot** calls:

    identify  -> one call: the (grep-preselected) source files -> JSON candidates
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

from common import (
    KIND_TARGET,
    BackendError,
    Candidate,
    candidates_from_json,
)


class LlmError(BackendError):
    pass


_API_URL = "https://api.openai.com/v1/chat/completions"
_DEFAULT_MODEL = "gpt-4o"
#: cap on how much source we stuff into the identify prompt (~char budget).
_IDENTIFY_CHAR_BUDGET = 120_000
_RETRY_STATUS = {429, 500, 502, 503, 504}

# accumulated across all calls, for self-reporting (same shape as the claude
# backend). OpenAI doesn't return a dollar cost, so cost_usd stays 0.0.
_USAGE: dict[str, Any] = {
    "calls": 0,
    "input_tokens": 0,
    "cached_input_tokens": 0,
    "output_tokens": 0,
    "cost_usd": 0.0,
}
_MODELS: dict[str, str] = {}
_PROMPTS: list[dict[str, Any]] = []
_PROMPT_VERSION = {"identify": 4, "transform": 1, "repair": 1}


def tail() -> dict[str, Any]:
    return {"models": _models(), "usage": _USAGE, "prompts": _PROMPTS}


def extra_metadata() -> dict[str, Any]:
    return {"llm_calls": _USAGE["calls"]}


def _models() -> list[dict[str, str]]:
    if not _MODELS:
        return [{"provider": "openai", "model": _DEFAULT_MODEL}]
    return [{"provider": prov, "model": name} for name, prov in _MODELS.items()]


def _model(config: dict[str, Any]) -> str:
    return str(
        config.get("llm_model") or os.environ.get("OPENAI_MODEL") or _DEFAULT_MODEL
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
    _USAGE["calls"] += 1
    usage = body.get("usage") or {}
    _USAGE["input_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
    _USAGE["output_tokens"] += int(usage.get("completion_tokens", 0) or 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    _USAGE["cached_input_tokens"] += int(cached or 0)
    _MODELS[str(body.get("model", _DEFAULT_MODEL))] = "openai"
    _PROMPTS.append({"id": kind, "version": _PROMPT_VERSION.get(kind, 1)})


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
    "with no explanation."
)

_TRANSFORM_USER = """\
Replace the hand-written data structure that `{function}` in `{file}` belongs
to with the idiomatic Rust collection `{target}`.

Rules:
- Preserve the EXACT public API: every `extern "C"` / `#[no_mangle]` function
  keeps its signature and linkage. Callers must not notice.
- Preserve observable behavior: the same results, ordering, and side effects.
- Back the structure with `{target}` and express its operations through that
  collection's API; remove the now-dead hand-rolled allocation / linking /
  hashing / balancing code it subsumes.
- Change ONLY this data structure: its type/definition and the code that reads
  or writes it. Do NOT modify unrelated code, and do NOT "improve" unrelated
  lines even if they look unidiomatic or unsafe.
- The file MUST still compile as part of the crate.

Current contents of `{file}`:
```rust
{content}
```

Output the COMPLETE rewritten contents of `{file}` and NOTHING else.
"""

_REPAIR_SYS = _TRANSFORM_SYS

_REPAIR_USER = """\
Your rewrite of `{file}` (replacing a data structure with `{target}`) left the
crate not compiling. `cargo build` reported:

{errors}

Current contents of `{file}`:
```rust
{content}
```

Fix ONLY what is needed so the crate compiles, keeping the std-collection
rewrite and the original `extern "C"` signatures. Output the COMPLETE fixed
contents of `{file}` and NOTHING else.
"""


# Identify prompt — the llm backend's OWN, deliberately less conservative than
# the shared (claude) one. A single-shot call doesn't burn a turn budget, and
# the pipeline gate rejects any recovery that regresses the vectors, so the
# right posture here is "attempt clean textbook recoveries, decline only on a
# specific disqualifier" -- not the claude prompt's "when unsure, skip" (which
# GPT reads literally and declines even valid candidates).
_IDENTIFY_PROMPT = """\
This Rust crate was produced by C2Rust + CRAT (automatic C->Rust
translation), so it is raw, unsafe, C-idiom code -- and it often
re-implements a well-known data structure by hand.

Find the single best self-contained C-style data structure that a Rust
standard-library collection could replace WITHOUT changing the crate's
`extern "C"` public API. Recognize these patterns and the `kind` to report:

  - growable/dynamic array, manual stack (LIFO)      -> vec        (Vec)
  - queue, deque, ring / circular buffer             -> vecdeque   (VecDeque)
  - singly / doubly linked list                      -> vec  or  vecdeque
  - hash table / hash map                            -> hashmap    (HashMap)
  - hash set                                         -> hashset    (HashSet)
  - priority queue / binary heap                     -> binaryheap (BinaryHeap)
  - ordered / balanced-BST map (AVL, red-black, ...) -> btreemap   (BTreeMap)
  - ordered / balanced-BST set                       -> btreeset   (BTreeSet)

A plain array / stack / queue / deque / hash table / hash set / priority queue
/ ordered map / ordered set with a normal push/pop/get/insert-style API IS a
good candidate -- REPORT it. Recovering it is the whole point, and a later
verification step checks correctness, so you do NOT need to be certain the swap
is perfect.

A public struct FIELD that exposes the backing pointer or capacity (e.g.
`data: *mut T`, `alloced`) is NOT a reason to decline: keep the field and sync
it to the new collection after each change --
`(*p).data = v.as_mut_ptr(); (*p).alloced = v.capacity() as _;`. A `Vec` holds
its elements contiguously in logical order, so a dynamic array or stack
recovers cleanly this way.

Before reporting, apply three tests -- DECLINE (report nothing) if any clearly
fails:

  1. OWNERSHIP -- does the structure ALLOCATE and OWN its nodes/elements? A
     normal tree, heap, list, or map that allocates its own nodes internally is
     FINE -- report it (a balanced BST -> `BTreeMap`/`BTreeSet`, a heap ->
     `BinaryHeap`). Being self-referential (nodes with next/prev/child pointers)
     is NOT a disqualifier when the structure allocates and owns those nodes.
     Decline ONLY when it owns NOTHING: a genuinely INTRUSIVE structure (the
     link fields live in the CALLER's payload type and the structure allocates
     nothing -- nodes reached by `container_of` from a member offset), an
     allocator / memory pool / arena that hands back interior pointers into
     memory it manages, or a function that returns the caller's own node/
     address. A std collection owns and hides its storage, so only the
     owns-nothing case is impossible.

  2. CONTRACT -- does the public API's OBSERVABLE output pin the exact C
     representation or a non-standard policy? Decline if it publishes the raw
     backing array (a `*_get_buffer` / `*_raw` / `*_data` accessor, stale
     capacity-sized slots included); if callers navigate internal NODES
     (returns `*mut Node`, steps `list_next` / `->next`, inserts relative to a
     node); if callers observe the internal ORDER of an implementation-ordered
     store (a binary-heap array, a ring buffer's physical / wrapped slots); if
     an iterator re-emits internal nodes; or if outputs encode non-standard
     behavior (e.g. non-FIFO). A std collection lays memory out and orders
     elements its own way.

  3. GAP -- is there actually something to recover? Decline a Bloom filter or a
     plain bit-table-over-integers (already idiomatic Rust), or any structure
     whose defining behavior no std collection provides.

Do NOT decline merely because a field exposes a pointer/capacity you can sync,
because you are unsure whether the layout is tested, or because the code is
unsafe C-idiom. If no disqualifier clearly applies, REPORT the best candidate
and let verification decide.

Output ONLY a JSON array (no prose). Each item:
{{"file": "<path relative to crate root>",
  "function": "<a representative fn of the structure, or its core type's ctor>",
  "kind": "<vec|vecdeque|hashmap|hashset|binaryheap|btreemap|btreeset>",
  "description": "<one line: what it is and where>"}}
No suitable candidate -> []. At most {max} items.
"""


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
    project: Path, manifest: dict[str, Any], config: dict[str, Any]
) -> list[Candidate]:
    limit = int(config.get("max_candidates", 1))
    files = _rs_files(project)
    if not files:
        return []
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
        _IDENTIFY_PROMPT.format(max=limit)
        + "\n\nThe crate's source:\n"
        + "".join(parts)
    )
    reply = _chat(
        "You are a careful Rust code reviewer. Reply with ONLY the requested JSON.",
        user,
        kind="identify",
        config=config,
    )
    return candidates_from_json(reply, limit)


def transform_candidate(
    project: Path,
    candidate: Candidate,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
    target = KIND_TARGET.get(candidate.kind, "Vec")
    path = project / candidate.file
    if not path.is_file():
        raise LlmError(f"candidate file not found: {candidate.file}")
    content = path.read_text(encoding="utf-8", errors="replace")
    reply = _chat(
        _TRANSFORM_SYS,
        _TRANSFORM_USER.format(
            function=candidate.function,
            file=candidate.file,
            target=target,
            content=content,
        ),
        kind="transform",
        config=config,
        timeout=600,
    )
    path.write_text(_extract_code(reply) + "\n", encoding="utf-8")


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
        timeout=600,
    )
    path.write_text(_extract_code(reply) + "\n", encoding="utf-8")
