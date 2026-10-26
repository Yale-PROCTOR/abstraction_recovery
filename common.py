"""Shared, backend-independent pieces of the abstraction_recovery stage.

The stage's identify/transform/repair work is done by a pluggable backend
(``claude`` / ``opencode`` agentic, ``llm`` single-shot). This module holds what
both backends and ``main`` need: the ``Candidate`` model, the kind->target map,
the identify prompt, JSON extraction, cargo-build validation, and the symbolic
finders.

**Which abstractions to look for is modular.** Each recoverable family is an
``abstractions`` module (``containers``, ``enums``, …) in ``REGISTRY``; the identify
prompt and the kind maps are *assembled* from the active modules, chosen by
``config.abstractions`` (default: all). Nothing here imports a backend or ``main``,
so there are no import cycles.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from abstractions import base, containers, enums
from abstractions.base import Abstraction, Candidate
from abstractions.base import BackendError as BackendError  # re-export for callers

STAGE_ID = "abstraction_recovery"
STAGE_VERSION = "0.1.0"
SCHEMA_VERSION = 1

#: every registered abstraction family. Order = default identify-prompt order and
#: default candidate priority. Add a family by adding its module here.
REGISTRY: tuple[Abstraction, ...] = (containers.MODULE, enums.MODULE)


def active_modules(config: dict[str, Any]) -> list[Abstraction]:
    """The abstraction families active for this run (``config.abstractions``)."""
    return base.select(list(REGISTRY), config)


#: candidate ``kind`` -> Rust target, unioned over ALL families (compat constant;
#: unchanged by config). ``tagged_union`` -> ``enum``; the rest -> std collections.
KIND_TARGET: dict[str, str] = base.kind_target_map(list(REGISTRY))

#: kinds whose recovery is a whole-crate, multi-file type migration (agentic-only;
#: the single-shot ``llm`` backend declines them).
WHOLE_CRATE_KINDS: frozenset[str] = base.whole_crate_kinds(list(REGISTRY))

#: every candidate kind across ALL registered families (not config-scoped). A
#: candidate whose ``kind`` is outside this set -- or that names no kind at all --
#: is a malformed identify reply, NOT something to silently default to a
#: container / ``Vec`` (see ``candidates_from_json``).
ALL_KINDS: frozenset[str] = base.active_kinds(list(REGISTRY))

#: bump when any family's prompt wording changes. v10 and earlier were a single
#: monolithic prompt; v11 is the same content assembled from the modular registry.
IDENTIFY_VERSION = 11

#: default (all-families) identify template, kept as a ``.format(max=...)``-ready
#: string for compatibility. Config-scoped assembly is ``identify_prompt()``.
IDENTIFY_PROMPT: str = base.build_identify_template(list(REGISTRY))


def identify_prompt(config: dict[str, Any], limit: int) -> str:
    """The identify prompt for this run: assembled from the active families and
    formatted with the candidate ``limit``. Backends call this instead of
    formatting ``IDENTIFY_PROMPT`` directly, so ``config.abstractions`` narrows what
    the model is asked to look for."""
    template = base.build_identify_template(active_modules(config))
    return template.format(max=limit)


# Transform prompt for `tagged_union` -> `enum` (agentic backends: claude,
# opencode). A whole-crate type migration, unlike the one-file container swap.
ENUM_TRANSFORM_PROMPT = """\
In this Rust crate (C2Rust+CRAT output), replace the hand-rolled TAGGED UNION
that `{function}` in `{file}` belongs to -- a struct with a `kind`/`type`
discriminant field plus payload fields (or a `union`), dispatched on by
`match`/`if` on that tag -- with a data-carrying Rust `enum`.

Rules:
- Define an `enum` with ONE variant per tag value, each carrying exactly the
  payload that tag uses. The discriminant field and the now-per-variant payload
  fields of the old struct go away.
- Replace every constructor that sets the tag (e.g. a `new_*(KIND, ...)` factory)
  with construction of the matching enum variant.
- Replace every dispatch on the tag (`match x.kind {{ ... }}`, `if x.kind == ...`,
  a C `switch`) with a `match` on the enum; each arm binds its variant's payload
  by pattern instead of reading shared fields.
- This is a WHOLE-CRATE change: edit EVERY file that constructs, reads, or
  matches on this type -- not only `{file}`. Grep the crate for the type and its
  discriminant to find them all.
- Preserve the EXACT public API and observable behavior: every `extern "C"` /
  `#[no_mangle]` function keeps its signature and linkage, and what the program
  prints / returns is unchanged. The tagged type must stay INTERNAL; if a public
  signature mentions it, keep a thin boundary conversion rather than exposing the
  enum across `extern "C"`.
- Prefer safe code: the enum + `match` should remove the raw-pointer / tag casts
  the old dispatch used. Do NOT introduce new `unsafe` beyond the minimum the
  `extern "C"` boundary already requires.
- The crate MUST still compile. Run `cargo build` and fix any errors you
  introduce before finishing.
"""


def extract_json_array(text: str) -> list[dict[str, Any]]:
    """Pull the first JSON array out of a model reply (tolerates fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def candidates_from_json(text: str, limit: int) -> list[Candidate]:
    """Parse a model reply into at most ``limit`` well-formed Candidates.

    A candidate MUST name a ``kind`` from a registered family. The identify
    prompt lists the exact kinds to use, so a MISSING or UNRECOGNIZED ``kind`` is
    a malformed reply and raises ``BackendError`` -- we never silently default it
    to a container / ``Vec``, which could mis-transform a structure into the
    wrong Rust type and still compile. (A kind that is a real family but inactive
    this run is kept here and dropped later by ``run_stage``'s active-kind
    filter.)"""
    out: list[Candidate] = []
    for item in extract_json_array(text)[:limit]:
        if not (isinstance(item, dict) and item.get("file") and item.get("function")):
            continue
        where = f"{item.get('file')}:{item.get('function')}"
        kind = str(item.get("kind") or "").strip()
        if not kind:
            raise BackendError(
                f"identify candidate {where} has no 'kind'; a kind is required "
                f"(one of {sorted(ALL_KINDS)})"
            )
        if kind not in ALL_KINDS:
            raise BackendError(
                f"identify candidate {where} has unrecognized kind {kind!r}; "
                f"expected one of {sorted(ALL_KINDS)}"
            )
        out.append(
            Candidate(
                kind=kind,
                file=str(item["file"]),
                function=str(item["function"]),
                description=str(item.get("description", "")),
            )
        )
    return out


def validate(project: Path) -> tuple[bool, str]:
    """Minimal internal check: the transformed crate must compile.

    Authoritative correctness (test vectors) is checked at the pipeline level
    by the orchestrator's per-stage vector verification."""
    build = subprocess.run(
        ["cargo", "build", "--release"],
        cwd=project,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        return False, f"build failed:\n{build.stderr[-3000:]}"
    return True, ""


#: parent-repo symbolic finders, shelled by path like quality.py shells the
#: metrics tools.
_TOOLS_DIR = Path(__file__).resolve().parent.parent.parent / "tools"


def _finder_bin(name: str) -> Path | None:
    """Path to a built ``tools/<name>`` binary, building it on demand (stable
    rust). Fail-open: None if the source is absent or the build fails."""
    binp = _TOOLS_DIR / name / "target" / "release" / name
    if binp.is_file():
        return binp
    tool_dir = _TOOLS_DIR / name
    if not (tool_dir / "Cargo.toml").is_file():
        return None
    try:
        subprocess.run(
            ["cargo", "build", "--release"],
            cwd=str(tool_dir),
            capture_output=True,
            text=True,
            timeout=900,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return binp if binp.is_file() else None


def _run_finder(
    name: str, args: list[str], timeout_s: int = 120
) -> list[dict[str, Any]]:
    binp = _finder_bin(name)
    if binp is None:
        return []
    try:
        proc = subprocess.run(
            [str(binp), *args], capture_output=True, text=True, timeout=timeout_s
        )
        if proc.returncode != 0:
            return []
        data = json.loads(proc.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError, OSError):
        return []
    return data if isinstance(data, list) else []


def find_tagged_unions(
    project: Path, limit: int = 1, min_variants: int = 3
) -> list[Candidate]:
    """Symbolic tagged-union candidates an LLM identify scan reliably misses in a
    big crate, from two deterministic finders:

      - ``tagged_union_finder`` -- fat-struct unions (enum discriminant + typed
        payload, e.g. an AST/IR node), impact-ranked;
      - ``void_ptr_finder`` -- void*-based unions (``void*``+tag dispatch fns and
        void* payload structs).

    Returns up to ``limit`` ``tagged_union`` Candidates (fat-struct first, since
    those are impact-ranked), deduped. Fail-open: empty if the tools are absent or
    error -- the backend's own candidates still stand."""
    out: list[Candidate] = []
    seen: set[tuple[str, str]] = set()

    def add(file: str, func: str, desc: str) -> None:
        if file and func and (file, func) not in seen:
            seen.add((file, func))
            out.append(
                Candidate(
                    kind="tagged_union", file=file, function=func, description=desc
                )
            )

    for it in _run_finder(
        "tagged_union_finder",
        ["--crate", str(project), "--min-variants", str(min_variants)],
    ):
        add(
            str(it.get("file", "")),
            str(it.get("type", "")),
            f"tagged union {it.get('type')} ({it.get('discriminant_enum', '?')}, "
            f"{it.get('variants', '?')} variants) -- symbolic",
        )
    for it in _run_finder("void_ptr_finder", ["--crate", str(project)]):
        if it.get("kind") == "tagged_union":
            add(
                str(it.get("file", "")),
                str(it.get("target", "")),
                f"void* {it.get('shape', 'union')} -> enum -- symbolic",
            )
    return out[:limit]
