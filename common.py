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
from dataclasses import replace
from pathlib import Path
from typing import Any

from abstractions import base, containers, enums, generics, raii, result, rules
from abstractions.base import Abstraction, Candidate, Plan
from abstractions.base import BackendError as BackendError  # re-export for callers

STAGE_ID = "abstraction_recovery"
STAGE_VERSION = "0.1.0"
SCHEMA_VERSION = 1

#: every registered abstraction family. Order = default identify-prompt order and
#: default candidate priority. Add a family by adding its module here.
REGISTRY: tuple[Abstraction, ...] = (
    containers.MODULE,
    enums.MODULE,
    result.MODULE,
    raii.MODULE,
    generics.MODULE,
)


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
#: monolithic prompt; v11 is the same content assembled from the modular registry;
#: v12 takes the analyzer candidates as hints and returns an ordered plan.
IDENTIFY_VERSION = 19

#: default (all-families) identify prompt with no analyzer hints. Config-scoped
#: assembly is ``identify_prompt()``.
IDENTIFY_PROMPT: str = rules.RECOVERY_BOUNDARIES.agentic + base.build_identify_template(
    list(REGISTRY)
).format().replace("@@HINTS@@", "")

_HINTS_INTRO = """
A static analyzer found the candidates below. They are hints, not instructions:
judge each one with the same tests as your own finds. Include EVERY one in your
array, accepted or declined, with its file, function and kind exactly as given.

"""


def contract(manifest: dict[str, Any] | None) -> str:
    """What the crate promises to the outside, from its ``proctor.toml``: an
    executable promises only its observable behavior, and a library only its
    ``api_functions``. Without this, every ``extern "C"`` function CRAT emitted
    looks like public API, and in-crate helpers and node types are treated as
    pinned. Empty when the manifest doesn't say."""
    kind = (manifest or {}).get("target_kind")
    if kind == "executable":
        return _CONTRACT_EXECUTABLE
    api = (manifest or {}).get("api_functions")
    if kind == "library" and api:
        return _CONTRACT_LIBRARY.format(api=", ".join(f"`{f}`" for f in api))
    return ""


_CONTRACT_EXECUTABLE = """\
CONTRACT. This crate is a PROGRAM: preserve what it reads, prints and returns,
and the entrypoints protected by RECOVERY BOUNDARIES below.
No function is called from outside the crate, so no
`extern "C"` / `#[no_mangle]` signature, struct layout or node representation is
public. Wherever the rules below say the public API or the `extern "C"` boundary,
read: the program's observable behavior. Internal callers may be rewritten only
within RECOVERY BOUNDARIES: `main` stays unchanged and `main_0` keeps its signature.

"""

_CONTRACT_LIBRARY = """\
CONTRACT. This crate is a LIBRARY. Its public API is exactly these functions:
{api}. They keep their signatures, linkage and observable results. Wherever the
rules below say the public API or the `extern "C"` boundary, they mean these
functions only. Other functions are internal and may change their signatures
(for example, to return a `Result`) only within RECOVERY BOUNDARIES: `main` stays
unchanged and `main_0` keeps its signature.

"""


def identify_prompt(
    config: dict[str, Any],
    hints: list[Candidate],
    manifest: dict[str, Any] | None = None,
) -> str:
    """The identify prompt for this run: the crate's contract, then the active
    families, with the analyzer candidates listed as ``hints``. Backends call this
    instead of using ``IDENTIFY_PROMPT`` directly, so ``config.abstractions``
    narrows what the model is asked to look for."""
    template = (
        contract(manifest)
        + rules.RECOVERY_BOUNDARIES.agentic
        + base.build_identify_template(active_modules(config)).format()
    )
    block = ""
    if hints:
        rows = "".join(
            f"  - {h.kind} | {h.file} | {h.function} | {h.description}\n" for h in hints
        )
        block = _HINTS_INTRO + rows
    return template.replace("@@HINTS@@", block)


def _module_for(candidate: Candidate) -> Abstraction:
    """The family that owns ``candidate.kind``, or raise. An unknown / missing
    kind is a malformed candidate (see ``candidates_from_json``), never silently
    coerced to a default -- which could mis-transform a structure into the wrong
    Rust type and still compile."""
    mod = base.module_for_kind(list(REGISTRY), candidate.kind)
    if mod is None:
        raise BackendError(
            f"candidate kind {candidate.kind!r} "
            f"({candidate.file}:{candidate.function}) is not a registered "
            f"abstraction family; expected one of {sorted(ALL_KINDS)}"
        )
    return mod


def _target_for(candidate: Candidate) -> str:
    """The Rust target for a candidate's kind (vec->Vec, tagged_union->enum);
    raises on an unregistered kind rather than defaulting."""
    return _module_for(candidate).kind_target[candidate.kind]


_DECLINED = re.compile(r"^[\s`*]*DECLINED:\s*(.*?)[\s`*]*$", re.MULTILINE)


def decline_reason(reply: str) -> str | None:
    """The reason in a transform reply's ``DECLINED:`` line (the last one), or
    None when the model didn't decline."""
    found = _DECLINED.findall(reply)
    return (found[-1] or "declined") if found else None


def declined_members(reply: str, names: list[str]) -> dict[str, str]:
    """For a batch transform, the members the reply declined one by one, from
    its ``DECLINED: <function>: <reason>`` lines, by function name."""
    out: dict[str, str] = {}
    for line in _DECLINED.findall(reply):
        name, _, why = line.partition(":")
        if name.strip(" `") in names:
            out[name.strip(" `")] = why.strip() or "declined"
    return out


#: function-level kinds: consecutive accepted candidates of one of these kinds
#: in the same file are transformed in one call, which costs less than one call
#: each and lets ``?`` carry errors between them.
BATCHED_KINDS = frozenset({"result", "option"})


def batch_candidate(members: list[Candidate]) -> Candidate:
    """One candidate standing for ``members`` (same kind and file) in a single
    transform call: its ``function`` lists theirs, comma-separated."""
    if len(members) == 1:
        return members[0]
    return replace(
        members[0],
        function=", ".join(m.function for m in members),
        description="; ".join(m.description for m in members if m.description),
    )


def _is_batch(candidate: Candidate) -> bool:
    return ", " in candidate.function


def agentic_transform_prompt(
    candidate: Candidate, manifest: dict[str, Any] | None = None
) -> str:
    """The agentic (claude/opencode) transform prompt for a candidate: the
    crate's contract, then the prompt of the family that owns its kind, with the
    shared rules (``abstractions.rules``) in its ``@@RULES@@`` slot."""
    mod = _module_for(candidate)
    template = rules.fill(
        mod.transform_agentic, single=False, batch=_is_batch(candidate)
    )
    return contract(manifest) + template.format(
        function=candidate.function, file=candidate.file, target=_target_for(candidate)
    )


_REFINE_AGENTIC = """\
Your recovery of `{function}` in `{file}` builds, but a check of the change
found these problems:

@@CRITIQUE@@

Fix them and keep the recovery wherever compatible with RECOVERY BOUNDARIES.
The crate must still build and behave exactly as before. The rules for the
recovery still apply:

@@RULES@@
- Where a point above conflicts with a rule, follow the rule. For example, a
  field the public API exposes stays, even if it is a raw pointer.
Run `cargo build` to confirm before finishing.
"""


def agentic_refine_prompt(
    candidate: Candidate, critique: str, manifest: dict[str, Any] | None = None
) -> str:
    """The agentic (claude/opencode) refine prompt: the crate's contract, the
    quality critique of a step that builds, and the transform's rules, so the
    critique can't override them. The batch and decline rules are left out: a
    refine works on a recovery already made, and its reply isn't read. The
    critique is sent whole: it is one line per problem, a few hundred
    characters."""
    template = rules.fill(_REFINE_AGENTIC, single=False, batch=False, skip=("decline",))
    return contract(manifest) + template.format(
        function=candidate.function, file=candidate.file
    ).replace("@@CRITIQUE@@", critique)


def single_transform_prompt(
    candidate: Candidate, content: str, manifest: dict[str, Any] | None = None
) -> str | None:
    """The single-shot (llm) transform prompt for a candidate, with the shared
    rules in its ``@@RULES@@`` slot, or None if the owning family is agentic-only
    (a whole-crate migration, e.g. tagged_union)."""
    mod = _module_for(candidate)
    if mod.transform_single is None:
        return None
    template = rules.fill(mod.transform_single, single=True, batch=_is_batch(candidate))
    return contract(manifest) + template.format(
        function=candidate.function,
        file=candidate.file,
        target=_target_for(candidate),
        content=content,
    )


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


def _candidate(item: dict[str, Any]) -> Candidate | None:
    """One reply item as a Candidate, or None if it names no file / function.

    A candidate MUST name a ``kind`` from a registered family. The identify
    prompt lists the exact kinds to use, so a MISSING or UNRECOGNIZED ``kind`` is
    a malformed reply and raises ``BackendError`` -- we never silently default it
    to a container / ``Vec``, which could mis-transform a structure into the
    wrong Rust type and still compile. (A kind that is a real family but inactive
    this run is kept here and dropped later by ``run_stage``'s active-kind
    filter.)"""
    if not (isinstance(item, dict) and item.get("file") and item.get("function")):
        return None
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
    return Candidate(
        kind=kind,
        file=str(item["file"]),
        function=str(item["function"]),
        description=str(item.get("description", "")),
        reason=str(item.get("reason", "")),
        subsumed_by=str(item.get("subsumed_by") or ""),
    )


def plan_from_json(text: str, hints: list[Candidate]) -> Plan:
    """Parse an identify reply into a Plan.

    Accepted items keep the reply's order, which is the order to apply them. An
    item without a ``decision`` counts as accepted; any value other than
    ``accept`` / ``decline`` is a malformed reply. An item naming a hint's file
    and function is that hint (``source="analyzer"``); a hint no item names is
    ``unaddressed``. A repeated (file, function, kind) keeps the first."""
    hinted = {(h.file, h.function) for h in hints}
    plan, seen, named = Plan(), set(), set()
    for item in extract_json_array(text):
        cand = _candidate(item)
        if cand is None:
            continue
        key = (cand.file, cand.function)
        if (*key, cand.kind) in seen:
            continue
        seen.add((*key, cand.kind))
        named.add(key)
        if key in hinted:
            cand = replace(cand, source="analyzer")
        decision = str(item.get("decision") or "accept").strip().lower()
        if decision == "accept":
            plan.accepted.append(cand)
        elif decision == "decline":
            plan.declined.append(cand)
        else:
            raise BackendError(
                f"identify candidate {cand.file}:{cand.function} has decision "
                f"{decision!r}; expected 'accept' or 'decline'"
            )
    plan.unaddressed = [h for h in hints if (h.file, h.function) not in named]
    return plan


def call_timeout(config: dict[str, Any], step: str, default: int) -> int:
    """Seconds one backend call for ``step`` may take: ``identify_timeout_s`` for
    the plan call, ``transform_timeout_s`` for transform and repair calls, else
    the backend's ``default``. A slower model needs more than the defaults."""
    key = "identify_timeout_s" if step == "identify" else "transform_timeout_s"
    return int(config.get(key) or default)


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


#: tool roots searched for a ``<name>`` analyzer binary, in order: the submodule's
#: own tools/ (the per-family detection analyzers) first, then the shared parent
#: tools/ (stage-neutral metric tools). Shelled by path, like quality.py.
_TOOL_DIRS = [
    Path(__file__).resolve().parent / "tools",
    Path(__file__).resolve().parent.parent.parent / "tools",
]


def _finder_bin(name: str) -> Path | None:
    """Path to a built ``<root>/<name>/target/release/<name>`` for the first tool
    root that has it, building it on demand (stable rust) from whichever root has
    the source. Fail-open: None if no root has the source or the build fails."""
    for root in _TOOL_DIRS:
        binp = root / name / "target" / "release" / name
        if binp.is_file():
            return binp
    for root in _TOOL_DIRS:
        tool_dir = root / name
        if not (tool_dir / "Cargo.toml").is_file():
            continue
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
        binp = tool_dir / "target" / "release" / name
        return binp if binp.is_file() else None
    return None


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


#: ``--limit`` the analyzers get when the caller wants everything: their own
#: default (20) would silently cut a crate's candidate list.
_ALL = 100_000


def _limit_args(limit: int | None) -> list[str]:
    return ["--limit", str(_ALL if limit is None else limit)]


def find_tagged_unions(
    project: Path, limit: int | None = None, min_variants: int = 3
) -> list[Candidate]:
    """Symbolic tagged-union candidates an LLM identify scan reliably misses in a
    big crate, from two deterministic finders:

      - ``tagged_union_finder`` -- fat-struct unions (enum discriminant + typed
        payload, e.g. an AST/IR node), impact-ranked;
      - ``void_ptr_finder`` -- void*-based unions (``void*``+tag dispatch fns and
        void* payload structs).

    Returns the ``tagged_union`` Candidates (all of them, or the first ``limit``;
    fat-struct first, since those are impact-ranked), deduped. Fail-open: empty if the tools are absent or
    error -- the backend's own candidates still stand."""
    out: list[Candidate] = []
    seen: set[tuple[str, str]] = set()

    def add(file: str, func: str, desc: str) -> None:
        if file and func and (file, func) not in seen:
            seen.add((file, func))
            out.append(
                Candidate(
                    kind="tagged_union",
                    file=file,
                    function=func,
                    description=desc,
                    source="analyzer",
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
            f"{it.get('variants', '?')} variants)",
        )
    for it in _run_finder("void_ptr_finder", ["--crate", str(project)]):
        if it.get("kind") == "tagged_union":
            add(
                str(it.get("file", "")),
                str(it.get("target", "")),
                f"void* {it.get('shape', 'union')} -> enum",
            )
    return out[:limit]


def find_result_sentinels(project: Path, limit: int | None = None) -> list[Candidate]:
    """Symbolic error-handling candidates from ``detect_result_sentinels``: the
    error-returning functions (status-enum -> ``result``, nullable extern "C"
    constructor -> ``option``), ranked by pervasiveness. Surfaces the high-impact
    core API an LLM identify scan tends to overlook. Fail-open: empty if the tool
    is absent or errors."""
    out: list[Candidate] = []
    seen: set[tuple[str, str]] = set()
    for it in _run_finder(
        "detect_result_sentinels", ["--crate", str(project), *_limit_args(limit)]
    ):
        kind = "option" if it.get("kind") == "option" else "result"
        file, func = str(it.get("file", "")), str(it.get("function", ""))
        if file and func and (file, func) not in seen:
            seen.add((file, func))
            out.append(
                Candidate(
                    kind=kind,
                    file=file,
                    function=func,
                    description=(
                        f"{kind} via {it.get('error_type', '?')} "
                        f"({it.get('call_sites', '?')} call-sites)"
                    ),
                    source="analyzer",
                )
            )
    return out[:limit]


def find_free_sites(project: Path, limit: int | None = None) -> list[Candidate]:
    """Symbolic RAII candidates from ``detect_free_sites``: the destructor functions
    (``*_free``/``*_destroy`` releasing a type they own), ranked by pervasiveness --
    the ``drop`` (``impl Drop``) candidates. Fail-open: empty if the tool is absent
    or errors."""
    out: list[Candidate] = []
    seen: set[tuple[str, str]] = set()
    for it in _run_finder(
        "detect_free_sites", ["--crate", str(project), *_limit_args(limit)]
    ):
        file, func = str(it.get("file", "")), str(it.get("function", ""))
        if file and func and (file, func) not in seen:
            seen.add((file, func))
            out.append(
                Candidate(
                    kind="drop",
                    file=file,
                    function=func,
                    description=(
                        f"drop of {it.get('type', '?')} "
                        f"({it.get('call_sites', '?')} call-sites)"
                    ),
                    source="analyzer",
                )
            )
    return out[:limit]


def find_clone_families(project: Path, limit: int | None = None) -> list[Candidate]:
    """Symbolic generics candidates from ``detect_clone_families``: hand-monomorphized
    struct families to unify into one generic core, ranked by family size.
    Fail-open: empty if the tool is absent or errors."""
    out: list[Candidate] = []
    seen: set[tuple[str, str]] = set()
    for it in _run_finder(
        "detect_clone_families", ["--crate", str(project), *_limit_args(limit)]
    ):
        file, func = str(it.get("file", "")), str(it.get("function", ""))
        if file and func and (file, func) not in seen:
            seen.add((file, func))
            members = [str(m) for m in (it.get("members") or [])]
            shown = ", ".join(members[:4]) + ("..." if len(members) > 4 else "")
            out.append(
                Candidate(
                    kind="generic",
                    file=file,
                    function=func,
                    description=f"generic family of {len(members)} ({shown})",
                    source="analyzer",
                )
            )
    return out[:limit]


#: family name -> its symbolic DETECTION analyzer (deterministic candidates).
#: ``main`` runs the active families' analyzers before identify and passes their
#: candidates to the identify prompt as hints. Add an entry when a family gets an
#: analyzer.
SYMBOLIC_ANALYZERS = {
    "enums": find_tagged_unions,
    "result": find_result_sentinels,
    "raii": find_free_sites,
    "generics": find_clone_families,
}
