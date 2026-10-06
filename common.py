"""Shared, backend-independent pieces of the abstraction_recovery stage.

The stage's identify/transform/repair work is done by a pluggable backend
(``claude_abstraction_recovery`` today, a single-prompt ``llm_abstraction_recovery``
next). This module holds what both backends and ``main`` need: the candidate
model, the kind->collection map, the (shared) identify prompt, JSON extraction,
and the cargo-build validation. Nothing here imports a backend or ``main``, so
there are no import cycles.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STAGE_ID = "abstraction_recovery"
STAGE_VERSION = "0.1.0"
SCHEMA_VERSION = 1


class BackendError(RuntimeError):
    """Base for a backend's own failures (a claude CLI crash, an LLM/API
    error). ``run_stage`` catches this to fail open — a backend failure must
    never leave partially-edited code behind."""


@dataclass(frozen=True)
class Candidate:
    """A C-idiom implementation worth replacing with a Rust abstraction."""

    kind: str
    file: str
    function: str
    description: str


#: candidate ``kind`` -> the Rust target the transform produces. Most map to a
#: std collection; ``tagged_union`` maps to a data-carrying ``enum`` (a whole-type
#: migration, not a one-field swap -- see ENUM_TRANSFORM_PROMPT).
KIND_TARGET = {
    "vec": "Vec",
    "vecdeque": "VecDeque",
    "hashmap": "HashMap",
    "hashset": "HashSet",
    "binaryheap": "BinaryHeap",
    "btreemap": "BTreeMap",
    "btreeset": "BTreeSet",
    "bytebuf": "Vec<u8>",
    "tagged_union": "enum",
}

#: kinds whose recovery is a whole-crate, multi-file type migration (not a
#: one-field container swap). These require an agentic backend; the single-shot
#: ``llm`` backend declines them.
WHOLE_CRATE_KINDS = frozenset({"tagged_union"})

#: shared across backends; bump when the survey wording changes. v5:
#: principle-based (Ownership / Contract / Gap) + field-sync, now the single
#: shared identify prompt for both the claude and llm backends. v6: also
#: recognize a growable char/byte buffer / string builder -> Vec<u8>. v7: also
#: recognize an INTERNAL tagged union (kind+payload) -> a data-carrying enum. v8:
#: tagged-union viability judged by extern "C" exposure, not C2Rust's blanket
#: `pub`; name the "fat struct" AST/IR node idiom explicitly. v9: report EVERY
#: distinct recoverable structure (container AND tagged union), not a single pick.
#: v10: rank candidates by IMPACT/pervasiveness, not ease -- a crate-wide tagged
#: union (AST/IR node) is highest-impact and must not be omitted for easy containers.
IDENTIFY_VERSION = 10

# The survey prompt is backend-independent -- both the agentic (claude) and the
# single-prompt (llm) backends use it verbatim. It is deliberately NOT "when
# unsure, skip": a single-shot call burns no turn budget and the pipeline gate
# rejects any recovery that regresses the vectors, so the right posture is
# "attempt clean textbook recoveries, decline only on a specific disqualifier".
# The three disqualifiers (Ownership / Contract / Gap) come from the B03
# benchmark report's root-cause taxonomy, stated case-agnostically.
IDENTIFY_PROMPT = """\
This Rust crate was produced by C2Rust + CRAT (automatic C->Rust
translation), so it is raw, unsafe, C-idiom code -- and it often
re-implements a well-known data structure by hand.

Find every distinct self-contained C-style data structure that a Rust
standard-library collection -- or, for a `kind`+payload tagged union, a
data-carrying Rust `enum` -- could replace WITHOUT changing the crate's
`extern "C"` public API. Recognize these patterns and the `kind` to report:

  - growable/dynamic array, manual stack (LIFO)      -> vec        (Vec)
  - queue, deque, ring / circular buffer             -> vecdeque   (VecDeque)
  - singly / doubly linked list                      -> vec  or  vecdeque
  - hash table / hash map                            -> hashmap    (HashMap)
  - hash set                                         -> hashset    (HashSet)
  - priority queue / binary heap                     -> binaryheap (BinaryHeap)
  - ordered / balanced-BST map (AVL, red-black, ...) -> btreemap   (BTreeMap)
  - ordered / balanced-BST set                       -> btreeset   (BTreeSet)
  - growable char / byte buffer, string builder      -> bytebuf    (Vec<u8>)
  - internal tagged union (`kind`/`type` + payload)  -> tagged_union (enum)

The last one: a hand-rolled `char *`/`uint8_t *` buffer with a length and a
capacity, grown by `realloc` and written via `strcpy`/`memcpy`/`sprintf`
(a "string builder" / dynamic byte buffer) recovers to `Vec<u8>` -- prefer
`Vec<u8>` over `String` since the `extern "C"` API traffics in raw `char *` and
NUL-terminated bytes, which `String`'s UTF-8 invariant makes awkward.

A TAGGED UNION (kind `tagged_union`) is a struct with an enum discriminant field
(`kind`, `type`, `tag`, ...) plus payload, dispatched on by `match x.kind` /
`if x.kind == ...` / a C `switch`, where different tag values use different
payload. This INCLUDES the common "fat struct" node idiom -- ONE struct with a
discriminant and MANY fields where each tag uses only a subset (a hand-written
AST / IR / token node, e.g. a `NodeKind` + `Node {{ kind, lhs, rhs, val, ... }}`)
-- not only an explicit C `union`. It recovers to a data-carrying Rust `enum`
(one variant per tag, carrying that tag's payload) + `match`.

Viability for a tagged union is judged ONLY by `extern "C"` exposure, NOT by
`pub`. C2Rust marks EVERY field and function `pub`, so `pub` is NOT a public
contract here and is NOT a reason to decline. Report the tagged union when it is
INTERNAL: no `extern "C"` / `#[no_mangle]` function takes or returns the type (by
value or pointer) in its signature. That is the normal case for an AST / IR /
token node in an executable -- the program is observed only through what it
prints, so the node type is free to change. DECLINE only if an `extern "C"` /
`#[no_mangle]` signature actually exposes the type, since a Rust enum cannot
preserve the fixed C struct layout a C caller would depend on.

A plain array / stack / queue / deque / hash table / hash set / priority queue
/ ordered map / ordered set / byte buffer with a normal
push/pop/get/insert/append-style API IS a good candidate -- REPORT it. Recovering it is the whole point, and a later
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
unsafe C-idiom. If no disqualifier clearly applies, REPORT it. List EACH distinct
recoverable structure you find (by kind / by type); do NOT collapse to a single
pick when several qualify (a container and a tagged union can both be reported);
verification decides each independently.

Order them by IMPACT, highest first -- and "impact" is NOT "easiest". A structure
is higher-impact when it PERVADES the crate (its type is threaded through many
functions / files) or when recovering it removes the most unsafe pointer code.
A pervasive tagged union -- e.g. an AST / IR / token node matched on all over the
crate -- is the HIGHEST-impact recovery there is, far above a small, self-contained
container (a lone hash map, buffer, or list used in one place). Do NOT omit the
pervasive structural recovery just because an easier, localized container also
qualifies: rank the high-impact one first and still report the easy ones after.

Output ONLY a JSON array (no prose). Each item:
{{"file": "<path relative to crate root>",
  "function": "<a representative fn of the structure, or its core type's ctor; for a tagged union, a constructor that sets the tag or the core type name>",
  "kind": "<vec|vecdeque|hashmap|hashset|binaryheap|btreemap|btreeset|bytebuf|tagged_union>",
  "description": "<one line: what it is and where>"}}
No suitable candidate -> []. At most {max} items.
"""


# Transform prompt for `tagged_union` -> `enum`. Unlike the container transform
# (swap one field's backing, touch one file), this is a whole-crate type
# migration, so it is agentic-only (the single-shot `llm` backend declines it).
# The agentic backends (`claude`, `opencode`) use this verbatim.
ENUM_TRANSFORM_PROMPT = """\
In this Rust crate (C2Rust+CRAT output), replace the hand-rolled TAGGED UNION
that `{function}` in `{file}` belongs to -- a struct with a `kind`/`type`
discriminant field plus payload fields (or a `union`), dispatched on by
`match`/`if` on that tag -- with a data-carrying Rust `enum`.

Rules:
- Define an `enum` with ONE variant per tag value, each carrying exactly the
  payload that tag uses. The discriminant field and the now-per-variant payload
  fields of the old struct go away.
- Replace every constructor that sets the tag (e.g. `new_node(ND_ADD, ...)`) with
  construction of the matching enum variant.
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
    """Parse a model reply into at most ``limit`` well-formed Candidates."""
    out: list[Candidate] = []
    for item in extract_json_array(text)[:limit]:
        if isinstance(item, dict) and item.get("file") and item.get("function"):
            out.append(
                Candidate(
                    kind=str(item.get("kind", "vec")),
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


def _run_finder(name: str, args: list[str], timeout_s: int = 120) -> list[dict[str, Any]]:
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


def find_tagged_unions(project: Path, limit: int = 1, min_variants: int = 3) -> list[Candidate]:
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
                Candidate(kind="tagged_union", file=file, function=func, description=desc)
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
