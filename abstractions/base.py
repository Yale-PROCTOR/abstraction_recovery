"""Registry primitives: the ``Abstraction`` model, the shared identify-prompt
skeleton, and the assembly helpers ``common`` uses.

This module imports nothing from ``common`` or the backends, so there are no
cycles: ``common`` imports *this* plus the concrete family modules
(``containers``, ``enums``, …) and composes them.

Each family module defines a module-level ``MODULE = Abstraction(...)``. A module
contributes:
  - ``kinds`` — the candidate ``kind`` strings it owns (→ ``KIND_TARGET``);
  - ``kind_target`` — each kind's Rust target;
  - ``whole_crate`` — whether its recovery is a whole-crate type migration (needs
    an agentic backend; the single-shot ``llm`` backend declines those kinds);
  - ``kind_rows`` / ``detail`` / ``impact_note`` — its slice of the identify prompt.

The identify prompt is assembled by ``@@MARKER@@`` string substitution (NOT
``str.format``) so the skeleton's ``{{ }}`` escapes survive untouched until
``common.identify_prompt`` formats it and fills in the run's analyzer hints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class BackendError(RuntimeError):
    """Base for a backend's own failures (a CLI crash, an LLM/API error).
    ``run_stage`` catches this to fail open — a backend failure must never leave
    partially-edited code behind."""


@dataclass(frozen=True)
class Candidate:
    """A C-idiom implementation worth replacing with a Rust abstraction.

    ``source`` is who found it: ``analyzer`` (a symbolic checker) or ``llm``.
    ``reason`` is the identify reply's one-line reason for accepting or
    declining it. ``subsumed_by`` names the accepted candidate's function that
    a declined one was judged moot under; if that one isn't applied, this one
    is tried after all."""

    kind: str
    file: str
    function: str
    description: str
    source: str = "llm"
    reason: str = ""
    subsumed_by: str = ""


@dataclass
class Plan:
    """The identify reply: what to recover and in which order.

    ``accepted`` is in the order to apply. ``unaddressed`` holds the analyzer
    hints the reply left out; they are not transformed."""

    accepted: list[Candidate] = field(default_factory=list)
    declined: list[Candidate] = field(default_factory=list)
    unaddressed: list[Candidate] = field(default_factory=list)


@dataclass
class Abstraction:
    """One recoverable family (containers, enums, …)."""

    name: str
    kinds: tuple[str, ...]
    kind_target: dict[str, str]
    kind_rows: str  # identify-prompt kind-table line(s) for this family
    detail: str = ""  # identify-prompt detail paragraph(s); may be empty
    impact_note: str = ""  # extra impact-ranking sentence(s); may be empty
    whole_crate: bool = False  # whole-crate type migration (agentic-only)
    examples: tuple[str, ...] = field(default_factory=tuple)  # corpus cases (doc)
    # transform prompts, owned by the family (like its identify slice):
    # `transform_agentic` for claude/opencode (edit-in-place, run cargo),
    # `transform_single` for the single-shot llm (whole file in/out). Templates
    # take {function} {file} {target} (+ {content} for single); use `{{ }}` for
    # literal braces. Each has one `@@RULES@@` line, where the rules shared by
    # every family go (`rules.py`). transform_single=None => llm declines this
    # family (e.g. a whole-crate migration).
    transform_agentic: str = ""
    transform_single: str | None = None


def module_for_kind(modules: list["Abstraction"], kind: str) -> "Abstraction | None":
    """The family that owns ``kind`` (first match), or None."""
    for m in modules:
        if kind in m.kinds:
            return m
    return None


# Shared skeleton. @@KIND_ROWS@@ / @@DETAILS@@ / @@IMPACT@@ / @@KINDS@@ are filled
# by substitution from the active modules; `{{ }}` is left intact for the final
# `.format()`, and @@HINTS@@ is filled after it with the run's analyzer hints.
SKELETON = """\
This Rust crate was produced by C2Rust + CRAT (automatic C->Rust
translation), so it is raw, unsafe, C-idiom code -- and it often
re-implements a well-known abstraction by hand.

Find every distinct self-contained C idiom that an idiomatic Rust abstraction
could replace WITHOUT changing the crate's `extern "C"` public API. Recognize
these patterns and the `kind` to report:

@@KIND_ROWS@@
@@DETAILS@@
First DECLINE any candidate that cannot satisfy RECOVERY BOUNDARIES, even if
the tests below would accept it.

Judge every candidate, your own and the analyzer's, with three tests --
DECLINE it if any clearly fails:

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
     elements its own way. Two things are NOT part of the contract, and
     neither is a reason to decline: which allocator backs storage the caller
     never receives (a caller-supplied `mem_alloc` / `mem_free` in a config
     struct), and how often or in what order the structure calls a comparator
     or hash function.

  3. GAP -- is there actually something to recover? Decline when the structure is
     already idiomatic in Rust (a thin wrapper over a fixed array / bit-set of
     integers that a plain `[T]` or `Vec` already expresses), or when its defining
     behavior is something no std collection provides.

Do NOT decline merely because a field exposes a pointer/capacity you can sync,
because a public function takes or returns the type (keep the C type at the
boundary and convert it; the inside still recovers), because you are unsure
whether a caller depends on the layout, because the
recovery will need `unsafe` at the `extern "C"` boundary (calling a
caller-supplied C callback, reading a pointer the caller passed in), or because
the code is unsafe C-idiom. If no disqualifier clearly applies, ACCEPT it: a
declined candidate is never tried. List EACH distinct recoverable structure you
find (by kind / by type); do NOT collapse to a single pick when several qualify.
Every accepted candidate is transformed.

Put the accepted candidates in the ORDER TO APPLY them. Each is applied to the
crate as the earlier ones left it, so:

  - HIGHEST IMPACT FIRST. Impact is how much of the crate a recovery changes and
    how much unsafe pointer code it removes, counting the other candidates it
    makes unnecessary. A recovery that replaces a type -- with a std collection,
    a data-carrying enum or a generic -- usually ranks first because it changes
    every function that touches the type, but rank by impact, not by kind: when
    two recoveries could replace the same code (a std collection or one generic
    for duplicated containers), accept the one that removes more and decline the
    other as subsumed.
  - DECLINE WHAT IS SUBSUMED. If an accepted candidate makes another one moot --
    error handling on a function of a structure you are replacing with a std
    collection, or cleanup of memory that collection will own -- decline the
    moot one and give the subsuming candidate's function in `subsumed_by`. If
    that recovery fails, the moot one is tried after all.
  - "Impact" is NOT "easiest". A structure is higher-impact when it PERVADES the
    crate (its type is threaded through many functions / files) or when
    recovering it removes the most unsafe pointer code.@@IMPACT@@
@@HINTS@@
Output ONLY a JSON array (no prose): the accepted candidates first, in the order
to apply them, then the declined ones. Each item:
{{"file": "<path relative to crate root>",
  "function": "<a representative fn of the structure, or its core type's ctor; for a tagged union, a constructor that sets the tag or the core type name>",
  "kind": "<@@KINDS@@>",
  "description": "<one line: what it is and where>",
  "decision": "accept" or "decline",
  "reason": "<one line: why>",
  "subsumed_by": "<for a candidate declined as subsumed: the subsuming candidate's function; else omit>"}}
Nothing to recover and no analyzer candidates -> [].
"""


def kind_target_map(modules: list[Abstraction]) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in modules:
        out.update(m.kind_target)
    return out


def whole_crate_kinds(modules: list[Abstraction]) -> frozenset[str]:
    return frozenset(k for m in modules if m.whole_crate for k in m.kinds)


def active_kinds(modules: list[Abstraction]) -> frozenset[str]:
    return frozenset(k for m in modules for k in m.kinds)


def build_identify_template(modules: list[Abstraction]) -> str:
    """Assemble the identify template from ``modules``: ready for ``.format()``,
    with the ``@@HINTS@@`` slot still open.

    Uses ``@@MARKER@@`` substitution so the skeleton's ``{{ }}`` escapes are
    preserved for the final format call."""
    kind_rows = "".join(m.kind_rows for m in modules).rstrip("\n")
    details = "\n\n".join(m.detail.strip("\n") for m in modules if m.detail.strip())
    impacts = " ".join(m.impact_note.strip() for m in modules if m.impact_note.strip())
    kinds = "|".join(k for m in modules for k in m.kinds)
    return (
        SKELETON.replace("@@KIND_ROWS@@", kind_rows)
        .replace("@@DETAILS@@", ("\n" + details + "\n") if details else "")
        .replace("@@IMPACT@@", (" " + impacts) if impacts else "")
        .replace("@@KINDS@@", kinds)
    )


def select(modules: list[Abstraction], config: dict[str, Any]) -> list[Abstraction]:
    """The active modules for a run. ``config.abstractions`` is an optional list of
    module names; absent/empty/all-unknown → every registered module (fail-safe)."""
    names = config.get("abstractions")
    if not names:
        return list(modules)
    wanted = {str(n).lower() for n in names}
    chosen = [m for m in modules if m.name in wanted]
    return chosen or list(modules)
