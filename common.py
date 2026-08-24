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


#: candidate ``kind`` -> the Rust std collection the transform targets.
KIND_TARGET = {
    "vec": "Vec",
    "vecdeque": "VecDeque",
    "hashmap": "HashMap",
    "hashset": "HashSet",
    "binaryheap": "BinaryHeap",
    "btreemap": "BTreeMap",
    "btreeset": "BTreeSet",
}

#: shared across backends; bump when the survey wording changes.
IDENTIFY_VERSION = 3

# The survey prompt is backend-independent: it asks the model to name a minimal
# set of recoverable data structures and return a JSON array. Both the agentic
# and single-prompt backends use it verbatim.
IDENTIFY_PROMPT = """\
This Rust crate was produced by C2Rust + CRAT (automatic C->Rust
translation), so it is raw, unsafe, C-idiom code -- and it often
re-implements a well-known data structure by hand.

Find a MINIMAL set of well-contained C-style data structures that a Rust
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

Prefer a structure with a clear implementation boundary (its own type and
functions in one place) whose semantics a std collection preserves exactly.

Be a STRICT judge: report a candidate ONLY if it is a clean, self-contained,
layout-independent swap. Do NOT report a structure when ANY of these hold --
a missed recovery is free, but a bad one costs correctness or adds unsafe:

  - No faithful std match: its defining behavior isn't one a std collection
    provides -- a Bloom filter, memory pool / arena, or an intrusive /
    self-referential structure. A std collection would fake or lose the
    semantics, so leave it alone.
  - The public API hands out or accepts POINTERS INTO its internal
    nodes/slots (returns `*mut Node`, callers walk `->next`, etc.). Backing
    that with a std collection either breaks the API or forces a pointless
    `malloc`->one-element-`Vec` swap that only adds code and unsafe -- skip it.
  - Its internal LAYOUT is externally observable: the API exposes the raw
    backing store (a `*_get_buffer` / `*_raw` / `*_data` accessor returning
    the internal array), OR the type is opaque with only a `*_struct_size`
    plus a thin op set (push/pop/enqueue) and no field accessors -- meaning
    callers or a test harness read its exact buffer / indices / capacity. A
    std collection lays memory out differently, so the swap cannot match.
  - It is woven through application logic or spread across several files
    rather than being one self-contained module.

When unsure, DO NOT report it.

Output ONLY a JSON array (no prose). Each item:
{{"file": "<path relative to crate root>",
  "function": "<a representative fn of the structure, or its core type's ctor>",
  "kind": "<vec|vecdeque|hashmap|hashset|binaryheap|btreemap|btreeset>",
  "description": "<one line: what it is and where>"}}
No candidates -> []. At most {max} items.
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
