"""Containers family: hand-rolled C data structures → Rust std collections.

The original abstraction_recovery target, and the richest family. Local, one-file
swaps (one field's backing changes; the `extern "C"` ABI is preserved), so it is
single-shot (`llm`) feasible as well as agentic.
"""

from __future__ import annotations

from .base import Abstraction

_KIND_TARGET = {
    "vec": "Vec",
    "vecdeque": "VecDeque",
    "hashmap": "HashMap",
    "hashset": "HashSet",
    "binaryheap": "BinaryHeap",
    "btreemap": "BTreeMap",
    "btreeset": "BTreeSet",
    "bytebuf": "Vec<u8>",
}

_KIND_ROWS = """\
  - growable/dynamic array, manual stack (LIFO)      -> vec        (Vec)
  - queue, deque, ring / circular buffer             -> vecdeque   (VecDeque)
  - singly / doubly linked list                      -> vec  or  vecdeque
  - hash table / hash map                            -> hashmap    (HashMap)
  - hash set                                         -> hashset    (HashSet)
  - priority queue / binary heap                     -> binaryheap (BinaryHeap)
  - ordered / balanced-BST map (AVL, red-black, ...) -> btreemap   (BTreeMap)
  - ordered / balanced-BST set                       -> btreeset   (BTreeSet)
  - growable char / byte buffer, string builder      -> bytebuf    (Vec<u8>)
"""

_DETAIL = """\
The byte buffer: a hand-rolled `char *`/`uint8_t *` buffer with a length and a
capacity, grown by `realloc` and written via `strcpy`/`memcpy`/`sprintf`
(a "string builder" / dynamic byte buffer) recovers to `Vec<u8>` -- prefer
`Vec<u8>` over `String` since the `extern "C"` API traffics in raw `char *` and
NUL-terminated bytes, which `String`'s UTF-8 invariant makes awkward.

A plain array / stack / queue / deque / hash table / hash set / priority queue
/ ordered map / ordered set / byte buffer with a normal push/pop/get/insert/
append-style API IS a good candidate -- REPORT it. Recovering it is the whole
point, and a later verification step checks correctness, so you do NOT need to
be certain the swap is perfect.

A public struct FIELD that exposes the backing pointer or capacity (e.g.
`data: *mut T`, `alloced`) is NOT a reason to decline: keep the field and sync
it to the new collection after each change --
`(*p).data = v.as_mut_ptr(); (*p).alloced = v.capacity() as _;`. A `Vec` holds
its elements contiguously in logical order, so a dynamic array or stack
recovers cleanly this way.

The rows above are the COMMON mappings, not a closed set. If you find a
hand-rolled structure that a different Rust std collection (or std type) models
better than anything listed, still REPORT it: pick the CLOSEST `kind` from the
table and name the exact target you intend in the `description` (e.g.
"ring buffer -> prefer `VecDeque`"). The goal is idiomatic Rust, not matching
this table -- the kind only routes the transform; the description carries your
real target."""

# Agentic (claude/opencode) transform: edit in place, run cargo. {function}
# {file} {target}.
_TRANSFORM_AGENTIC = """\
In this Rust crate (C2Rust+CRAT output), replace the hand-written data
structure that `{function}` in `{file}` belongs to with the idiomatic Rust
collection `{target}`.

Rules:
- Preserve the EXACT public API: every `extern "C"` / `#[no_mangle]`
  function keeps its signature and linkage. Callers must not notice.
- Preserve observable behavior: the same results, the same order where the
  API promises one (sorted, FIFO, by priority), and the same values written
  through the caller's pointers. How often or in what order the collection
  calls a comparator or hash function is not observable behavior.
- A caller-supplied allocator (`mem_alloc` / `mem_free` in a config struct) is
  not a reason to decline. Storage the caller never receives moves to
  `{target}`; keep using the caller's allocator only for memory the API hands
  to the caller or the caller frees.
- Back the structure with `{target}` and express its operations through
  that collection's API; remove the now-dead hand-rolled allocation /
  linking / hashing / balancing code it subsumes.
- Express the collection's operations through its safe std API. Do not
  retain raw pointers (`*mut`/`*const`), `Box::into_raw`/`from_raw`, or
  `malloc`/`free` for data the collection now owns.
- Loops over the old structure are uses of it: rewrite each one to iterate the
  collection (`for x in &values`), not an index or link walk over its accessors.
- Change ONLY this data structure: its type/definition and the code that
  reads or writes it. Do NOT modify any other code, and do NOT "improve"
  unrelated lines even if they look unidiomatic or unsafe -- leave the rest
  byte-for-byte unchanged. Other pipeline stages own those; this keeps the
  change small, reviewable, and cleanly attributable per stage.
@@RULES@@
- The crate MUST still compile. Run `cargo build` and fix any errors you
  introduce before finishing.
"""

# Single-shot (llm) transform: whole file in, whole file out. {function} {file}
# {target} {content}.
_TRANSFORM_SINGLE = """\
Replace the hand-written data structure that `{function}` in `{file}` belongs
to with the idiomatic Rust collection `{target}`.

Rules:
- Preserve the EXACT public API: every `extern "C"` / `#[no_mangle]` function
  keeps its signature and linkage. Callers must not notice.
- Preserve observable behavior: the same results, the same order where the API
  promises one (sorted, FIFO, by priority), and the same values written through
  the caller's pointers. How often or in what order the collection calls a
  comparator or hash function is not observable behavior.
- A caller-supplied allocator (`mem_alloc` / `mem_free` in a config struct) is
  not a reason to decline. Storage the caller never receives moves to
  `{target}`; keep using the caller's allocator only for memory the API hands to
  the caller or the caller frees.
- Back the structure with `{target}` and express its operations through that
  collection's API; remove the now-dead hand-rolled allocation / linking /
  hashing / balancing code it subsumes.
- Express the collection's operations through its safe std API. Do not retain
  raw pointers (`*mut`/`*const`), `Box::into_raw`/`from_raw`, or `malloc`/`free`
  for data the collection now owns.
- Loops over the old structure are uses of it: rewrite each one to iterate the
  collection (`for x in &values`), not an index or link walk over its accessors.
- Change ONLY this data structure: its type/definition and the code that reads
  or writes it. Do NOT modify unrelated code, and do NOT "improve" unrelated
  lines even if they look unidiomatic or unsafe.
@@RULES@@
- The file MUST still compile as part of the crate.

Current contents of `{file}`:
```rust
{content}
```

Output the COMPLETE rewritten contents of `{file}` and NOTHING else.
"""

MODULE = Abstraction(
    name="containers",
    kinds=tuple(_KIND_TARGET),
    kind_target=_KIND_TARGET,
    kind_rows=_KIND_ROWS,
    detail=_DETAIL,
    whole_crate=False,
    transform_agentic=_TRANSFORM_AGENTIC,
    transform_single=_TRANSFORM_SINGLE,
    examples=("array_list", "cc_array", "binary_heap", "cc_hashset_lib"),
)
