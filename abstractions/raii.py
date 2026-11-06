"""RAII family: manual C cleanup → Rust ownership (`Drop` / `Rc`).

C frees heap memory with an explicit `*_free` / `*_destroy` (called all over, incl.
`goto cleanup` ladders) and sometimes hand-rolls reference counting. Recover the
ownership model:
  - `drop` -> implement `Drop` so cleanup is automatic; the `extern "C"` `*_free`
    becomes a thin `drop(Box::from_raw(p))`, and the now-redundant internal frees
    (and their error-cleanup boilerplate) go away.
  - `rc` -> replace manual inc/dec/free-at-zero reference counting with `Rc`/`Arc`.

Both require *ownership* judgment (who frees what, exactly once, no aliasing), so
this family is agentic-only (`whole_crate=True`, `transform_single=None`). A static
alloc↔free pairing analyzer and a dynamic malloc/free trace are planned to feed and
safety-check it (parent `tools/`), but the transform itself needs the LLM.
"""

from __future__ import annotations

from .base import Abstraction

_KIND_TARGET = {"drop": "Drop", "rc": "Rc"}

_KIND_ROWS = """\
  - type with a manual `*_free`/`*_destroy` for memory it owns -> drop  (impl Drop)
  - manual reference counting (inc / dec / free-at-zero)       -> rc    (Rc / Arc)
"""

_DETAIL = """\
RAII (kinds `drop`, `rc`): C manages lifetimes by hand. For `drop`, a type
ALLOCATES and SOLELY OWNS heap memory that an explicit `*_free` / `*_destroy`
releases -- called directly and in `goto cleanup` / early-return error paths. For
`rc`, code hand-rolls a reference count (inc / dec, freeing at zero).

Report `drop` when the type owns its storage and is freed exactly once per
instance; recovery implements `Drop` so cleanup is automatic. Report `rc` when an
object is shared with a hand-written count.

DECLINE when ownership is NOT clear-cut: an INTRUSIVE free (the freed memory is the
caller's, reached by `container_of`), an allocator / memory pool / arena, or any
case where the same pointer may be freed on some paths and escape on others (double
-free / use-after-free risk). An API that also frees single nodes (a remove that
frees one entry) is NOT ambiguous when every path frees each node exactly once,
and a node type the API hands out is still a candidate when only the API allocates
and frees its nodes; name the functions that free a single node in the reason. A
type whose fields will all be std collections after an earlier recovery needs no
`Drop`: decline it as subsumed. If no disqualifier clearly applies, report it."""

# One agentic template for both kinds; it branches on {target} (Drop vs Rc). Takes
# {function} {file} {target}; no single-shot variant (ownership is whole-crate).
_TRANSFORM_AGENTIC = """\
In this Rust crate (C2Rust+CRAT output), recover idiomatic ownership for the type
that `{function}` in `{file}` belongs to, using `{target}`.

If `{target}` is `Drop`:
- The type allocates and solely owns heap memory released by an explicit
  `*_free` / `*_destroy`. Implement `Drop` so that cleanup runs automatically.
- Turn the `extern "C"` `*_free` / `*_destroy` into a thin
  `unsafe {{ drop(Box::from_raw(p)) }}` (free the owned boxes/collections via `Drop`).
- DELETE the now-redundant INTERNAL manual `free` calls and the `goto cleanup` /
  error-cleanup boilerplate that `Drop` subsumes.
- Keep the allocator. Memory that was allocated through caller-supplied
  functions (a config's `mem_alloc` / `mem_calloc` / `mem_free`) stays allocated
  and freed through them, the type itself included: `Drop` calls the stored free
  function, and the type is NOT moved to `Box`. Use `Box` only for memory that
  was allocated with plain `malloc` / `calloc`.
- If the type links to further nodes and some functions free a SINGLE node (a
  remove, an iterator remove), clear that node's link before dropping it, so
  `Drop` frees only that node. Check every function that frees one.
- If every field the type owns is already a std collection or another `Drop`
  type, it needs no `Drop` of its own: change nothing and decline as moot.

If `{target}` is `Rc`:
- Replace the hand-rolled reference count (inc / dec and the free-at-zero) with
  `Rc` (or `Arc` if shared across threads); drop the manual count field and frees.

Rules:
- Do this ONLY when ownership is CLEAR: the type allocates and solely owns the
  memory and it is freed exactly once per instance. If aliasing or ownership is
  ambiguous (a pointer that may be freed on one path and escape on another), STOP
  and change nothing -- correctness here is a safety property. Other API
  functions freeing single nodes is not ambiguity when each node is freed once.
- Preserve the EXACT public API: every `extern "C"` / `#[no_mangle]` function keeps
  its signature and linkage (the `*_free` symbol stays, now a thin wrapper), and
  observable behavior is unchanged.
- Introduce NO new `unsafe` beyond the `extern "C"` / `Box::from_raw` boundary.
- This may touch EVERY site that frees the type; grep the crate for the `*_free` /
  `*_destroy` and the manual count to find them all.
- The crate MUST still compile. Run `cargo build` and fix any errors you introduce
  before finishing.
"""

MODULE = Abstraction(
    name="raii",
    kinds=("drop", "rc"),
    kind_target=_KIND_TARGET,
    kind_rows=_KIND_ROWS,
    detail=_DETAIL,
    whole_crate=True,
    transform_agentic=_TRANSFORM_AGENTIC,
    transform_single=None,
    examples=("cc_array", "arraylist", "chibicc"),
)
