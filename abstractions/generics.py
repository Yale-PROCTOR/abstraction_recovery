"""Generics family: hand-monomorphized C copies → one Rust generic core.

C lacks generics, so a container/algorithm is often hand-duplicated per element
type -- an `_int` copy, a `_double` copy, a `_<T>` copy -- each with parallel
`*_new`/`*_add`/`*_get`. Recover ONE generic core (`struct Array<T>` + a generic
`impl`); because `extern "C"` cannot be generic, the per-type entry points stay as
thin monomorphic wrappers that delegate to the core.

Reconciling several *non-identical* copies into a generic needs semantic judgment,
so this family is agentic-only (`whole_crate=True`, `transform_single=None`).
Byte-identical duplicates are a mechanical dedup that belongs in CRAT, not here --
this family only handles the near-duplicate reconciliation.
"""

from __future__ import annotations

from .base import Abstraction

_KIND_TARGET = {"generic": "generics"}

_KIND_ROWS = (
    "  - several near-duplicate copies of one type/fn differing only by element "
    "type -> generic (one Generic<T>)\n"
)

_DETAIL = """\
GENERICS (kind `generic`): the crate hand-monomorphizes one type or function into
SEVERAL structurally-parallel copies that differ only by a concrete element type
(e.g. an `_int` / `_double` / `_<T>` copy of the same struct, with parallel
`*_new` / `*_add` / `*_get`). Report the representative copy (one of the family's
core functions / types).

Report it only when there are 2+ copies that are the SAME logic differing by type.
DECLINE if there is only one copy (nothing to unify), if the copies are
byte-identical duplicates (a mechanical dedup that belongs in CRAT, not a semantic
recovery), or if a copy actually diverges in behavior (not a true monomorphization)."""

# Agentic-only (reconciling copies across the crate). Takes {function} {file}
# {target}; no single-shot variant.
_TRANSFORM_AGENTIC = """\
In this Rust crate (C2Rust+CRAT output), the type/function that `{function}` in
`{file}` belongs to appears as SEVERAL hand-monomorphized copies differing only by
a concrete element type (one copy per type -- an `_int`, a `_double`, ...).
Unify them into ONE generic core.

Rules:
- Define a single generic type / function -- `struct Array<T>` with free
  functions, or `fn foo<T>(...)` -- that captures the shared logic once. Introduce
  no methods or `impl` blocks; decline if free functions cannot express it.
- Keep EVERY `extern "C"` / `#[no_mangle]` symbol: because `extern "C"` cannot be
  generic, each concrete per-type function stays as a THIN wrapper that calls the
  generic core at the right `T`. Callers and the public API do NOT change.
- Only unify copies that are genuinely the SAME logic differing by element type; if
  a copy diverges in behavior, leave it alone. Byte-identical duplicates are a
  mechanical dedup handled elsewhere -- here, reconcile the near-duplicates.
- Preserve observable behavior.
- This touches every copy and its callers; grep the crate to find them all.
- Loops over the old structure are uses of it: rewrite each one to iterate the
  collection (`for x in &values`), not an index or link walk over its accessors.
@@RULES@@
- The crate MUST still compile. Run `cargo build` and fix any errors you introduce
  before finishing.
"""

MODULE = Abstraction(
    name="generics",
    kinds=("generic",),
    kind_target=_KIND_TARGET,
    kind_rows=_KIND_ROWS,
    detail=_DETAIL,
    whole_crate=True,
    transform_agentic=_TRANSFORM_AGENTIC,
    transform_single=None,
    examples=("generic_foreach",),
)
