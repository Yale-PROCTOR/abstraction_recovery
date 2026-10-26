"""Enums family: internal tagged unions (`kind`/`type` + payload) → data-carrying
Rust `enum` + `match`.

Unlike a container swap, this replaces the *type itself* and ripples across the
whole crate, so it is agentic-only (`whole_crate=True` → the single-shot `llm`
backend declines it). Viable when the tagged type is INTERNAL (not exposed across
`extern "C"`) — the normal case for an AST/IR/token node in an executable.

The deterministic finders that surface these (``tools/tagged_union_finder``,
``tools/void_ptr_finder``) are wired via ``common.find_tagged_unions``; this module
owns only the identify-prompt slice + metadata.
"""

from __future__ import annotations

from .base import Abstraction

_KIND_ROWS = (
    "  - internal tagged union (`kind`/`type` + payload)  -> tagged_union (enum)\n"
)

_DETAIL = """\
A TAGGED UNION (kind `tagged_union`) is a struct with an enum discriminant field
(`kind`, `type`, `tag`, ...) plus payload, dispatched on by `match x.kind` /
`if x.kind == ...` / a C `switch`, where different tag values use different
payload. This INCLUDES the common "fat struct" node idiom -- ONE struct with a
discriminant and MANY fields where each tag uses only a subset (typical of a
hand-written AST / IR / token node: a `*Kind` discriminant enum plus a struct
holding the union of all variants' fields) -- not only an explicit C `union`. It
recovers to a data-carrying Rust `enum` (one variant per tag, carrying that tag's
payload) + `match`.

Viability for a tagged union is judged ONLY by `extern "C"` exposure, NOT by
`pub`. C2Rust marks EVERY field and function `pub`, so `pub` is NOT a public
contract here and is NOT a reason to decline. Report the tagged union when it is
INTERNAL: no `extern "C"` / `#[no_mangle]` function takes or returns the type (by
value or pointer) in its signature. That is the normal case for an AST / IR /
token node in an executable -- the program is observed only through what it
prints, so the node type is free to change. DECLINE only if an `extern "C"` /
`#[no_mangle]` signature actually exposes the type, since a Rust enum cannot
preserve the fixed C struct layout a C caller would depend on."""

_IMPACT = """\
A pervasive tagged union -- e.g. an AST / IR / token node matched on all over the
crate -- is the HIGHEST-impact recovery there is, far above a small,
self-contained container (a lone hash map, buffer, or list used in one place). Do
NOT omit the pervasive structural recovery just because an easier, localized
container also qualifies: rank the high-impact one first and still report the easy
ones after."""

MODULE = Abstraction(
    name="enums",
    kinds=("tagged_union",),
    kind_target={"tagged_union": "enum"},
    kind_rows=_KIND_ROWS,
    detail=_DETAIL,
    impact_note=_IMPACT,
    whole_crate=True,
    examples=("chibicc", "circle_collide_lib", "aabb_lib"),
)
