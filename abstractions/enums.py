"""Enums family: internal tagged unions (`kind`/`type` + payload) → data-carrying
Rust `enum` + `match`.

Unlike a container swap, this replaces the *type itself* and ripples across the
whole crate, so it is agentic-only (`whole_crate=True` → the single-shot `llm`
backend declines it). Viable when the tagged type is internal, and also when the
public API exposes it: the C struct then stays at the boundary and is converted.

The deterministic finders that surface these (``tools/tagged_union_finder``,
``tools/void_ptr_finder``) are wired via ``common.find_tagged_unions``; this module
owns its identify-prompt slice, its transform prompt, and metadata.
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

C2Rust marks EVERY field and function `pub`, so `pub` is NOT a public contract
here and is NOT a reason to decline. When no public API function takes or returns
the type, it is free to change (the normal case for an AST / IR / token node in a
program). When a public function does, the type still recovers: the C struct stays
at the boundary, the function converts it to the enum on entry and back on exit,
and everything inside uses the enum. DECLINE only if the conversion cannot round-
trip: the caller keeps a pointer INTO the type across calls and reads or writes
its fields directly."""

_IMPACT = """\
A pervasive tagged union -- e.g. an AST / IR / token node matched on all over the
crate -- usually has far more impact than a small, self-contained container (a
lone hash map, buffer, or list used in one place). Do NOT omit a pervasive
recovery just because an easier, localized one also qualifies: rank by impact and
still report the easy ones after."""

# Agentic-only (whole-crate type migration); the single-shot llm backend declines
# `tagged_union` (transform_single=None + whole_crate=True). Takes {function} {file}.
_TRANSFORM_AGENTIC = """\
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
  prints / returns is unchanged. If a public signature takes or returns the
  tagged type, keep its C struct in that signature and convert at the boundary;
  never expose the enum across `extern "C"`.
- The enum + `match` should remove the raw-pointer / tag casts the old dispatch
  used.
@@RULES@@
- The crate MUST still compile. Run `cargo build` and fix any errors you
  introduce before finishing.
"""

MODULE = Abstraction(
    name="enums",
    kinds=("tagged_union",),
    kind_target={"tagged_union": "enum"},
    kind_rows=_KIND_ROWS,
    detail=_DETAIL,
    impact_note=_IMPACT,
    whole_crate=True,
    transform_agentic=_TRANSFORM_AGENTIC,
    transform_single=None,
    examples=("chibicc", "circle_collide_lib", "aabb_lib"),
)
