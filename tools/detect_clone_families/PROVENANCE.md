# detect_clone_families

Detection analyzer for the abstraction_recovery **`generics`** family. Hand-written
for PROCTOR; pure `syn` static analysis (does not build the target crate).

## What it does
Clusters hand-monomorphized struct copies: groups structs that share the SAME field
names, and reports a group as a `generic` family when its members differ in field
**types** (the element type varies) — e.g. `array_int_t` / `array_double_t` /
`array_item_t_t` `{ data: *mut T, size, capacity }`. For each family it emits the
member types, the varying field(s), and the distinct element types (the type
parameter). Byte-identical duplicates (no varying field) are skipped — that is a
mechanical dedup for CRAT, not a semantic recovery.

Ranked largest-family-first. Emits JSON `{file, function, kind:"generic", members,
varying_fields, type_params, score}`.

## Why
An LLM identify scan may notice only one copy or miss that the copies form a family;
this enumerates the whole family (all members + the type parameter) deterministically
so the `generics` transform can unify them into one generic core.

## Usage
`detect_clone_families --crate <crate_dir> [--limit N] [--min-members M]`. Submodule
`tools/` for now (movable later); not yet wired into identify on this branch.
