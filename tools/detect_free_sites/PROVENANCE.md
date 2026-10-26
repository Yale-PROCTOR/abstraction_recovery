# detect_free_sites

Detection analyzer for the abstraction_recovery **`raii`** family. Hand-written for
PROCTOR; pure `syn` static analysis (does not build the target crate).

## What it does
Finds `Drop` candidates — a function that releases a heap object (name is
destructor-shaped `*_free`/`*_destroy`/`*_release`/… and/or its body calls
`free`/`dealloc`/`drop_in_place`/`*_destroy`) taking a `*mut T` — records the freed
type `T` and how many resources it releases, and ranks by `call_sites*3 +
free_sites` (pervasiveness first). Emits JSON `{file, function, kind:"drop", type,
extern_c, call_sites, free_sites, score}`, highest first.

## Scope / caveat
It surfaces the owning types to recover to `impl Drop`; it does **not** prove the
object is freed exactly once — that ownership-safety judgment is left to the LLM and
the planned dynamic malloc/free trace. Reference counting (`rc`) is not detected yet.

## Usage
`detect_free_sites --crate <crate_dir> [--limit N]`. Lives in the submodule
`tools/` for now (movable to the shared parent `tools/` later); not yet wired into
identify on this branch (the registry wiring lives on the result branch).
