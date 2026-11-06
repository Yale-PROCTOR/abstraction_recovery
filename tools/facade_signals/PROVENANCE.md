# facade_signals

Feedback analyzer for abstraction_recovery's refine step. Hand-written for
PROCTOR; pure `syn` static analysis (does not build the target crate).

## Why
A recovery can adopt a Rust abstraction on the surface while keeping the C
plumbing underneath: a `Vec` next to the `*mut Node` list it replaced, or a
`malloc`/`free` the collection should now own. That still builds and can still
pass the tests, so the build loop can't see it. These counts let `quality.py`
point the LLM at the leftovers.

## What it does
For each requested file, in both the input crate and the recovered crate, it
counts raw-pointer struct fields, `into_raw`/`from_raw` calls, `malloc`/`free`/
`calloc`/`realloc` calls and declarations, `*expr` dereferences, and `unsafe`
blocks, fns and impls, split by whether they sit inside a C-callable function
(`extern "C"` or exported). It also lists the std collections each version
uses, by type or by expression (`Vec::new()`, `vec![..]`), and which ones the
recovered file newly adopted.

## Scope / caveat
These are signals, not proofs. Some raw pointers are needed (a public C struct
still has to be laid out for C), and the `unsafe` split is by location only:
`unsafe` inside a C-callable function is not proven necessary, and `unsafe`
outside one can be required (a recovered `impl Drop` calls `Box::from_raw`).
So `quality.py` only uses them to write a critique, never to reject a recovery.

## Usage
`facade_signals --before <crate> --after <crate> [--files a.rs,b.rs]`, with
paths relative to the crate (default: every `.rs` file in `--after`). Prints
`{"files": {"<rel>": {"before": {..}|null, "after": {..}|null,
"newly_adopted": [..]}}}`. Used by `quality.assess`.
