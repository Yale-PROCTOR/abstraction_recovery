# detect_result_sentinels

Detection analyzer for the abstraction_recovery **`result`** family. Hand-written
for PROCTOR (no vendored code). Pure `syn` static analysis — it parses the crat
Rust and does **not** build the target crate.

## What it does
Enumerates C-style error-signalling functions and ranks them by pervasiveness:
- **status-enum returns** — a function whose return type is an error enum (an enum
  with an `*_OK` variant and `*_ERR*`/`*_FAIL*`/`*_INVALID*` variants, e.g.
  `cc_stat`) → `kind: "result"`;
- **nullable-pointer returns** — an `extern "C"` constructor (`*_new`/`*_create`/…)
  returning `*mut T` → `kind: "option"`.

Score = `call_sites * 3 + error_sites` (call-site count across the crate dominates;
internal `return` points break ties), so the **core, widely-called API** outranks a
one-off app-layer wrapper.

## Why
In a large error-code crate (Collections-C: `cc_stat` returned by hundreds of
functions) an LLM identify scan picks an arbitrary function and overlooks the core
API. This pass surfaces the high-impact error-returning functions deterministically,
to inject into the `result` family's identify as hints (as `tagged_union_finder`
does for enums).

## Usage
```
detect_result_sentinels --crate <crate_dir> [--limit N]
```
Emits a JSON array (highest score first) of `{file, function, kind, error_type,
extern_c, call_sites, error_sites, score}`. Fail-open by construction: unparsable
files are skipped.

## Status
Lives under the submodule (`stages/abstraction-recovery/tools/`) while the `result`
family is developed; may move to the shared parent `tools/` later. Not yet wired
into the stage's identify (standalone detection for now).
