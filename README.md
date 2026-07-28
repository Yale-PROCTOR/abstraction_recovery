# abstraction_recovery

A PROCTOR pipeline stage that replaces C-idiom data structures in a
C2Rust + CRAT translation with idiomatic Rust abstractions, driven by the
**Claude Code** CLI. This is a minimal implementation: it recovers a
small, self-contained set of manual **dynamic arrays** into `Vec`.

## What it does

Given a translated Rust crate (crat output, carrying `proctor.toml`), the
stage:

1. **Identify** — runs `claude` (read-only) to survey the crate for a
   minimal set of functions implementing a C-style manual dynamic array
   (raw `*mut T` grown by hand, or an `stb_ds` `arr*` push/delete/free
   pattern on a function-local array) that could become a `Vec` without
   changing the crate's `extern "C"` API. Returns a JSON candidate list.
2. **Transform** — for each candidate, runs `claude` (may edit files and
   run `cargo`) to rewrite the function using `std::vec::Vec`
   (`push`/`remove`/`swap_remove`, …), **preserving the exact signature
   and `#[no_mangle]`/`extern "C"` linkage** and observable behavior.
3. **Validate + repair** — `cargo build`; on failure, feed the compiler
   errors back to `claude` and retry, up to `max_repair_iterations`.
4. **Fail-open** — if nothing is found, or nothing validates, the stage
   reports `skipped` (default) and the orchestrator forwards the input
   crate unchanged, so recovery can never sink a run. `on_give_up =
   "fail"` instead reports a failure (for measuring success rate).

The stage never sees the test vectors: its only internal check is
`cargo build`. Authoritative correctness is judged independently by the
pipeline's per-stage vector verification.

## Contract

Invoked as `python3 main.py --input <envelope.json> --output <out.json>`.

| input | requirement |
|---|---|
| `rust_project` | required (crat output with `proctor.toml`) |
| `c_project` | optional (original C, prompt reference) |
| `test_package` | optional |

Produces `rust_project`. Self-reports `models`, `usage`, and `prompts`.

### Config

| key | default | meaning |
|---|---|---|
| `max_candidates` | `1` | max data structures to attempt (minimal) |
| `max_repair_iterations` | `3` | LLM repair attempts per candidate |
| `on_give_up` | `"skip"` | `skip` = fail-open (forward input) \| `fail` |

## Requirements

- `claude` (Claude Code CLI) on `PATH`, and `ANTHROPIC_API_KEY` in the
  environment.

## Sandbox

`claude` runs headless with **scoped** `--allowedTools`, not blanket
skip-permissions: the survey pass is read-only (`Read`/`Grep`/`Glob`);
transform/repair may `Edit`/`Write` files in the crate and run
`Bash(cargo *)` — nothing else. File tools are confined to the crate
directory, and any tool outside the list is auto-denied, so the stage
cannot run arbitrary shell or reach the network.
