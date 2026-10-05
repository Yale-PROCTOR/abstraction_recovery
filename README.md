# abstraction_recovery

A PROCTOR pipeline stage that replaces C-idiom data structures in a
C2Rust + CRAT translation with idiomatic Rust abstractions, driven by the
**Claude Code** CLI. It recovers a minimal set of hand-written C data
structures into Rust standard-library collections.

Covered data structures → Rust target (per the design doc, §3.1
"Abstraction Recovery"):

| C-idiom data structure | Rust target |
| --- | --- |
| growable/dynamic array, manual stack (LIFO) | `Vec` |
| queue, deque, ring / circular buffer | `VecDeque` |
| singly / doubly linked list | `Vec` / `VecDeque` |
| hash table / hash map | `HashMap` |
| hash set | `HashSet` |
| priority queue / binary heap | `BinaryHeap` |
| ordered / balanced-BST map (AVL, red-black, …) | `BTreeMap` |
| ordered / balanced-BST set | `BTreeSet` |

(Memory pools, arenas, intrusive and self-referential structures — also in
the design doc — are out of scope for this std-collection mapping.)

## What it does

Given a translated Rust crate (crat output, carrying `proctor.toml`), the
stage:

1. **Identify** — runs `claude` (read-only) to survey the crate for a
   minimal set of well-contained hand-written data structures (from the
   table above) that a Rust std collection could replace without changing
   the crate's `extern "C"` API. It is a **strict judge** and rejects a
   candidate when the swap wouldn't be clean: no faithful std match (Bloom
   filter, memory pool/arena, intrusive/self-referential structure); an API
   that hands out **pointers into internal nodes** (`*mut Node`, `->next`)
   or **exposes the raw backing store** (a `get_buffer`/`*_raw` accessor, or
   an opaque type with only `struct_size` + a thin op set — the harness then
   reads its exact buffer/indices/capacity, which a std collection lays out
   differently); or a structure spread across several files. Each surviving
   candidate carries the target `kind` (`vec`, `vecdeque`, `hashmap`, …).
   Returns a JSON candidate list (`[]` when nothing qualifies).
2. **Transform** — for each candidate, runs `claude` (may edit files and
   run `cargo`) to back the structure with its target collection
   (`Vec`/`VecDeque`/`HashMap`/…), **preserving the exact signatures and
   `#[no_mangle]`/`extern "C"` linkage** and observable behavior. It changes
   **only** that data structure's definition and its uses — other code is
   left untouched even if unidiomatic or unsafe (those belong to other
   stages, and it keeps each stage's metric delta cleanly attributable).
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
| `backend` | `"claude"` | identify/transform/repair engine: `claude` \| `llm` |
| `max_candidates` | `1` | max data structures to attempt (minimal) |
| `max_repair_iterations` | `3` | repair attempts per candidate |
| `on_give_up` | `"skip"` | `skip` = fail-open (forward input) \| `fail` |

## Implementation

`main.py` owns only the backend-independent orchestration (fail-open, the
copy → transform → validate → repair loop, the output envelope) and dispatches
to a **backend** chosen by `config.backend`:

- **`claude`** (default) — `claude_abstraction_recovery.py`, the Claude Code
  agentic CLI. The agent edits files and runs cargo itself.
- **`llm`** — `llm_abstraction_recovery.py`, a single-prompt **OpenAI/GPT**
  loop: identify in one call, transform/repair as file-scoped single-shot
  calls driven by the shared cargo-build loop. Self-contained (stdlib
  `urllib`, no SDK). Because the model only sees the one file you hand it, it
  can't wander into tests, exhaust a turn budget, or edit unrelated files.
  Config: `llm_model` (or `OPENAI_MODEL` env, default `gpt-4o`),
  `llm_temperature` (optional), `llm_seed` (optional, best-effort
  reproducibility). Note: reasoning models such as `gpt-5.6` pin
  `temperature=1` and don't honor `seed` deterministically — rely on the
  pipeline gate, not the prompt, to keep borderline recoveries safe.

Shared, backend-independent pieces (candidate model, kind→collection map, the
identify prompt, `cargo build` validation) live in `common.py`.

## Requirements

- The `claude` backend needs `claude` (Claude Code CLI) on `PATH` and
  `ANTHROPIC_API_KEY`. The `llm` backend needs an API key for its provider.

## Sandbox

`claude` runs headless with **scoped** `--allowedTools`, not blanket
skip-permissions: the survey pass is read-only (`Read`/`Grep`/`Glob`);
transform/repair may `Edit`/`Write` files in the crate and run
`Bash(cargo *)` — nothing else. File tools are confined to the crate
directory, and any tool outside the list is auto-denied, so the stage
cannot run arbitrary shell or reach the network.
