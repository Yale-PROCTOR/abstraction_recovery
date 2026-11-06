# abstraction_recovery

A PROCTOR pipeline stage that replaces C-idiom data structures in a
C2Rust + CRAT translation with idiomatic Rust abstractions. It recovers a
minimal set of hand-written C idioms — std-collection data structures and
tagged-union `enum`s — through a pluggable backend (Claude Code, OpenCode, or
a single-shot OpenAI/GPT loop).

Covered idioms → Rust target (per the design doc, §3.1 "Abstraction Recovery"):

| C-idiom | family | Rust target |
| --- | --- | --- |
| growable/dynamic array, manual stack (LIFO) | containers | `Vec` |
| queue, deque, ring / circular buffer | containers | `VecDeque` |
| singly / doubly linked list | containers | `Vec` / `VecDeque` |
| hash table / hash map | containers | `HashMap` |
| hash set | containers | `HashSet` |
| priority queue / binary heap | containers | `BinaryHeap` |
| ordered / balanced-BST map (AVL, red-black, …) | containers | `BTreeMap` |
| ordered / balanced-BST set | containers | `BTreeSet` |
| growable char / byte buffer, string builder | containers | `Vec<u8>` |
| internal tagged union (`kind`/`type` + payload) | enums | data-carrying `enum` |

Which families to look for is **modular** (`config.abstractions`, default all),
and the container rows are the *common* mappings, not a closed set — a structure
that fits a different std collection is still reported, with the closest `kind`
and the real target named in its description. Memory pools, arenas, intrusive
and self-referential structures remain out of scope.

## What it does

Given a translated Rust crate (crat output, carrying `proctor.toml`), the
stage runs the steps below (the default `claude` backend is shown; `opencode`
and `llm` follow the same identify → transform → validate → repair flow):

1. **Analyze** — each active family's symbolic detector scans the crate and
   lists every place its idiom occurs, with no limit. These are hints for the
   next step, not decisions.
   Every prompt starts with the crate's **contract**, from `proctor.toml`. An
   executable (`target_kind = "executable"`) promises only what it reads,
   prints and returns, so no function signature, struct layout or node type is
   public. A library promises exactly its `api_functions`; any other function,
   even one CRAT marked `extern "C"`, is internal and may change its signature.
2. **Plan** — runs `claude` (read-only) to survey the crate, with the detector
   hints in the prompt. It judges every candidate, its own finds and every
   hint, against the families' tests and accepts or declines each one with a
   one-line reason. It declines a candidate only when a disqualifier clearly
   applies, such as no faithful std match (Bloom filter, memory
   pool/arena, intrusive structure), an API that hands out **pointers into
   internal nodes** (`*mut Node`, `->next`) or **exposes the raw backing
   store** (a `get_buffer`/`*_raw` accessor), or a candidate another one makes
   moot. A recovery that breaks a test vector is dropped at the gate, but a
   declined one is never tried, so when in doubt it accepts. Needing
   `unsafe` at the `extern "C"` boundary, such as calling a caller-supplied C
   comparator, is not a reason to decline. A candidate declined as moot names
   the one that subsumes it (`subsumed_by`); if that one isn't applied, the
   moot one is tried right after it and listed under `abstractions_revived`. The accepted candidates come back in the order to apply them:
   structure-level recoveries (containers, `tagged_union`, `generic`) before
   function-level ones (`result`, `option`, `drop`, `rc`), then by impact.
   Every candidate goes forward in that order; there is no candidate cap. The
   whole plan, declines and hints the reply left out included, is recorded as
   `plan` in the output metadata.
3. **Transform** — for each candidate, runs `claude` (may edit files and
   run `cargo`) to back the structure with its target collection
   (`Vec`/`VecDeque`/`HashMap`/…), **preserving the exact signatures and
   `#[no_mangle]`/`extern "C"` linkage** and observable behavior. It changes
   **only** that data structure's definition and its uses — other code is
   left untouched even if unidiomatic or unsafe (those belong to other
   stages, and it keeps each stage's metric delta cleanly attributable).
   Rules that hold for every family live in `abstractions/rules.py`; each
   family's transform template has a `@@RULES@@` slot they fill, so a new rule
   is one `Rule` added to `RULES`. One rule covers `unsafe`. In the code a
   recovery writes or changes, everything is safe Rust except the public API
   functions, whose C signatures can't change: they check for null, turn
   pointers into references once and call safe code. The `unsafe` the recovery
   makes unnecessary is removed, and calling a C callback the caller supplied is
   the only other `unsafe` allowed. Leftover C2Rust `unsafe` in code the
   recovery doesn't touch is left alone.
   Consecutive `result` or `option` candidates in the same file (up to
   `batch_size`) are transformed in one call, which costs less than a call
   each and lets `?` carry errors between them; the model declines a member
   with a `DECLINED: <function>: <reason>` line and recovers the rest.
   Every transform prompt lets the model decline: if the recovery can't be
   done without changing an `extern "C"` signature or the observable
   behavior, or an earlier candidate already replaced what this one names, it
   changes nothing and ends its reply with `DECLINED: <reason>`. A
   declined candidate, one whose transform changed nothing, and one whose
   function or type no longer appears in the crate (skipped without a call)
   are listed under `abstractions_declined`, not applied. With no candidate
   cap, a cost and a time budget bound the loop: before each candidate the
   stage checks that one more, as costly and as slow as the worst so far,
   still fits. When it doesn't, the rest of the plan is listed under
   `abstractions_not_attempted` with the `budget_stop` reason. After each
   applied candidate, the crate (without `target/`) is saved under
   `<artifacts_dir>/checkpoints/NN-<kind>-<function>/` and listed in
   `metadata.checkpoints`, so the pipeline's gate can verify each step and
   keep the longest run of steps that doesn't regress. The last checkpoint
   is the stage's output.
4. **Validate + repair** — `cargo build`; on failure, feed the compiler
   errors back to `claude` and retry, up to `max_repair_iterations`.
   Candidates are applied one at a time, each starting from the crate the
   previous ones left. A candidate that still doesn't build after its repairs,
   or that crashes the backend, is undone (the whole crate, since an agentic
   backend may edit several files) and listed under `abstractions_rejected`.
   The candidates already recovered are kept.
5. **Refine (optional)** — with `quality_gate = true`, a candidate that builds
   is checked by `quality.py`, and problems are sent back to the backend as a
   critique, up to `max_quality_iterations` times. It looks for a broken C
   API, a "facade" (a std collection adopted while
   the raw-pointer fields or `malloc`/`free` it replaces are still there), and
   added C allocation. It uses `diff_metrics` and `measure_unsafety` from the
   parent repo's `tools/` and `facade_signals` from this repo's `tools/`. A
   refine that breaks the build is undone. This is feedback only: proctor
   measures every stage's result itself, so the stage does not report a
   quality score.
6. **Fail-open** — if nothing is found, or nothing validates, the stage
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

Produces `rust_project`. Self-reports `models`, `usage`, and `prompts`, the
counts `candidates` / `applied` / `rejected` / `declined`, the `plan` (every
candidate with its `source`, `decision` and `reason`), and which candidates
were `abstractions_applied`, `abstractions_rejected`,
`abstractions_declined` (with the reason) and `abstractions_revived`. With
`quality_gate`, each applied candidate also lists its `refine_log`: the critique
behind every refine and whether it was kept or undone.

### Config

| key | default | meaning |
|---|---|---|
| `backend` | `"claude"` | identify/transform/repair engine: `claude` \| `opencode` \| `llm` |
| `abstractions` | all | families to look for: subset of `containers`, `enums`, `result`, `raii`, `generics` |
| `symbolic` | `true` | run the families' symbolic detectors (per family: `symbolic_<family>`) |
| `max_repair_iterations` | `3` | repair attempts per candidate |
| `identify_timeout_s` | `300` | seconds the plan call may take; a slower model needs more |
| `transform_timeout_s` | `900` (`llm`: `600`) | seconds one transform or repair call may take |
| `batch_size` | `8` | most same-file `result`/`option` candidates in one transform call |
| `quality_gate` | `false` | refine a candidate that builds with a critique from `quality.py` |
| `max_quality_iterations` | `2` | refine attempts per candidate |
| `residual_threshold` | unset | also refine while the touched files' `unsafe` score is above this |
| `max_usd` | `framework.budget.max_usd` | stop before a candidate that, costing as much as the costliest so far, would pass this |
| `time_budget_s` | stage timeout − 300 s | the same limit on time, leaving room for the final build |
| `on_give_up` | `"skip"` | `skip` = fail-open (forward input) \| `fail` |

## Implementation

`main.py` owns only the backend-independent orchestration (fail-open, the
copy → transform → validate → repair loop, the output envelope) and dispatches
to a **backend** chosen by `config.backend`:

- **`claude`** (default) — `claude_abstraction_recovery.py`, the Claude Code
  agentic CLI. The agent edits files and runs cargo itself.
- **`opencode`** — `opencode_abstraction_recovery.py`, an agentic **OpenAI/GPT**
  CLI (OpenCode). Same agentic contract as `claude` (the agent edits files and
  runs cargo), but on an OpenAI model, so it needs only `OPENAI_API_KEY`.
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

Agentic-only families (a whole-crate type migration, e.g. tagged-union →
`enum`) are declined by the single-shot `llm` backend; use `claude`/`opencode`
for those.

Shared, backend-independent pieces live in `common.py` — the candidate model,
the modular family registry (`abstractions/`) that assembles the kind→target
map and identify prompt, and `cargo build` validation — with the common
`{models, usage, prompts}` self-reporting extracted into `telemetry.py`.

## Requirements

- The `claude` backend needs `claude` (Claude Code CLI) on `PATH` and
  `ANTHROPIC_API_KEY`. The `opencode` backend needs the `opencode` CLI on
  `PATH` and `OPENAI_API_KEY`. The `llm` backend needs `OPENAI_API_KEY`.

## Sandbox

`claude` runs headless with **scoped** `--allowedTools`, not blanket
skip-permissions: the survey pass is read-only (`Read`/`Grep`/`Glob`);
transform/repair may `Edit`/`Write` files in the crate and run
`Bash(cargo *)` — nothing else. File tools are confined to the crate
directory, and any tool outside the list is auto-denied, so the stage
cannot run arbitrary shell or reach the network.
