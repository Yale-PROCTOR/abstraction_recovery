# abstraction_recovery

A PROCTOR pipeline stage that replaces C idioms in a C2Rust + CRAT translation
with the Rust abstractions they stand for: hand-written data structures become
std collections, status codes become `Result`, manual frees become `Drop`, and
so on. The work is done by an LLM through a pluggable backend (Claude Code,
OpenCode, or a single-shot OpenAI loop), guided by symbolic analyzers.

## What it recovers

Five families, each in its own module under `abstractions/`:

| family | C idiom | `kind` | Rust target |
| --- | --- | --- | --- |
| containers | growable array, manual stack | `vec` | `Vec` |
| | queue, deque, ring buffer | `vecdeque` | `VecDeque` |
| | hash table / hash set | `hashmap` / `hashset` | `HashMap` / `HashSet` |
| | priority queue, binary heap | `binaryheap` | `BinaryHeap` |
| | balanced BST map / set | `btreemap` / `btreeset` | `BTreeMap` / `BTreeSet` |
| | growable byte or char buffer | `bytebuf` | `Vec<u8>` |
| enums | tagged union (a `kind` field plus payload) | `tagged_union` | data-carrying `enum` |
| result | status code returned and checked | `result` | `Result` |
| | nullable pointer returned and null-checked | `option` | `Option` |
| raii | manual `*_free` / `*_destroy` of owned memory | `drop` | `Drop` |
| | hand-rolled reference count | `rc` | `Rc` / `Arc` |
| generics | copies of one type or function per element type | `generic` | a generic type or function |

The container rows are the common mappings, not a closed set: a structure that
fits another std collection is reported with the closest `kind` and its real
target in the description. `config.abstractions` picks which families to look
for (default: all).

Some structures are declined rather than recovered: intrusive structures (the
links live in the caller's type), memory pools and arenas, and structures whose
API hands out internal nodes or the raw backing buffer. A self-referential
structure that allocates and owns its own nodes is fine.

## The contract

Every prompt starts with what the crate promises to the outside, read from
`proctor.toml` (written by the CRAT adapter from the C project's headers):

- an **executable** promises only what it reads, prints and returns, so no
  function signature, struct layout or node type is public;
- a **library** promises exactly its `api_functions`, the functions declared in
  the C project's headers. Any other function, even one CRAT marked
  `extern "C"`, is internal and may change its signature.

Without this, every `extern "C"` function CRAT emitted would look public, and
internal helpers and node types would be treated as fixed.

## How it runs

The model plans once, then applies the plan one step at a time. The plan call
sees the whole crate and decides what to recover and in which order. Each step
is then its own model call on the crate as the previous steps left it, checked
by `cargo build` and saved as a checkpoint, so one bad step is undone without
losing the others.

1. **Analyze.** Each active family's symbolic analyzer (in `tools/`) scans the
   crate and lists every place its idiom occurs. These are hints, not
   decisions. Containers have no analyzer; the model finds them.
2. **Plan.** One read-only model call surveys the crate with the hints and
   returns a plan: every candidate, the model's own and the analyzers', accepted
   or declined with a one-line reason. It declines only when a disqualifier
   clearly applies, since a declined candidate is never tried. Needing `unsafe`
   to call a C callback the caller supplied is not a reason to decline.
   Accepted candidates come in the order to apply them, highest impact first:
   the recovery that removes the most C plumbing goes first, since it can make
   others unnecessary. The whole plan is recorded as `plan` in the output
   metadata.
3. **Transform.** Each accepted candidate is applied in plan order, in its own
   model call, starting from the crate the previous ones left. The family's prompt says what to
   recover; the rules in `abstractions/rules.py` say how every recovery must
   behave, chiefly:
   - **Safe inside, `unsafe` only at the API.** In the code a recovery writes or
     changes, everything is safe Rust except the public API functions, which
     check for null, turn pointers into references once and call safe code. The
     `unsafe` the recovery makes unnecessary is removed; calling a C callback
     the caller supplied is the only other `unsafe` allowed. C2Rust `unsafe` in
     code the recovery doesn't touch is left alone.
   - **Keep the API, change the inside.** A type the public API takes or
     returns keeps its C layout at the boundary; public functions convert it
     on entry and exit, and the inside works on the idiomatic type.
   - **No new memory errors.** No double free, use after free, leak or mixed
     allocators: each allocation has one owner and is released once.
   - **C variadic calls take exact C types.** Arguments to `printf`-style calls
     are passed as the value and C type the format expects.
   - **Decline when it can't be done.** If a recovery would change the public
     API or observable behavior, or an earlier recovery already removed its
     target, the model changes nothing and replies `DECLINED: <reason>`.

   Consecutive `result` or `option` candidates in the same file (up to
   `batch_size`) go in one call, which is cheaper and lets `?` carry errors
   between them; the model can decline single functions in the batch.
4. **Build and repair.** `cargo build`; on failure the compiler errors go back
   to the model, up to `max_repair_iterations` times. A candidate that still
   doesn't build, or that crashes the backend, is undone and listed under
   `abstractions_rejected`; the candidates already recovered are kept.
5. **Refine (optional).** With `quality_gate = true`, a candidate that builds is
   checked by `quality.py` for a broken C API, a "facade" (a std collection
   adopted while the raw pointers or `malloc`/`free` it replaces are still
   there) and added C allocation. Problems go back to the model as a critique,
   with the same rules as the transform, which win over a critique point, up
   to `max_quality_iterations` times. A refine that breaks the build is undone.
6. **Checkpoint.** After each applied step the crate (without `target/`) is
   saved to `<artifacts_dir>/checkpoints/NN-<kind>-<function>/`, so the
   pipeline's gate can verify each step and keep the longest run that doesn't
   regress. The last checkpoint is the stage's output.

Around this loop:

- **Tests the model writes are dropped.** After every transform, repair and
  refine, files the model added under `tests/`, `benches/` or `examples/` are
  deleted before anything checks the step, and listed under `tests_removed`.
  They aren't part of the recovery and would only add their own code to what
  the crate is measured on. A step that only added a test counts as changing
  nothing.

- **Nothing is skipped silently.** A candidate the model declines, whose
  transform changes nothing, or whose target an earlier step removed is listed
  under `abstractions_declined` with the reason.
- **A failed recovery doesn't lose what it covered.** When the plan declines a
  candidate because another recovery will cover it, it names that recovery in
  `subsumed_by`. If that recovery is then declined or rejected, the covered
  candidate is tried right after it and listed under `abstractions_revived`.
- **Cost and time are bounded.** Before each step the stage checks that one
  more step, as costly and as slow as the worst so far, still fits `max_usd`
  and `time_budget_s`. When it doesn't, the rest of the plan is listed under
  `abstractions_not_attempted` with the `budget_stop` reason.
- **Fail-open.** If nothing is applied or the result doesn't build, the stage
  reports `skipped` and the orchestrator forwards the input crate unchanged.
  `on_give_up = "fail"` reports a failure instead.

The stage never sees the test vectors; its only check is `cargo build`. The
pipeline verifies each stage's output against the vectors on its own.

## Inputs, outputs and config

Invoked as `python3 main.py --input <envelope.json> --output <out.json>`.

| input | requirement |
|---|---|
| `rust_project` | required: CRAT output with `proctor.toml` |
| `c_project` | optional; not read at present |
| `test_package` | optional; not read (vectors run at pipeline level) |

Produces `rust_project`. Alongside `models`, `usage` and `prompts`, it reports
the counts `candidates`, `applied`, `rejected` and `declined`, and in
`metadata`: `plan` (every candidate with its `source`, `decision` and
`reason`), `abstractions_applied`, `abstractions_rejected`,
`abstractions_declined`, `abstractions_revived`, `checkpoints`,
`tests_removed`, and, when the
budget stopped the loop, `abstractions_not_attempted` and `budget_stop`. With
`quality_gate`, each applied candidate also has a `refine_log`.

| key | default | meaning |
|---|---|---|
| `backend` | `"claude"` | `claude` \| `opencode` \| `llm` |
| `model` | `openai/gpt-5.6` | opencode's model (`provider/model`; a bare name gets `openai/`) |
| `llm_model` | `OPENAI_MODEL` env, else `gpt-4o` | the `llm` backend's model |
| `abstractions` | all | families to look for: any of `containers`, `enums`, `result`, `raii`, `generics` |
| `symbolic` | `true` | run the analyzers (per family: `symbolic_<family>`) |
| `batch_size` | `8` | most same-file `result`/`option` candidates in one call |
| `max_repair_iterations` | `3` | repair attempts per step |
| `quality_gate` | `false` | refine a step that builds, with a critique from `quality.py` |
| `max_quality_iterations` | `2` | refine attempts per step |
| `residual_threshold` | unset | also refine while the touched files' `unsafe` score is above this |
| `max_usd` | `framework.budget.max_usd` | cost budget for the stage |
| `time_budget_s` | stage timeout − 300 s | time budget, leaving room for the final build |
| `identify_timeout_s` | `300` | seconds the plan call may take; a slower model needs more |
| `transform_timeout_s` | `900` (`llm`: `600`) | seconds one transform or repair call may take |
| `on_give_up` | `"skip"` | `skip` forwards the input crate; `fail` reports a failure |

## Backends

`main.py` holds the backend-independent loop and dispatches on `config.backend`:

- **`claude`**: `claude_abstraction_recovery.py`, the Claude Code CLI. The agent
  edits files and runs `cargo` itself. Needs `claude` on `PATH` and
  `ANTHROPIC_API_KEY`.
- **`opencode`**: `opencode_abstraction_recovery.py`, the OpenCode CLI, with the
  same agentic contract on any model OpenCode supports. Needs `opencode` on
  `PATH`, plus the provider's key (`OPENAI_API_KEY` for `openai/…`; OpenCode's
  free `opencode/…` models need none). A provider error (no credits, quota used
  up) is reported as soon as OpenCode gives up, instead of waiting out the
  timeout. Errors the provider clears on its own are retried: "temporarily
  unavailable" after 30, 60 and 120 seconds, and "no credits remaining" (a
  top-up that hasn't arrived yet) once, after 60 seconds.
- **`llm`**: `llm_abstraction_recovery.py`, single-shot OpenAI calls over plain
  `urllib`: the plan in one call, then one file in and one file out per
  transform. Needs `OPENAI_API_KEY`. It can't do whole-crate migrations
  (`tagged_union`, `drop`/`rc`, `generic`), so it declines those families.
  Reasoning models such as `gpt-5.6` fix `temperature=1` and don't honor `seed`
  deterministically.

## Code layout

- `main.py`: the loop, budget, checkpoints and output envelope.
- `common.py`: prompt assembly (contract, hints, family templates, the agentic
  refine prompt), plan
  parsing, `cargo build` validation, the analyzer runners.
- `abstractions/`: one module per family (its identify-prompt slice, kinds and
  transform templates), `base.py` (the shared identify skeleton and data
  types), and `rules.py` (the rules every transform carries; each family
  template has a `@@RULES@@` slot for them, so a new rule is one `Rule` in
  `RULES`).
- `quality.py`: the refine critique, using `diff_metrics` and
  `measure_unsafety` from the parent repo's `tools/` and `facade_signals` from
  this repo's `tools/`.
- `tools/`: the symbolic analyzers (`tagged_union_finder` and `void_ptr_finder`
  for enums, `detect_result_sentinels`, `detect_free_sites`,
  `detect_clone_families`), `facade_signals`, and their shared
  `analyzer_common`.
- `telemetry.py`: the shared `models` / `usage` / `prompts` reporting.

## Sandbox

- `claude` runs with scoped `--allowedTools`: the plan call may only read
  (`Read`, `Grep`, `Glob`); transform and repair may also `Edit`/`Write` files in
  the crate and run `Bash(cargo *)`. Anything else is denied, so the stage
  can't run arbitrary commands or reach the network.
- `opencode` runs with an `opencode.json` in the crate that allows its tools
  inside the crate and `/tmp` and denies every other directory.
