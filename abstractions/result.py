"""Error-handling family: C out-of-band error signalling → Rust `Result` / `Option`.

C signals failure with a status/enum code (an `*_OK`/`*_ERR*` enum, `0`/`-1`, errno)
that callers branch on, or with a nullable `*mut` return that callers null-check.
Recover the INTERNAL logic to `Result<T, E>` (threaded with `?`) / `Option`, and
convert back to the exact C code / raw pointer at the `extern "C"` boundary — so the
public signature and observable return values are unchanged.

Per-function and boundary-preserving, so it is single-shot (`llm`) feasible as well
as agentic (`whole_crate=False`). Cross-function `?` propagation is a later refinement.
"""

from __future__ import annotations

from .base import Abstraction

_KIND_TARGET = {"result": "Result", "option": "Option"}

_KIND_ROWS = """\
  - C status-code enum returned + checked (`!= OK` / `!= 0`)     -> result   (Result)
  - nullable `*mut` return (`return NULL` / `== NULL` checks)     -> option   (Option)
"""

_DETAIL = """\
ERROR HANDLING (kinds `result`, `option`): C code signals failure out-of-band --
a status enum (an `*_OK` success + `*_ERR*` failure codes, or `0`/`-1`/errno) returned and
checked by callers, or a pointer that may be `NULL` with callers null-checking.
Recover the INTERNAL logic to `Result<T, E>` (threaded with `?`) / `Option`,
converting back to the exact C code or raw pointer at the `extern "C"` boundary
so the public signature and observable return values are unchanged. Report the
representative function (one that returns the status code / the nullable pointer).

Report it only when the recovery stays INTERNAL -- the code/pointer remains the
`extern "C"` return. DECLINE if the status value is itself the observable contract
in a way a `Result` cannot reproduce at the boundary, or if the "error code" is
really a normal data return rather than a success/failure signal. Also decline
when there is nothing to collapse: a single check-and-return, with no chain of
checks, no `goto cleanup` ladder and no Rust caller that could use `?`."""

_TRANSFORM_AGENTIC = """\
In this Rust crate (C2Rust+CRAT output), recover idiomatic error handling in
`{function}` in `{file}` -- replace C-style error signalling with `{target}`
(Result or Option) INTERNALLY, while preserving the `extern "C"` boundary.

Rules:
- Status / enum error codes (an `*_OK`/`*_ERR*` enum, `0`/`-1`, errno): use
  `Result<T, E>` for the internal logic -- build `Ok`/`Err`, propagate with `?`
  instead of manual `if (rc != OK) return rc;` chains, and collapse `goto cleanup`
  ladders. At the `extern "C"` boundary convert the `Result` back to the EXACT C
  code / value the signature returns.
- Nullable `*mut` returns that callers null-check: use `Option<_>` internally and
  convert to the raw pointer / null at the boundary.
- The public `extern "C"` / `#[no_mangle]` signature and the observable return
  values do NOT change.
- Shape: move the logic into a private function that returns `Result<T, E>` /
  `Option<T>` (safe, per the rule on `unsafe` below), and make the public
  function a thin wrapper that converts it back to the C code. Editable Rust
  callers in this crate call the private function and use `?`, not the public
  one. An internal function can simply return `Result` except `main_0`, which
  keeps its original signature and converts back at that boundary. Leave `main`
  unchanged.
  Do NOT wrap a body in an immediately-called closure (`(|| {{ ... }})()`), and
  write guards as `if bad {{ return Err(e); }}`, not
  `cond.then_some(()).ok_or(e)?`.
- Prefer `?` and safe combinators (`ok_or`, `map`, `and_then`) over manual
  branching.
- Change ONLY this function and the private helpers it owns; leave unrelated code
  byte-for-byte unchanged, and do not alter any other `extern "C"` signature.
@@RULES@@
- The crate MUST still compile. Run `cargo build` and fix any errors you introduce
  before finishing.
"""

_TRANSFORM_SINGLE = """\
Recover idiomatic error handling in `{function}` in `{file}`: replace C-style
error signalling with `{target}` (Result/Option) in the function's INTERNAL logic,
preserving the `extern "C"` boundary.

Rules:
- Status/enum codes (an `*_OK`/`*_ERR*` enum, `0`/`-1`, errno): use `Result<T, E>`
  internally, propagate with `?`, collapse `goto cleanup` ladders; convert back to
  the EXACT C code at the boundary. Nullable `*mut` returns + null checks: use
  `Option` internally, convert to raw/null at the boundary.
- The public `extern "C"` signature and observable return values do NOT change.
- Shape: move the logic into a private function that returns `Result<T, E>` /
  `Option<T>` (safe, per the rule on `unsafe` below), and make the public
  function a thin wrapper that converts it back to the C code. Editable Rust
  callers in this crate call the private function and use `?`, not the public
  one. An internal function can simply return `Result` except `main_0`, which
  keeps its original signature and converts back at that boundary. Leave `main`
  unchanged.
  Do NOT wrap a body in an immediately-called closure (`(|| {{ ... }})()`), and
  write guards as `if bad {{ return Err(e); }}`, not
  `cond.then_some(()).ok_or(e)?`.
- Prefer `?` / safe combinators.
- Change ONLY this function and its private helpers.
@@RULES@@
- The file MUST still compile as part of the crate.

Current contents of `{file}`:
```rust
{content}
```

Output the COMPLETE rewritten contents of `{file}` and NOTHING else.
"""

MODULE = Abstraction(
    name="result",
    kinds=("result", "option"),
    kind_target=_KIND_TARGET,
    kind_rows=_KIND_ROWS,
    detail=_DETAIL,
    whole_crate=False,
    transform_agentic=_TRANSFORM_AGENTIC,
    transform_single=_TRANSFORM_SINGLE,
    examples=("cc_array", "cc_hashtable_lib", "avl"),
)
