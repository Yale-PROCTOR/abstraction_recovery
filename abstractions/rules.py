"""Rules every transform prompt carries, whatever the family.

A family's transform template says WHAT to recover; these rules say how every
recovery must behave. Each family template has one ``@@RULES@@`` line, where
``render`` puts the rules in ``RULES`` order. To add a rule, define a ``Rule``
and add it to ``RULES``; no template changes.

Rule text is formatted with the template, so it may use ``{function}``,
``{file}`` and ``{target}``, and must write literal braces as ``{{ }}``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    """One rule for every transform prompt.

    ``agentic`` is the text for the agentic backends (claude, opencode), which
    edit the crate in place; ``single`` is the text for the single-shot ``llm``
    backend, which returns the whole file (None: the same as ``agentic``).
    ``batch_only`` rules appear only when one call transforms several
    functions."""

    name: str
    agentic: str
    single: str | None = None
    batch_only: bool = False


RECOVERY_BOUNDARIES = Rule(
    name="recovery-boundaries",
    agentic="""\
- RECOVERY BOUNDARIES. These restrictions take precedence over every recovery,
  refinement and repair goal, including removing unsafe code:
  - Introduce no source-authored methods, associated functions or `impl` blocks,
    including manual trait implementations. Express recovered operations and
    conversions as free functions. Standard-library methods remain usable.
  - Preserve every original `main` function exactly: its body, signature,
    attributes, name and module/file location. Keep the names, paths and callable
    interfaces referenced by unchanged `main` compatible with it.
  - Preserve every original `main_0` signature exactly, including its name,
    visibility, safety qualifier, ABI, generics, parameters and return type.
    Keep types referenced by that signature unchanged in meaning. Its body may
    recover internally through free helpers, converting back to the original
    interface before returning.
  - Compare against the original stage input, not a previous recovery or repair.
    Restore any earlier violation of these boundaries when refining or repairing.

""",
)


SAFE_INSIDE = Rule(
    name="safe-inside",
    agentic="""\
- SAFE INSIDE, PRESERVE ENTRYPOINTS. This is about the code this recovery
  writes or changes; leftover C2Rust `unsafe` in code it doesn't touch stays as
  it is. Preserve `main` and the complete `main_0` signature as required above.
  In other code the goal is safe Rust everywhere except the public API:
  - Handle raw pointers at the public API boundary or inside the preserved
    `main_0` interface: check for null, turn each pointer into a reference or
    value once, and call safe free functions.
  - Every other internal function you write or change, and the logic you move
    out of a public function or `main_0`, is safe Rust: it takes references
    (`&T`, `&mut T`), slices and owned values, not raw pointers, and is not an
    `unsafe fn`.
  - Remove the `unsafe` the recovery makes unnecessary: pointer walks, offset
    arithmetic and manual allocation of what the new abstraction now owns.
  - The only other `unsafe` allowed is calling a function pointer the C caller
    supplied (a comparator, a hash or free callback); wrap it in one small helper
    (a free function or a closure).
""",
)

KEEP_API = Rule(
    name="keep-api",
    agentic="""\
- KEEP THE API, CHANGE THE INSIDE. A type the public API takes or returns keeps
  its exact C layout, but only at the boundary: each public function converts the
  C value to the idiomatic type on entry through a small free helper and back on
  exit, and everything inside works on the idiomatic type.
  Recover as much of the inside as the API allows; an exposed type is a reason
  to convert at the boundary, not to stop.
""",
)

MEMORY_SAFE = Rule(
    name="memory-safe",
    agentic="""\
- NO NEW MEMORY ERRORS. The code you write or change must not free twice, use
  after free, leak, or mix allocators. Every allocation it touches has exactly
  one owner and is released exactly once:
  - Once a Rust type owns a value (`Box`, `Vec`, `String`, a struct whose fields
    do), its drop releases it: delete the manual `free` of it, and never also
    `free`, `drop_in_place` or `Box::from_raw` it. `drop_in_place(p)` followed by
    `Box::from_raw(p)` drops the value twice.
  - Each pointer from `Box::into_raw` goes back through `Box::from_raw` once, in
    the one function that releases it. Memory from `malloc`/`calloc`/`strdup` is
    released with `free`, and memory from `Box`/`Vec` by Rust, never the other.
  - Nothing reads a value, its fields, or a pointer into it (an element, a node)
    after it is freed or dropped, and no raw pointer into a `Vec` or `VecDeque` is
    kept across a call that may move its buffer (`push`, `insert`, `remove`).
  - Before you finish, follow each allocation in the code you changed from where
    it is created to where it is released, on the normal and the error paths.
""",
)

C_VARARGS = Rule(
    name="c-varargs",
    agentic="""\
- C VARIADIC CALLS TAKE EXACT C TYPES. A call to a C variadic function
  (`printf`, `fprintf`, `snprintf`, ...) is not type-checked: an argument of the
  wrong type compiles and prints garbage. Pass each argument as the value and C
  type its format expects: dereference what an iterator yields (`*val`, not
  `val`, for `%d`), cast to the format's type (`as i32`, `as i64`, `as f64`),
  and pass a C string pointer, never a Rust reference or `String`, for `%s`.
""",
)

#: one call for several functions (``common.batch_candidate``); the agentic reply
#: declines members one by one (``common.declined_members``).
BATCH = Rule(
    name="batch",
    agentic="""\
- `{function}` names several functions. Recover each one in this pass, and
  propagate with `?` where one calls another. Leave any that doesn't fit
  unchanged and end your reply with one line for each:
  `DECLINED: <function>: <one-line reason>`.
""",
    single="""\
- `{function}` names several functions: recover each one in this file, and leave
  any that doesn't fit unchanged.
""",
    batch_only=True,
)

#: the way out when a candidate can't be recovered; ``common.decline_reason``
#: reads the line back from the reply.
DECLINE = Rule(
    name="decline",
    agentic="""\
- Decline only if the recovery can't be done without changing an `extern "C"`
  signature or the observable behavior, would violate RECOVERY BOUNDARIES, or an
  earlier recovery already replaced or removed what `{function}` names. A
  partial recovery within those boundaries beats none. To decline,
  change NOTHING and end your reply with one line: `DECLINED: <one-line reason>`.
""",
    single="""\
- Decline only if the recovery can't be done without changing an `extern "C"`
  signature or the observable behavior, would violate RECOVERY BOUNDARIES, or an
  earlier recovery already replaced or removed what `{function}` names. A
  partial recovery within those boundaries beats none. To decline,
  reply with ONLY one line instead of the file: `DECLINED: <one-line reason>`.
""",
)

RULES: tuple[Rule, ...] = (
    RECOVERY_BOUNDARIES,
    SAFE_INSIDE,
    KEEP_API,
    MEMORY_SAFE,
    C_VARARGS,
    BATCH,
    DECLINE,
)

#: the line in each family's transform template that the rules replace
SLOT = "@@RULES@@\n"


def render(*, single: bool, batch: bool, skip: tuple[str, ...] = ()) -> str:
    """The rules for one transform prompt: the single-shot or agentic text, with
    the batch-only rules only for a batch, and without the rules named in
    ``skip``."""
    return "".join(
        (r.single if single and r.single is not None else r.agentic)
        for r in RULES
        if (batch or not r.batch_only) and r.name not in skip
    )


def fill(
    template: str, *, single: bool, batch: bool, skip: tuple[str, ...] = ()
) -> str:
    """``template`` with its ``@@RULES@@`` line replaced by the rules."""
    if template.count(SLOT) != 1:
        raise ValueError("a transform template needs exactly one @@RULES@@ line")
    return template.replace(SLOT, render(single=single, batch=batch, skip=skip))
