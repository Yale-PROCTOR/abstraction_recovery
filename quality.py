"""Feedback for the LLM's refine step (opt-in via ``quality_gate``).

After a candidate builds, a recovery can still be poor: it may keep the C
plumbing the new abstraction makes unnecessary, break the C API, or edit files
it had no reason to touch. This module measures the just-recovered crate against
the stage's input and turns what it finds into a critique the backend can act
on. It only feeds the refine loop: proctor measures every stage's result itself,
so nothing here is reported as the stage's score.

The stage runs in its own venv and cannot import ``proctor``, so it shells the
tools by path through ``common._finder_bin``: ``diff_metrics`` (files changed,
exported ABI) and ``measure_unsafety`` from the parent repo's ``tools/``, and
``facade_signals`` from this stage's ``tools/``.

Fail-open: if a tool is missing or errors, ``assess`` returns a report with
``available=False``; it never critiques and never triggers a refine.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import common


@dataclass
class FileSignals:
    """One touched file: residual ``unsafe`` and facade signals, before and after."""

    file: str
    residual_unsafe: int = 0
    base_unsafe: int = 0
    before: dict[str, Any] = field(default_factory=dict)
    after: dict[str, Any] = field(default_factory=dict)
    newly_adopted: list[str] = field(default_factory=list)

    def count(self, side: str, key: str) -> int:
        return int((self.before if side == "before" else self.after).get(key, 0) or 0)

    @property
    def plumbing(self) -> int:
        """Raw-pointer fields + malloc/free left in the recovered file."""
        return self.count("after", "raw_ptr_fields") + self.count(
            "after", "malloc_free"
        )

    @property
    def is_facade(self) -> bool:
        """A collection was adopted, yet the C plumbing it replaces is still there."""
        return bool(self.newly_adopted) and self.plumbing > 0

    @property
    def added_alloc(self) -> bool:
        return self.count("after", "malloc_free") > self.count("before", "malloc_free")

    @property
    def added_unsafe(self) -> int:
        return max(
            0,
            self.count("after", "unsafe_outside_boundary")
            - self.count("before", "unsafe_outside_boundary"),
        )


@dataclass
class QualityReport:
    available: bool = True
    touched_files: list[str] = field(default_factory=list)
    #: touched files other than the candidate's own file
    wandering_files: list[str] = field(default_factory=list)
    abi_removed: list[str] = field(default_factory=list)
    abi_changed: list[str] = field(default_factory=list)
    #: crate types passed by value whose layout changed (C sees those)
    abi_layouts: list[str] = field(default_factory=list)
    files: list[FileSignals] = field(default_factory=list)

    @property
    def residual_unsafe(self) -> int:
        return sum(f.residual_unsafe for f in self.files)

    @property
    def net_unsafe(self) -> int:
        return sum(f.residual_unsafe - f.base_unsafe for f in self.files)

    def needs_repair(self, *, residual_threshold: int | None = None) -> bool:
        """Refine when the recovery broke the C API, wandered into other files,
        left a facade, or added C allocation; or when the residual ``unsafe``
        exceeds an explicit threshold.

        Not triggers on their own: the residual ``unsafe`` (the amount the C
        boundary needs is unknown) and new ``unsafe`` outside the ``extern "C"``
        functions (a recovered ``impl Drop`` needs ``Box::from_raw``, for
        example). That location count is a heuristic, so it is only mentioned
        in a critique something else triggered."""
        if not self.available:
            return False
        if self.abi_removed or self.abi_changed or self.abi_layouts:
            return True
        if self.wandering_files:
            return True
        if any(f.is_facade or f.added_alloc for f in self.files):
            return True
        return (
            residual_threshold is not None and self.residual_unsafe > residual_threshold
        )

    def render_critique(self) -> str:
        lines: list[str] = []
        if self.abi_removed:
            lines.append(
                f"- These exported functions were removed: {', '.join(self.abi_removed)}. "
                "Restore them; C code calls them."
            )
        if self.abi_changed:
            lines.append(
                f"- These exported functions changed signature: {', '.join(self.abi_changed)}. "
                "Restore the original parameter and return types exactly."
            )
        if self.abi_layouts:
            lines.append(
                f"- These types are passed to or from C by value and their layout "
                f"changed: {', '.join(self.abi_layouts)}. Restore their fields, field "
                "order and #[repr]."
            )
        for f in self.files:
            if f.is_facade:
                lines.append(
                    f"- `{f.file}` now uses {', '.join(f.newly_adopted)}, but still has "
                    f"{f.count('after', 'raw_ptr_fields')} raw-pointer struct field(s) and "
                    f"{f.count('after', 'malloc_free')} malloc/free call(s) or declaration(s). "
                    "If the collection now owns the data, remove the old pointer plumbing "
                    "and manual allocation."
                )
            if f.added_alloc:
                lines.append(
                    f"- `{f.file}` has more malloc/free than before "
                    f"({f.count('before', 'malloc_free')} -> {f.count('after', 'malloc_free')}). "
                    "Let Rust own that memory instead."
                )
            if f.added_unsafe:
                lines.append(
                    f"- `{f.file}` has {f.added_unsafe} more `unsafe` block(s) or fn(s) "
                    'outside the `extern "C"` functions than before. Keep only the ones '
                    "that are needed."
                )
        if self.wandering_files:
            lines.append(
                f"- These files were edited but are not part of the target: "
                f"{', '.join(self.wandering_files)}. Undo changes that the recovery does "
                "not need."
            )
        if not lines:
            return ""
        header = (
            "The recovery builds, but has these problems. Fix them, keep the crate "
            "compiling, and keep its behavior identical:"
        )
        footer = (
            f"Residual `unsafe` in the touched file(s) is {self.residual_unsafe} "
            f"({self.net_unsafe:+d} vs the input)."
        )
        return "\n".join([header, *lines, footer])


def _json_tool(name: str, args: list[str], timeout_s: int = 300) -> Any:
    """Run tool ``name`` and parse its JSON, or None if it's unavailable or fails."""
    binp = common._finder_bin(name)
    if binp is None:
        return None
    try:
        proc = subprocess.run(
            [str(binp), *args], capture_output=True, text=True, timeout=timeout_s
        )
        if proc.returncode != 0:
            return None
        return json.loads(proc.stdout)
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError):
        return None


def _file_unsafe(crate: Path, rel: str) -> int:
    path = crate / rel
    if not path.is_file():
        return 0
    stats = _json_tool("measure_unsafety", ["--file", str(path)], timeout_s=120)
    return int(stats.get("unsafe_score", 0)) if isinstance(stats, dict) else 0


def assess(
    src_crate: Path, dst_crate: Path, candidate_file: str | None = None, **_: Any
) -> QualityReport:
    """Measure ``dst_crate`` (after a candidate) against ``src_crate`` (the stage
    input), over the files the recovery touched."""
    diff = _json_tool(
        "diff_metrics", ["--before", str(src_crate), "--after", str(dst_crate)]
    )
    if not isinstance(diff, dict):
        return QualityReport(available=False)
    touched = [str(f) for f in diff.get("touched_files", [])]
    rs_touched = [f for f in touched if (dst_crate / f).is_file()]
    signals = _json_tool(
        "facade_signals",
        [
            "--before",
            str(src_crate),
            "--after",
            str(dst_crate),
            "--files",
            ",".join(rs_touched),
        ],
    )
    if not isinstance(signals, dict):
        return QualityReport(available=False)

    files: list[FileSignals] = []
    for rel in rs_touched:
        s = signals.get("files", {}).get(rel, {})
        files.append(
            FileSignals(
                file=rel,
                residual_unsafe=_file_unsafe(dst_crate, rel),
                base_unsafe=_file_unsafe(src_crate, rel),
                before=s.get("before") or {},
                after=s.get("after") or {},
                newly_adopted=list(s.get("newly_adopted", [])),
            )
        )
    abi = diff.get("abi", {})
    return QualityReport(
        available=True,
        touched_files=touched,
        wandering_files=[f for f in touched if candidate_file and f != candidate_file],
        abi_removed=list(abi.get("removed", [])),
        abi_changed=[str(c.get("name", "")) for c in abi.get("changed", [])],
        # Without the C headers the stage cannot tell which pointed-to types C
        # reads, so it only critiques layout changes C is certain to see.
        abi_layouts=[
            str(t.get("name", ""))
            for t in abi.get("types_changed", [])
            if t.get("by_value") and t.get("kind") == "layout"
        ],
        files=files,
    )
