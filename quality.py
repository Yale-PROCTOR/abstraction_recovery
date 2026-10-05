"""Stage-local recovery-quality assessor (the self-diagnostic critic).

The stage runs in its own isolated ``uv run --project`` venv and cannot import
``proctor.testing``, so this shells the vendored ``measure_unsafety`` and
``recovery_metrics`` BINARIES by path (found relative to the repo root). It is a
stdlib-only mirror of ``proctor/testing/recovery_quality.py``.

Fail-open: if the binaries are missing or error (e.g. not built in this
environment), ``assess`` returns an empty report with ``available=False`` — no
critique, ``needs_repair`` is False — so the stage never breaks on a missing
tool.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# stages/abstraction-recovery/quality.py -> repo root is parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[2]
_RM_BIN = (
    _REPO_ROOT
    / "tools"
    / "recovery_metrics"
    / "target"
    / "release"
    / "recovery_metrics"
)
_MU_BIN = (
    _REPO_ROOT
    / "tools"
    / "measure_unsafety"
    / "target"
    / "release"
    / "measure_unsafety"
)


@dataclass
class QualityReport:
    residual_unsafe: int = 0
    net_unsafe: int = 0
    facade_signal: int = 0
    non_boundary_unsafe: int = 0
    raw_derefs: int = 0
    touched_files: list[str] = field(default_factory=list)
    wandering_files: list[str] = field(default_factory=list)
    abi_changed: list[str] = field(default_factory=list)
    abi_removed: list[str] = field(default_factory=list)
    per_file: list[dict[str, Any]] = field(default_factory=list)
    available: bool = True

    def needs_repair(self, *, residual_threshold: int | None = None) -> bool:
        """Fire on any ideal-0 signal (retained C plumbing, a changed/dropped
        ABI signature, an edit outside the candidate), or residual over an
        explicit threshold. Residual alone is not a trigger (its floor — the
        `extern "C"` boundary — is unknown without a peer)."""
        if not self.available:
            return False
        if self.facade_signal > 0 or self.abi_changed or self.abi_removed:
            return True
        if self.wandering_files:
            return True
        if residual_threshold is not None and self.residual_unsafe > residual_threshold:
            return True
        return False

    def render_critique(self) -> str:
        lines: list[str] = []
        if self.abi_removed:
            lines.append(
                f'- {len(self.abi_removed)} `extern "C"`/`#[no_mangle]` function(s) '
                f"were DROPPED ({', '.join(self.abi_removed)}): restore them — the "
                "public API must be preserved exactly."
            )
        if self.abi_changed:
            lines.append(
                f'- {len(self.abi_changed)} `extern "C"` signature(s) changed '
                f"({', '.join(self.abi_changed)}): restore the ORIGINAL signatures "
                "byte-for-byte; callers must not notice."
            )
        for f in self.per_file:
            if f.get("malloc_free"):
                lines.append(
                    f"- `{f['file']}`: {f['malloc_free']} retained C allocation "
                    "call/decl (malloc/free/calloc/realloc) — remove them; the "
                    "collection owns its storage."
                )
            if f.get("raw_ptr_fields"):
                lines.append(
                    f"- `{f['file']}`: {f['raw_ptr_fields']} raw-pointer struct "
                    "field(s) — a std collection owns its elements by value; store "
                    "what you need in the element, not a raw pointer."
                )
        if self.wandering_files:
            lines.append(
                f"- edits outside the target data structure: "
                f"{', '.join(self.wandering_files)} — change only the one "
                "structure; leave other files unchanged."
            )
        if not lines:
            return ""
        if self.non_boundary_unsafe:
            lines.append(
                f"- {self.non_boundary_unsafe} `unsafe` block(s)/fn(s) OUTSIDE the "
                '`extern "C"` boundary — move that logic into safe code; only the '
                "boundary functions themselves should be unsafe."
            )
        if self.raw_derefs:
            lines.append(
                f"- {self.raw_derefs} raw-pointer dereference(s) (`*p`) — access "
                "elements through the collection's safe API (indexing/iteration) "
                "rather than dereferencing pointers."
            )
        header = (
            "The recovered code still keeps C-idiom plumbing a Rust std collection "
            "makes unnecessary. Fix these, keeping the crate compiling and the "
            "observable behavior identical:"
        )
        footer = (
            f"Residual `unsafe` across the touched file(s) is {self.residual_unsafe} "
            f"(net vs the C baseline: {self.net_unsafe:+d}). Re-express the "
            "structure's operations through the safe std API; the only unsafe "
            'should be the minimum at the `extern "C"` boundary itself.'
        )
        return "\n".join([header, *lines, footer])

    def to_dict(self) -> dict[str, Any]:
        return {
            "residual_unsafe": self.residual_unsafe,
            "net_unsafe": self.net_unsafe,
            "facade_signal": self.facade_signal,
            "non_boundary_unsafe": self.non_boundary_unsafe,
            "raw_derefs": self.raw_derefs,
            "touched_files": self.touched_files,
            "wandering_files": self.wandering_files,
            "abi_changed": self.abi_changed,
            "abi_removed": self.abi_removed,
            "per_file": self.per_file,
        }


def _file_unsafe(crate: Path, rel: str) -> int:
    path = crate / rel
    if not _MU_BIN.is_file() or not path.is_file():
        return 0
    try:
        out = subprocess.run(
            [str(_MU_BIN), "--file", str(path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if out.returncode != 0:
            return 0
        return int(json.loads(out.stdout).get("unsafe_score", 0))
    except Exception:
        return 0


def assess(
    src_crate: Path,
    dst_crate: Path,
    candidate_file: str | None = None,
    scope: str = "touched",
) -> QualityReport:
    """Symbolic quality panel of ``dst`` vs ``src``. ``scope`` is ``"touched"``
    (only the files the transform changed — grades it on its own work) or
    ``"crate"`` (every recovered file). Returns available=False (a no-op report)
    if the tools are unavailable, so callers stay fail-open."""
    if not _RM_BIN.is_file():
        return QualityReport(available=False)
    cmd = [str(_RM_BIN), "--before", str(src_crate), "--after", str(dst_crate)]
    if scope == "crate":
        cmd.append("--all-files")
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if out.returncode != 0:
            return QualityReport(available=False)
        m = json.loads(out.stdout)
    except Exception:
        return QualityReport(available=False)

    touched: list[str] = list(m.get("touched_files", []))
    files_meta: dict[str, Any] = m.get("files", {})
    if scope == "crate":
        rels = [rel for rel, fm in files_meta.items() if fm.get("in_after")]
    else:
        rels = touched

    per_file: list[dict[str, Any]] = []
    residual = net = facade = non_boundary = derefs = 0
    for rel in rels:
        fm = files_meta.get(rel, {})
        r = _file_unsafe(dst_crate, rel)
        b = _file_unsafe(src_crate, rel)
        raw = int(fm.get("raw_ptr_fields", 0))
        mf = int(fm.get("malloc_free", 0))
        nbu = int(fm.get("non_boundary_unsafe", 0))
        rd = int(fm.get("raw_derefs", 0))
        residual += r
        net += r - b
        facade += raw + mf
        non_boundary += nbu
        derefs += rd
        per_file.append(
            {
                "file": rel,
                "residual": r,
                "raw_ptr_fields": raw,
                "malloc_free": mf,
                "non_boundary_unsafe": nbu,
                "raw_derefs": rd,
                "into_from_raw": int(fm.get("into_from_raw", 0)),
                "churn_added": int(fm.get("churn_added", 0)),
                "churn_removed": int(fm.get("churn_removed", 0)),
            }
        )
    abi = m.get("abi", {})
    wandering = [f for f in touched if candidate_file and f != candidate_file]
    return QualityReport(
        residual_unsafe=residual,
        net_unsafe=net,
        facade_signal=facade,
        non_boundary_unsafe=non_boundary,
        raw_derefs=derefs,
        touched_files=touched,
        wandering_files=wandering,
        abi_changed=[c["name"] for c in abi.get("changed", [])],
        abi_removed=list(abi.get("removed", [])),
        per_file=per_file,
        available=True,
    )
