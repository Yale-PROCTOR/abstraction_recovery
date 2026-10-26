"""Shared self-reporting telemetry for the abstraction_recovery backends.

All three backends (``claude``, ``opencode``, ``llm``) accumulate the SAME
``{models, usage, prompts}`` envelope the stage-output contract expects; only
the *source* of the numbers differs — a claude result dict, an opencode
``step_finish`` event, or an OpenAI ``usage`` block. This module owns that
common accumulation and shaping, so each backend keeps only its own
API-specific token folding.

A backend creates one module-level ``Telemetry`` and exposes its ``.usage``
dict as the module's ``_USAGE`` (same object), so the dict stays the single
source of truth whether a caller reaches it through the backend or the
telemetry object.
"""

from __future__ import annotations

from typing import Any

#: usage fields every backend reports. A from-token cost recompute reconciles
#: with ``cost_usd``: fresh ``input_tokens`` bill at the input rate,
#: ``cached_input_tokens`` at the discounted cached rate, ``output_tokens`` at
#: the output rate. Backends with extra billing categories (e.g. opencode's
#: cache-write / reasoning split) pass them as ``extra_usage``.
_BASE_USAGE = ("input_tokens", "cached_input_tokens", "output_tokens")


class Telemetry:
    """Running ``{models, usage, prompts}`` totals for one backend.

    ``provider``/``default_model`` shape the ``models`` list; ``prompt_versions``
    maps a prompt ``kind`` (``identify``/``transform``/``repair``/…) to the
    version stamped into ``prompts``; ``extra_usage`` names any billing
    categories beyond :data:`_BASE_USAGE` the backend also tracks.
    """

    def __init__(
        self,
        *,
        provider: str,
        default_model: str,
        prompt_versions: dict[str, int],
        extra_usage: tuple[str, ...] = (),
    ) -> None:
        self.provider = provider
        self.default_model = default_model
        self.prompt_versions = dict(prompt_versions)
        self.usage: dict[str, Any] = {"calls": 0}
        for field_ in (*_BASE_USAGE, *extra_usage):
            self.usage[field_] = 0
        self.usage["cost_usd"] = 0.0
        self.models: dict[str, str] = {}  # model id -> provider
        self.prompts: list[dict[str, Any]] = []

    def account_call(self, kind: str) -> None:
        """Record ONE backend call of ``kind``: bump ``calls`` and append the
        prompt's version. Token folding is the backend's job (it owns the API's
        field names) — call this once per round trip, then add the tokens into
        :attr:`usage`."""
        self.usage["calls"] += 1
        self.prompts.append({"id": kind, "version": self.prompt_versions.get(kind, 1)})

    def record_model(self, name: str) -> None:
        """Note that model ``name`` served a call (all a backend's models share
        its single ``provider``)."""
        self.models[str(name)] = self.provider

    def model_list(self) -> list[dict[str, str]]:
        """The ``models`` envelope: the models actually seen, or a single
        ``(provider, default_model)`` placeholder before any call."""
        if not self.models:
            return [{"provider": self.provider, "model": self.default_model}]
        return [{"provider": prov, "model": name} for name, prov in self.models.items()]

    def tail(self) -> dict[str, Any]:
        """The ``{models, usage, prompts}`` block for the stage-output envelope."""
        return {
            "models": self.model_list(),
            "usage": self.usage,
            "prompts": self.prompts,
        }
