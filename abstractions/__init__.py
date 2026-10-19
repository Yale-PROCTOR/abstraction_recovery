"""Abstraction-module registry for abstraction_recovery.

One module per recoverable family (``containers``, ``enums``, … — more to come:
``result``, ``generics``, ``raii``). Each contributes its slice of the shared
identify prompt and its kind→target metadata; ``common`` assembles the prompt and
kind maps from the *active* modules (``config.abstractions``), so a run can pick
and choose which abstractions to look for. See ``base.Abstraction``.
"""
