"""Compatibility helpers for the PolyReLU -> CrunchReLU rename (v0.3.0)."""

from __future__ import annotations

import warnings


def warn_legacy(old_name: str, new_name: str) -> None:
    """Emit a DeprecationWarning for a PolyReLU-era alias."""
    warnings.warn(
        f"`{old_name}` is deprecated; PolyReLU was renamed to CrunchReLU in "
        f"polycrunch 0.3.0. Use `{new_name}` instead.",
        DeprecationWarning,
        stacklevel=3,
    )
