"""PyTorch backend for CrunchReLU (formerly PolyReLU)."""

from .ops import (
    CrunchReLU,
    PolyReLU,
    crunchrelu_torch,
    polyrelu_torch,
)

__all__ = [
    "CrunchReLU",
    "crunchrelu_torch",
    # Legacy PolyReLU names (deprecated since 0.3.0)
    "PolyReLU",
    "polyrelu_torch",
]
