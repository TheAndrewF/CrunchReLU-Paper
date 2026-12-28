"""NumPy backend for CrunchReLU (formerly PolyReLU)."""

from .ops import (
    crunchrelu_np,
    crunchrelu_np_backward,
    polyrelu_np,
    polyrelu_np_backward,
)

__all__ = [
    "crunchrelu_np",
    "crunchrelu_np_backward",
    # Legacy PolyReLU names (deprecated since 0.3.0)
    "polyrelu_np",
    "polyrelu_np_backward",
]
