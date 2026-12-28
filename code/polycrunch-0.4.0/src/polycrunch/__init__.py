from __future__ import annotations

from ._compat import warn_legacy
from .numpy import (
    crunchrelu_np,
    crunchrelu_np_backward,
    polyrelu_np,
    polyrelu_np_backward,
)

__version__ = "0.4.0"
__all__ = [
    "__version__",
    "backend_status",
    "crunchrelu",
    "crunchrelu_np",
    "crunchrelu_np_backward",
    # Legacy PolyReLU names (deprecated since 0.3.0)
    "polyrelu",
    "polyrelu_np",
    "polyrelu_np_backward",
]


def backend_status() -> dict[str, bool]:
    torch_ok = False
    cuda_ok = False
    try:
        import torch  # noqa: F401

        torch_ok = True
        from .cuda import is_available

        cuda_ok = is_available()
    except ImportError:
        pass
    return {"numpy": True, "torch": torch_ok, "cuda": cuda_ok}


def crunchrelu(x, a=0.0, b=0.0):
    """CrunchReLU forward pass; dispatches to Torch for tensors, NumPy otherwise."""
    try:
        import torch

        if isinstance(x, torch.Tensor):
            from .torch import crunchrelu_torch

            a_t = (
                a
                if isinstance(a, torch.Tensor)
                else torch.as_tensor(a, dtype=x.dtype, device=x.device)
            )
            b_t = (
                b
                if isinstance(b, torch.Tensor)
                else torch.as_tensor(b, dtype=x.dtype, device=x.device)
            )
            return crunchrelu_torch(x, a_t, b_t)
    except ImportError:
        pass
    return crunchrelu_np(x, a, b)


def polyrelu(x, a=0.0, b=0.0):
    """Deprecated PolyReLU-era alias for :func:`crunchrelu`."""
    warn_legacy("polyrelu", "crunchrelu")
    return crunchrelu(x, a, b)
