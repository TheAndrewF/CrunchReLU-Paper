from __future__ import annotations

from .._compat import warn_legacy
from .kernels import (
    SUPPORTED_DTYPES,
    crunchrelu_cuda_backward,
    crunchrelu_cuda_forward,
    is_triton_cuda_available,
    polyrelu_cuda_backward,
    polyrelu_cuda_forward,
)

__all__ = [
    "SUPPORTED_DTYPES",
    "is_available",
    "crunchrelu_cuda_autograd",
    "crunchrelu_cuda_backward",
    "crunchrelu_cuda_forward",
    # Legacy PolyReLU names (deprecated since 0.3.0)
    "polyrelu_cuda_autograd",
    "polyrelu_cuda_backward",
    "polyrelu_cuda_forward",
]


def is_available() -> bool:
    """Return True when PyTorch CUDA and Triton kernels are ready."""
    return is_triton_cuda_available()


def crunchrelu_cuda_autograd(x, a, b):
    """Autograd wrapper around the fused Triton CUDA forward/backward kernels."""
    import torch

    class _CrunchReLUCudaFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_t, a_t, b_t):
            ctx.save_for_backward(x_t, a_t, b_t)
            return crunchrelu_cuda_forward(x_t, a_t, b_t)

        @staticmethod
        def backward(ctx, grad_out):
            x_t, a_t, b_t = ctx.saved_tensors
            dx, da, db = crunchrelu_cuda_backward(
                grad_out,
                x_t,
                a_t,
                b_t,
                need_dx=ctx.needs_input_grad[0],
                need_da=ctx.needs_input_grad[1],
                need_db=ctx.needs_input_grad[2],
            )
            return dx, da, db

    return _CrunchReLUCudaFn.apply(x, a, b)


def polyrelu_cuda_autograd(x, a, b):
    """Deprecated PolyReLU-era alias for :func:`crunchrelu_cuda_autograd`."""
    warn_legacy("polyrelu_cuda_autograd", "crunchrelu_cuda_autograd")
    return crunchrelu_cuda_autograd(x, a, b)
