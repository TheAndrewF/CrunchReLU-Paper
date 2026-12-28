from __future__ import annotations

import torch
import torch.nn as nn

from .._compat import warn_legacy


def _reduce_to_shape(grad: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    if grad.shape == target_shape:
        return grad
    if len(target_shape) == 0:
        return grad.sum()
    while grad.ndim > len(target_shape):
        grad = grad.sum(dim=0)
    dims = [i for i, dim in enumerate(target_shape) if dim == 1 and grad.shape[i] != 1]
    if dims:
        grad = grad.sum(dim=dims, keepdim=True)
    return grad


def _can_use_cuda_kernel(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> bool:
    if not (x.is_cuda and a.is_cuda and b.is_cuda):
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    # Matches the current cuda/kernels.py atomic reduction contract (scalar or exact shape)
    a_ok = a.numel() == 1 or a.shape == x.shape
    b_ok = b.numel() == 1 or b.shape == x.shape
    if not (a_ok and b_ok):
        return False
    try:
        from polycrunch.cuda import is_available
        return is_available()
    except ImportError:
        return False


class _CrunchReLUEagerFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, a, b)
        mid = x * ((1.0 + a) + x * (-a * x))
        low = b * (x + 1.0) - 1.0
        return torch.where(x > 1.0, x, torch.where(x < -1.0, low, mid))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, a, b = ctx.saved_tensors
        is_high = x > 1.0
        is_low = x < -1.0
        is_mid = ~(is_high | is_low)

        x2 = x * x
        df_dx = torch.where(
            is_high,
            torch.ones_like(x),
            torch.where(is_low, b, (1.0 + a) - (3.0 * a) * x2),
        )
        dx = grad_out * df_dx

        da = (
            _reduce_to_shape(
                torch.where(is_mid, grad_out * x * (1.0 - x2), torch.zeros_like(grad_out)),
                a.shape,
            )
            if ctx.needs_input_grad[1]
            else None
        )
        db = (
            _reduce_to_shape(
                torch.where(is_low, grad_out * (x + 1.0), torch.zeros_like(grad_out)),
                b.shape,
            )
            if ctx.needs_input_grad[2]
            else None
        )
        return dx, da, db


def crunchrelu_torch(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """PyTorch autograd entry point with lazy CUDA kernel dispatch."""
    if use_cuda_kernel and _can_use_cuda_kernel(x, a, b):
        from polycrunch.cuda import crunchrelu_cuda_autograd
        return crunchrelu_cuda_autograd(x, a, b)
    return _CrunchReLUEagerFn.apply(x, a, b)


class CrunchReLU(nn.Module):
    """Trainable CrunchReLU activation (formerly PolyReLU) with learnable a and b."""

    def __init__(
        self,
        init_a: float = 0.0,
        init_b: float = 0.0,
        per_channel: bool = False,
        features: int = 1,
        use_cuda_kernel: bool = True,
    ) -> None:
        super().__init__()
        shape = (features,) if per_channel else ()
        self.a = nn.Parameter(torch.full(shape, float(init_a)))
        self.b = nn.Parameter(torch.full(shape, float(init_b)))
        self.use_cuda_kernel = use_cuda_kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return crunchrelu_torch(x, self.a, self.b, use_cuda_kernel=self.use_cuda_kernel)


# --- Legacy PolyReLU aliases (deprecated since 0.3.0) ---


def polyrelu_torch(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """Deprecated PolyReLU-era alias for :func:`crunchrelu_torch`."""
    warn_legacy("polyrelu_torch", "crunchrelu_torch")
    return crunchrelu_torch(x, a, b, use_cuda_kernel=use_cuda_kernel)


class PolyReLU(CrunchReLU):
    """Deprecated PolyReLU-era alias for :class:`CrunchReLU` (scalar params only)."""

    def __init__(
        self,
        init_a: float = 0.0,
        init_b: float = 0.0,
        use_cuda_kernel: bool = True,
    ) -> None:
        warn_legacy("PolyReLU", "CrunchReLU")
        super().__init__(init_a=init_a, init_b=init_b, use_cuda_kernel=use_cuda_kernel)
