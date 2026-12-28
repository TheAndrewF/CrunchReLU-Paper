"""C2-smooth parametric piecewise cubic activation (CubicPolyReLU).

Provides:
- Clean PyTorch reference path (used automatically for float64 gradcheck,
  CPU tensors, and inside torch.compile).
- Custom fused Triton forward and backward kernels (computing dx, da, and db)
  for eager float32 and bfloat16 CUDA tensors, supporting both scalar (shared)
  and per-channel learnable parameters `a` and `b`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cubic_polyrelu_fwd_kernel(
    x_ptr,
    a_ptr,
    b_ptr,
    y_ptr,
    n_elements,
    c_size,
    inner_size,
    IS_SCALAR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x_f = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    if IS_SCALAR:
        a_val = tl.load(a_ptr).to(tl.float32)
        b_val = tl.load(b_ptr).to(tl.float32)
    else:
        c_idx = (offs // inner_size) % c_size
        a_val = tl.load(a_ptr + c_idx, mask=mask, other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + c_idx, mask=mask, other=0.0).to(tl.float32)

    c3 = 2.0 + 2.0 * b_val - 4.0 * a_val
    c2 = 3.0 - 3.0 * b_val
    c1 = 12.0 * a_val
    c0 = 7.0 + b_val - 8.0 * a_val
    mid = (((c3 * x_f + c2) * x_f + c1) * x_f + c0) * (1.0 / 12.0)
    left = b_val * (x_f + 1.0) + (8.0 - 4.0 * b_val - 16.0 * a_val) * (1.0 / 12.0)

    y_f = tl.where(x_f > 1.0, x_f, tl.where(x_f < -1.0, left, mid))
    tl.store(y_ptr + offs, y_f.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cubic_polyrelu_bwd_scalar_kernel(
    x_ptr,
    dy_ptr,
    a_ptr,
    b_ptr,
    dx_ptr,
    partial_da_ptr,
    partial_db_ptr,
    n_elements,
    num_ctas,
    COMPUTE_PARAM_GRADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    a_val = tl.load(a_ptr).to(tl.float32)
    b_val = tl.load(b_ptr).to(tl.float32)

    da_acc = 0.0
    db_acc = 0.0
    stride = num_ctas * BLOCK_SIZE

    for start in range(pid * BLOCK_SIZE, n_elements, stride):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        x_f = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy_f = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        gt1 = x_f > 1.0
        lt_m1 = x_f < -1.0

        dmid_dx = (0.5 * (1.0 + b_val - 2.0 * a_val) * x_f + 0.5 * (1.0 - b_val)) * x_f + a_val
        df_dx = tl.where(gt1, 1.0, tl.where(lt_m1, b_val, dmid_dx))
        dx_f = dy_f * df_dx
        tl.store(dx_ptr + offs, dx_f.to(dx_ptr.dtype.element_ty), mask=mask)

        if COMPUTE_PARAM_GRADS:
            dmid_da = ((-x_f * x_f + 3.0) * x_f - 2.0) * (1.0 / 3.0)
            dmid_db = ((2.0 * x_f - 3.0) * x_f * x_f + 1.0) * (1.0 / 12.0)
            df_da = tl.where(gt1, 0.0, tl.where(lt_m1, -4.0 / 3.0, dmid_da))
            df_db = tl.where(gt1, 0.0, tl.where(lt_m1, x_f + (2.0 / 3.0), dmid_db))

            da_acc += tl.sum(tl.where(mask, dy_f * df_da, 0.0), axis=0)
            db_acc += tl.sum(tl.where(mask, dy_f * df_db, 0.0), axis=0)

    if COMPUTE_PARAM_GRADS:
        tl.store(partial_da_ptr + pid, da_acc)
        tl.store(partial_db_ptr + pid, db_acc)


@triton.jit
def _cubic_polyrelu_bwd_lastdim_kernel(
    x_ptr,
    dy_ptr,
    a_ptr,
    b_ptr,
    dx_ptr,
    partial_da_ptr,
    partial_db_ptr,
    outer_size,
    c_size,
    num_m_ctas,
    COMPUTE_PARAM_GRADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    col_mask = cols < c_size

    a_val = tl.load(a_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

    da_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    db_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    stride_m = num_m_ctas * BLOCK_M

    for m_start in range(pid_m * BLOCK_M, outer_size, stride_m):
        rows = m_start + tl.arange(0, BLOCK_M)
        row_mask = rows < outer_size
        mask = row_mask[:, None] & col_mask[None, :]
        offs = rows[:, None] * c_size + cols[None, :]

        x_f = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy_f = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        gt1 = x_f > 1.0
        lt_m1 = x_f < -1.0

        dmid_dx = (
            0.5 * (1.0 + b_val[None, :] - 2.0 * a_val[None, :]) * x_f
            + 0.5 * (1.0 - b_val[None, :])
        ) * x_f + a_val[None, :]
        df_dx = tl.where(gt1, 1.0, tl.where(lt_m1, b_val[None, :], dmid_dx))
        dx_f = dy_f * df_dx
        tl.store(dx_ptr + offs, dx_f.to(dx_ptr.dtype.element_ty), mask=mask)

        if COMPUTE_PARAM_GRADS:
            dmid_da = ((-x_f * x_f + 3.0) * x_f - 2.0) * (1.0 / 3.0)
            dmid_db = ((2.0 * x_f - 3.0) * x_f * x_f + 1.0) * (1.0 / 12.0)
            df_da = tl.where(gt1, 0.0, tl.where(lt_m1, -4.0 / 3.0, dmid_da))
            df_db = tl.where(gt1, 0.0, tl.where(lt_m1, x_f + (2.0 / 3.0), dmid_db))

            da_acc += tl.sum(tl.where(mask, dy_f * df_da, 0.0), axis=0)
            db_acc += tl.sum(tl.where(mask, dy_f * df_db, 0.0), axis=0)

    if COMPUTE_PARAM_GRADS:
        out_offs = pid_m * c_size + cols
        tl.store(partial_da_ptr + out_offs, da_acc, mask=col_mask)
        tl.store(partial_db_ptr + out_offs, db_acc, mask=col_mask)


@triton.jit
def _cubic_polyrelu_bwd_channel_kernel(
    x_ptr,
    dy_ptr,
    a_ptr,
    b_ptr,
    dx_ptr,
    partial_da_ptr,
    partial_db_ptr,
    c_size,
    inner_size,
    total_per_c,
    num_k_ctas,
    COMPUTE_PARAM_GRADS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0)
    c_idx = tl.program_id(1)

    a_val = tl.load(a_ptr + c_idx).to(tl.float32)
    b_val = tl.load(b_ptr + c_idx).to(tl.float32)

    da_acc = 0.0
    db_acc = 0.0
    stride_k = num_k_ctas * BLOCK_K

    for k_start in range(pid_k * BLOCK_K, total_per_c, stride_k):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        mask = k_offs < total_per_c

        n_idx = k_offs // inner_size
        in_idx = k_offs % inner_size
        offs = (n_idx * c_size + c_idx) * inner_size + in_idx

        x_f = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy_f = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        gt1 = x_f > 1.0
        lt_m1 = x_f < -1.0

        dmid_dx = (0.5 * (1.0 + b_val - 2.0 * a_val) * x_f + 0.5 * (1.0 - b_val)) * x_f + a_val
        df_dx = tl.where(gt1, 1.0, tl.where(lt_m1, b_val, dmid_dx))
        dx_f = dy_f * df_dx
        tl.store(dx_ptr + offs, dx_f.to(dx_ptr.dtype.element_ty), mask=mask)

        if COMPUTE_PARAM_GRADS:
            dmid_da = ((-x_f * x_f + 3.0) * x_f - 2.0) * (1.0 / 3.0)
            dmid_db = ((2.0 * x_f - 3.0) * x_f * x_f + 1.0) * (1.0 / 12.0)
            df_da = tl.where(gt1, 0.0, tl.where(lt_m1, -4.0 / 3.0, dmid_da))
            df_db = tl.where(gt1, 0.0, tl.where(lt_m1, x_f + (2.0 / 3.0), dmid_db))

            da_acc += tl.sum(tl.where(mask, dy_f * df_da, 0.0), axis=0)
            db_acc += tl.sum(tl.where(mask, dy_f * df_db, 0.0), axis=0)

    if COMPUTE_PARAM_GRADS:
        out_idx = pid_k * c_size + c_idx
        tl.store(partial_da_ptr + out_idx, da_acc)
        tl.store(partial_db_ptr + out_idx, db_acc)


def _resolve_layout(
    shape: torch.Size, num_parameters: int, channel_dim: int
) -> tuple[int, int, int]:
    """Return (outer, c_size, inner) for broadcasting per-channel parameters."""
    if num_parameters == 1:
        return 1, 1, math.prod(shape)

    ndim = len(shape)
    if ndim == 0:
        raise ValueError("Per-channel CubicPolyReLU requires at least 1D input.")
    dim = channel_dim if channel_dim >= 0 else ndim + channel_dim
    if dim < 0 or dim >= ndim:
        raise ValueError(
            f"channel_dim={channel_dim} is out of bounds for input shape {tuple(shape)}."
        )
    if shape[dim] != num_parameters:
        raise ValueError(
            f"Expected input size {num_parameters} at dim {dim}, got {shape[dim]}."
        )
    outer = math.prod(shape[:dim])
    inner = math.prod(shape[dim + 1 :])
    return outer, num_parameters, inner


class _CubicPolyReLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        outer: int,
        c_size: int,
        inner: int,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        a_c = a.contiguous()
        b_c = b.contiguous()
        y = torch.empty_like(x_c)

        n_elements = x_c.numel()
        if n_elements > 0:
            block_size = 1024
            grid = (triton.cdiv(n_elements, block_size),)
            _cubic_polyrelu_fwd_kernel[grid](
                x_c,
                a_c,
                b_c,
                y,
                n_elements,
                c_size,
                inner,
                IS_SCALAR=(c_size == 1),
                BLOCK_SIZE=block_size,
            )

        ctx.save_for_backward(x_c, a_c, b_c)
        ctx.layout = (outer, c_size, inner)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_c, a_c, b_c = ctx.saved_tensors
        outer, c_size, inner = ctx.layout
        dy_c = grad_output.contiguous()
        dx = torch.empty_like(x_c)

        compute_param_grads = bool(ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        n_elements = x_c.numel()

        if n_elements == 0:
            da = torch.zeros_like(a_c) if ctx.needs_input_grad[1] else None
            db = torch.zeros_like(b_c) if ctx.needs_input_grad[2] else None
            return dx, da, db, None, None, None

        if c_size == 1:
            block_size = 1024
            num_ctas = min(triton.cdiv(n_elements, block_size), 1024)
            partial_da = (
                torch.empty((num_ctas,), device=x_c.device, dtype=torch.float32)
                if compute_param_grads
                else x_c
            )
            partial_db = (
                torch.empty((num_ctas,), device=x_c.device, dtype=torch.float32)
                if compute_param_grads
                else x_c
            )
            _cubic_polyrelu_bwd_scalar_kernel[(num_ctas,)](
                x_c,
                dy_c,
                a_c,
                b_c,
                dx,
                partial_da,
                partial_db,
                n_elements,
                num_ctas,
                COMPUTE_PARAM_GRADS=compute_param_grads,
                BLOCK_SIZE=block_size,
            )
            da = partial_da.sum().view(1).to(a_c.dtype) if ctx.needs_input_grad[1] else None
            db = partial_db.sum().view(1).to(b_c.dtype) if ctx.needs_input_grad[2] else None
            return dx, da, db, None, None, None

        if inner == 1:
            block_m = 32
            block_c = 64
            num_m_ctas = min(triton.cdiv(outer, block_m), 128)
            num_c_ctas = triton.cdiv(c_size, block_c)
            partial_da = (
                torch.empty((num_m_ctas, c_size), device=x_c.device, dtype=torch.float32)
                if compute_param_grads
                else x_c
            )
            partial_db = (
                torch.empty((num_m_ctas, c_size), device=x_c.device, dtype=torch.float32)
                if compute_param_grads
                else x_c
            )
            _cubic_polyrelu_bwd_lastdim_kernel[(num_m_ctas, num_c_ctas)](
                x_c,
                dy_c,
                a_c,
                b_c,
                dx,
                partial_da,
                partial_db,
                outer,
                c_size,
                num_m_ctas,
                COMPUTE_PARAM_GRADS=compute_param_grads,
                BLOCK_M=block_m,
                BLOCK_C=block_c,
            )
        else:
            total_per_c = outer * inner
            block_k = 1024
            num_k_ctas = min(triton.cdiv(total_per_c, block_k), 128)
            partial_da = (
                torch.empty((num_k_ctas, c_size), device=x_c.device, dtype=torch.float32)
                if compute_param_grads
                else x_c
            )
            partial_db = (
                torch.empty((num_k_ctas, c_size), device=x_c.device, dtype=torch.float32)
                if compute_param_grads
                else x_c
            )
            _cubic_polyrelu_bwd_channel_kernel[(num_k_ctas, c_size)](
                x_c,
                dy_c,
                a_c,
                b_c,
                dx,
                partial_da,
                partial_db,
                c_size,
                inner,
                total_per_c,
                num_k_ctas,
                COMPUTE_PARAM_GRADS=compute_param_grads,
                BLOCK_K=block_k,
            )

        da = partial_da.sum(dim=0).to(a_c.dtype) if ctx.needs_input_grad[1] else None
        db = partial_db.sum(dim=0).to(b_c.dtype) if ctx.needs_input_grad[2] else None
        return dx, da, db, None, None, None


class CubicPolyReLU(nn.Module):
    """Parametric piecewise cubic ReLU activation with fused Triton CUDA kernels.

    Piecewise definition:
        x > 1:          f(x) = x
        -1 <= x <= 1:   f(x) = (1/12) * ((((2 + 2*b - 4*a)*x + (3 - 3*b))*x + 12*a)*x + (7 + b - 8*a))
        x < -1:         f(x) = b*(x + 1) + (8 - 4*b - 16*a)/12
    """

    def __init__(
        self,
        num_parameters: int = 1,
        init_a: float = 0.5,
        init_b: float = 0.0,
        channel_dim: int = -1,
        a_bounds: tuple[float, float] | None = None,
        b_bounds: tuple[float, float] | None = None,
    ) -> None:
        super().__init__()
        if num_parameters < 1:
            raise ValueError(f"num_parameters must be >= 1, got {num_parameters}.")
        if a_bounds is not None and a_bounds[0] > a_bounds[1]:
            raise ValueError(f"Invalid a_bounds: {a_bounds}")
        if b_bounds is not None and b_bounds[0] > b_bounds[1]:
            raise ValueError(f"Invalid b_bounds: {b_bounds}")

        self.num_parameters = num_parameters
        self.channel_dim = channel_dim
        self.a_bounds = a_bounds
        self.b_bounds = b_bounds

        self.a = nn.Parameter(torch.full((num_parameters,), float(init_a)))
        self.b = nn.Parameter(torch.full((num_parameters,), float(init_b)))

    @staticmethod
    def _effective_param(
        param: torch.Tensor, bounds: tuple[float, float] | None
    ) -> torch.Tensor:
        if bounds is None:
            return param
        return torch.clamp(param, min=bounds[0], max=bounds[1])

    def _broadcast_params(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_eff = self._effective_param(self.a, self.a_bounds).to(x.dtype)
        b_eff = self._effective_param(self.b, self.b_bounds).to(x.dtype)
        if self.num_parameters == 1:
            return a_eff, b_eff

        ndim = x.ndim
        dim = self.channel_dim if self.channel_dim >= 0 else ndim + self.channel_dim
        if dim < 0 or dim >= ndim:
            raise ValueError(
                f"channel_dim={self.channel_dim} is out of bounds for input shape {tuple(x.shape)}."
            )
        if x.shape[dim] != self.num_parameters:
            raise ValueError(
                f"Expected input size {self.num_parameters} at dim {dim}, got {x.shape[dim]}."
            )
        view_shape = [1] * ndim
        view_shape[dim] = self.num_parameters
        return a_eff.view(view_shape), b_eff.view(view_shape)

    def forward_reference(self, x: torch.Tensor) -> torch.Tensor:
        """Pure PyTorch reference implementation (for float64 gradcheck, CPU, and torch.compile)."""
        a_val, b_val = self._broadcast_params(x)

        c3 = 2.0 + 2.0 * b_val - 4.0 * a_val
        c2 = 3.0 - 3.0 * b_val
        c1 = 12.0 * a_val
        c0 = 7.0 + b_val - 8.0 * a_val

        mid = ((((c3 * x + c2) * x + c1) * x + c0) * (1.0 / 12.0))
        left = b_val * (x + 1.0) + (8.0 - 4.0 * b_val - 16.0 * a_val) * (1.0 / 12.0)

        return torch.where(x > 1.0, x, torch.where(x < -1.0, left, mid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        use_triton = (
            not torch.compiler.is_compiling()
            and x.is_cuda
            and x.dtype in (torch.float32, torch.bfloat16)
        )
        if not use_triton:
            return self.forward_reference(x)

        outer, c_size, inner = _resolve_layout(
            x.shape, self.num_parameters, self.channel_dim
        )
        a_eff = self._effective_param(self.a, self.a_bounds).to(x.dtype)
        b_eff = self._effective_param(self.b, self.b_bounds).to(x.dtype)
        return _CubicPolyReLUFunction.apply(x, a_eff, b_eff, outer, c_size, inner)

    def extra_repr(self) -> str:
        return (
            f"num_parameters={self.num_parameters}, channel_dim={self.channel_dim}, "
            f"a_bounds={self.a_bounds}, b_bounds={self.b_bounds}"
        )
