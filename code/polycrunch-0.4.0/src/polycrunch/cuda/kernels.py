from __future__ import annotations

from typing import Tuple

from .._compat import warn_legacy

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORT_OK = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORT_OK = False

# Real torch dtypes whenever torch is available; empty otherwise (CUDA backend
# cannot be used without torch). Previously this fell back to strings, which
# could never match a real torch.dtype.
SUPPORTED_DTYPES = (
    (torch.float16, torch.bfloat16, torch.float32) if torch is not None else ()
)


def is_triton_cuda_available() -> bool:
    if not _TRITON_IMPORT_OK or torch is None:
        return False
    return bool(torch.cuda.is_available())


if _TRITON_IMPORT_OK:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
        ],
        key=["n_elements"],
    )
    @triton.jit
    def _crunchrelu_fwd_kernel(
        x_ptr,
        y_ptr,
        a_ptr,
        b_ptr,
        n_elements,
        a_is_scalar: tl.constexpr,
        b_is_scalar: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        a = tl.load(a_ptr) if a_is_scalar else tl.load(a_ptr + offsets, mask=mask, other=0.0)
        b = tl.load(b_ptr) if b_is_scalar else tl.load(b_ptr + offsets, mask=mask, other=0.0)

        # Horner-nested cubic middle branch: x * ((1 + a) + x * (-a * x))
        mid = x * ((1.0 + a) + x * (-a * x))
        low = b * (x + 1.0) - 1.0
        y = tl.where(x > 1.0, x, tl.where(x < -1.0, low, mid))

        tl.store(y_ptr + offsets, y, mask=mask)

    @triton.jit
    def _crunchrelu_bwd_kernel(
        grad_out_ptr,
        x_ptr,
        a_ptr,
        b_ptr,
        dx_ptr,
        da_acc_ptr,
        db_acc_ptr,
        n_elements,
        a_is_scalar: tl.constexpr,
        b_is_scalar: tl.constexpr,
        compute_dx: tl.constexpr,
        compute_da: tl.constexpr,
        compute_db: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        g = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        a = (tl.load(a_ptr) if a_is_scalar else tl.load(a_ptr + offsets, mask=mask, other=0.0)).to(tl.float32)
        b = (tl.load(b_ptr) if b_is_scalar else tl.load(b_ptr + offsets, mask=mask, other=0.0)).to(tl.float32)

        is_high = x > 1.0
        is_low = x < -1.0
        is_mid = ~(is_high | is_low)

        x2 = x * x
        if compute_dx:
            df_dx_mid = (1.0 + a) - (3.0 * a) * x2
            df_dx = tl.where(is_high, 1.0, tl.where(is_low, b, df_dx_mid))
            dx = g * df_dx
            tl.store(dx_ptr + offsets, dx, mask=mask)

        if compute_da:
            da_elem = tl.where(mask & is_mid, g * x * (1.0 - x2), 0.0)
            if a_is_scalar:
                tl.atomic_add(da_acc_ptr, tl.sum(da_elem, axis=0))
            else:
                tl.atomic_add(da_acc_ptr + offsets, da_elem, mask=mask)

        if compute_db:
            db_elem = tl.where(mask & is_low, g * (x + 1.0), 0.0)
            if b_is_scalar:
                tl.atomic_add(db_acc_ptr, tl.sum(db_elem, axis=0))
            else:
                tl.atomic_add(db_acc_ptr + offsets, db_elem, mask=mask)


def _validate_cuda_inputs(x: "torch.Tensor", a: "torch.Tensor", b: "torch.Tensor") -> None:
    if not is_triton_cuda_available():
        raise RuntimeError("Triton CUDA backend is not available on this machine.")
    if not (x.is_cuda and a.is_cuda and b.is_cuda):
        raise ValueError("x, a, and b must all reside on CUDA.")
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"Unsupported dtype {x.dtype}; expected one of {SUPPORTED_DTYPES}.")


def _prepare_param(param: "torch.Tensor", target_shape: "torch.Size", dtype: "torch.dtype"):
    if param.numel() == 1:
        return param.reshape(1).to(dtype=dtype).contiguous(), True
    if param.shape != target_shape:
        param = param.broadcast_to(target_shape)
    return param.to(dtype=dtype).contiguous(), False


def crunchrelu_cuda_forward(
    x: "torch.Tensor",
    a: "torch.Tensor",
    b: "torch.Tensor",
) -> "torch.Tensor":
    """Fused Triton CUDA forward pass for CrunchReLU."""
    _validate_cuda_inputs(x, a, b)

    x_c = x.contiguous()
    n_elements = x_c.numel()
    y = torch.empty_like(x_c)
    if n_elements == 0:
        return y.view_as(x)

    a_buf, a_scalar = _prepare_param(a, x_c.shape, x_c.dtype)
    b_buf, b_scalar = _prepare_param(b, x_c.shape, x_c.dtype)

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _crunchrelu_fwd_kernel[grid](
        x_c,
        y,
        a_buf,
        b_buf,
        n_elements,
        a_is_scalar=a_scalar,
        b_is_scalar=b_scalar,
    )
    return y.view_as(x)


def crunchrelu_cuda_backward(
    grad_out: "torch.Tensor",
    x: "torch.Tensor",
    a: "torch.Tensor",
    b: "torch.Tensor",
    need_dx: bool = True,
    need_da: bool = True,
    need_db: bool = True,
) -> Tuple["torch.Tensor | None", "torch.Tensor | None", "torch.Tensor | None"]:
    """Fused Triton CUDA backward pass returning (dx, da, db) with fp32 reductions."""
    _validate_cuda_inputs(x, a, b)

    x_c = x.contiguous()
    g_c = grad_out.contiguous().to(x_c.dtype)
    n_elements = x_c.numel()

    dx = torch.empty_like(x_c, dtype=torch.float32) if need_dx else None
    a_buf, a_scalar = _prepare_param(a, x_c.shape, x_c.dtype)
    b_buf, b_scalar = _prepare_param(b, x_c.shape, x_c.dtype)

    da_acc = (
        torch.zeros(1 if a_scalar else x_c.shape, device=x_c.device, dtype=torch.float32)
        if need_da
        else None
    )
    db_acc = (
        torch.zeros(1 if b_scalar else x_c.shape, device=x_c.device, dtype=torch.float32)
        if need_db
        else None
    )

    if n_elements > 0:
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _crunchrelu_bwd_kernel[grid](
            g_c,
            x_c,
            a_buf,
            b_buf,
            dx if dx is not None else x_c,
            da_acc if da_acc is not None else a_buf,
            db_acc if db_acc is not None else b_buf,
            n_elements,
            a_is_scalar=a_scalar,
            b_is_scalar=b_scalar,
            compute_dx=need_dx,
            compute_da=need_da,
            compute_db=need_db,
            BLOCK_SIZE=block_size,
        )

    dx_out = dx.to(x_c.dtype).view_as(x) if need_dx and dx is not None else None
    da_out = da_acc.reshape(a.shape).to(a.dtype) if need_da and da_acc is not None else None
    db_out = db_acc.reshape(b.shape).to(b.dtype) if need_db and db_acc is not None else None
    return dx_out, da_out, db_out


# --- Legacy PolyReLU aliases (deprecated since 0.3.0) ---


def polyrelu_cuda_forward(x, a, b):
    """Deprecated PolyReLU-era alias for :func:`crunchrelu_cuda_forward`."""
    warn_legacy("polyrelu_cuda_forward", "crunchrelu_cuda_forward")
    return crunchrelu_cuda_forward(x, a, b)


def polyrelu_cuda_backward(
    grad_out,
    x,
    a,
    b,
    need_dx: bool = True,
    need_da: bool = True,
    need_db: bool = True,
):
    """Deprecated PolyReLU-era alias for :func:`crunchrelu_cuda_backward`."""
    warn_legacy("polyrelu_cuda_backward", "crunchrelu_cuda_backward")
    return crunchrelu_cuda_backward(
        grad_out, x, a, b, need_dx=need_dx, need_da=need_da, need_db=need_db
    )
