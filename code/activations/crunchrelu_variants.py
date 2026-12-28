"""Research variants of CrunchReLU for controlled math ablations.

V1 (``activations.crunchrelu.CrunchReLU`` / ``polycrunch`` 0.4.0) is kept as
the previous-version baseline. These variants are experimental candidates and
are not part of the published package unless they pass verification and earn a
release.

V2 - zero-tail cubic ("ReLU-like CrunchReLU")
---------------------------------------------
Same two learnable scalars ``a`` and ``b`` as V1, but a different cubic family:

    x > 1:        x
    -1 <= x <= 1: p(x) = c3*x^3 + c2*x^2 + c1*x + c0
    x < -1:       b * (x + 1)

with coefficients chosen so that, for every ``a``:

    p(-1) = 0,      p(1) = 1,
    p'(-1) = a,     p'(1) = 1.

Solving those four conditions gives:

    c3 = a/4,               c2 = (1 - a)/4,
    c1 = 1/2 - a/4,         c0 = (1 + a)/4.

At the default initialization ``a=0, b=0`` this is

    f(x) = 0                       (x < -1)
    f(x) = (x + 1)^2 / 4           (-1 <= x <= 1)
    f(x) = x                       (x > 1)

which is continuous, C1-smooth at both joins, non-negative, and ReLU-like:
it rises smoothly from 0 at -1 to 0.25 at 0 and 1 at 1, then follows identity.
V1 instead has f(-1)=-1 and an odd/saturating middle branch, so this isolates
the effect of changing the core shape while keeping two learnable (a, b)
scalars per activation.

V1-scaled control
-----------------
The exact V1 function multiplied by a fixed positive scale (default 0.4).
V1's middle branch has ~2.5x the output RMS of GELU/SiLU at typical LayerNorm
MLP input scales; the scale control tests whether V1's LLM deficit is mostly
amplitude mismatch rather than shape.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from polycrunch.torch import crunchrelu_torch

__all__ = ["CrunchReLUV2", "CrunchReLUV3", "ScaledCrunchReLUV1"]


class CrunchReLUV2(nn.Module):
    """Zero-tail cubic CrunchReLU candidate with learnable ``a`` and ``b``.

    ``a`` is the derivative of the middle cubic at ``x = -1`` (which also fixes
    the value at x=0 via c0=(1+a)/4); ``b`` is the slope of the linear tail for
    x < -1. With ``a=0, b=0`` the function is the C1-smooth ReLU-like cubic
    ``(x+1)^2/4`` on [-1, 1], 0 below -1, and identity above 1.
    """

    def __init__(
        self,
        init_a: float = 0.0,
        init_b: float = 0.0,
        per_channel: bool = False,
        features: int = 1,
    ) -> None:
        super().__init__()
        shape = (features,) if per_channel else ()
        self.a = nn.Parameter(torch.full(shape, float(init_a)))
        self.b = nn.Parameter(torch.full(shape, float(init_b)))
        self.per_channel = per_channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.a.to(dtype=x.dtype)
        b = self.b.to(dtype=x.dtype)

        c3 = 0.25 * a
        c2 = 0.25 * (1.0 - a)
        c1 = 0.5 - 0.25 * a
        c0 = 0.25 * (1.0 + a)

        # Clamp before the polynomial so |x|>1 never feeds large magnitudes
        # into x^3; the where() selects the exact identity/tail branches there.
        xc = x.clamp(-1.0, 1.0)
        mid = ((c3 * xc + c2) * xc + c1) * xc + c0
        low = b * (x + 1.0)
        return torch.where(x > 1.0, x, torch.where(x < -1.0, low, mid))

    def extra_repr(self) -> str:
        return f"variant=v2_zero_tail_cubic, per_channel={self.per_channel}"


class CrunchReLUV3(nn.Module):
    """Smooth ReLU²-like CrunchReLU candidate with quadratic positive tail.

    Branches:

        x > 1:        x^2
        -1 <= x <= 1: p(x) = c3*x^3 + c2*x^2 + c1*x + c0
        x < -1:       b * (x + 1)

    with coefficients chosen so that for every ``a``:

        p(-1) = 0,      p(1) = 1,
        p'(-1) = a,     p'(1) = 2.

    Solving those four conditions gives:

        c3 = 1/4 + a/4,   c2 = 1/2 - a/4,
        c1 = 1/4 - a/4,   c0 = a/4.

    At the default initialization ``a=0, b=0`` this is

        f(x) = 0                       (x < -1)
        f(x) = x * (x + 1)^2 / 4       (-1 <= x <= 1)
        f(x) = x^2                     (x > 1)

    which is C1-smooth at both joins, has a small GELU-like negative dip on
    (-1, 0) (minimum about -0.037 nats at x=-1/3), touches zero at -1 and 0,
    and then grows quadratically like ReLU² for x > 1. The learnable ``a``
    controls the slope/negative-dip depth at -1; ``b`` is the linear tail
    slope for x < -1.
    """

    def __init__(
        self,
        init_a: float = 0.0,
        init_b: float = 0.0,
        per_channel: bool = False,
        features: int = 1,
    ) -> None:
        super().__init__()
        shape = (features,) if per_channel else ()
        self.a = nn.Parameter(torch.full(shape, float(init_a)))
        self.b = nn.Parameter(torch.full(shape, float(init_b)))
        self.per_channel = per_channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.a.to(dtype=x.dtype)
        b = self.b.to(dtype=x.dtype)

        c3 = 0.25 * (1.0 + a)
        c2 = 0.5 - 0.25 * a
        c1 = 0.25 - 0.25 * a
        c0 = 0.25 * a

        xc = x.clamp(-1.0, 1.0)
        mid = ((c3 * xc + c2) * xc + c1) * xc + c0
        low = b * (x + 1.0)
        return torch.where(x > 1.0, x * x, torch.where(x < -1.0, low, mid))

    def extra_repr(self) -> str:
        return f"variant=v3_smooth_relu2, per_channel={self.per_channel}"


class ScaledCrunchReLUV1(nn.Module):
    """V1 math multiplied by a fixed output scale (diagnostic control).

    Uses the fused Triton CUDA autograd path in eager mode (same dispatch rule
    as ``activations.crunchrelu.CrunchReLU``) and the package's pure-PyTorch
    path while ``torch.compile`` traces, so it passes the verification gate.
    """

    def __init__(
        self,
        init_a: float = 0.5,
        init_b: float = 0.0,
        scale: float = 0.4,
        use_cuda_kernel: bool = True,
    ) -> None:
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(init_a)))
        self.b = nn.Parameter(torch.tensor(float(init_b)))
        self.scale = float(scale)
        self.use_cuda_kernel = use_cuda_kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_ok = (
            self.use_cuda_kernel
            and not torch.compiler.is_compiling()
            and x.is_cuda
            and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        )
        y = crunchrelu_torch(x, self.a, self.b, use_cuda_kernel=kernel_ok)
        return self.scale * y

    def extra_repr(self) -> str:
        return f"variant=v1_scaled, scale={self.scale}"
