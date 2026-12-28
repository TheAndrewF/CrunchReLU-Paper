"""Research-facing CrunchReLU activation built on the ``polycrunch`` package.

The public package (``polycrunch.torch.CrunchReLU``) dispatches to fused Triton
CUDA kernels in eager mode. Its fused autograd function is defined inside a
Python wrapper, which Dynamo cannot trace with ``fullgraph=True``. This wrapper
keeps the fused CUDA kernel for eager CUDA execution and intentionally uses the
package's pure-PyTorch autograd path when ``torch.compile`` is tracing, so the
activation passes the workspace verification gate. Both paths implement the
same mathematical contract in ``polycrunch`` 0.4.0.

Default ``init_a=0.5, init_b=0.0`` is the research default used in the LLM
benchmark. For V1 the middle branch is ``(1 + a) x - a x^3``; its derivative
at both +/-1 is ``1 - 2a``. At ``a=0.5`` that derivative is 0, which matches
the flat tail at -1 but not the identity tail (slope 1) at +1, so the research
default is not C1-smooth at +1. The package's own default ``init_a=0.0,
init_b=0.0`` has slope 1 at both ends of the cubic but a flat left tail, so it
is not C1-smooth at -1. Neither setting makes both joins C1 for these initial
values; this shape issue is analyzed in the paper and motivates V2/V3.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from polycrunch.torch import CrunchReLU as _PolyCrunchReLU
from polycrunch.torch import crunchrelu_torch

__all__ = ["CrunchReLU"]


class CrunchReLU(_PolyCrunchReLU):
    """CrunchReLU with fused-CUDA eager path and compile-safe fallback.

    Parameters
    ----------
    init_a:
        Initial middle-branch cubic parameter ``a``. The middle branch is
        ``(1 + a) x - a x^3`` with endpoint derivative ``1 - 2a``. ``a=0.0``
        reduces the middle branch to ``x``.
    init_b:
        Initial slope of the linear tail for ``x < -1``.
    per_channel:
        If True, learn one ``(a, b)`` pair per feature (shape ``(features,)``).
    features:
        Number of channels when ``per_channel=True``.
    use_cuda_kernel:
        If True (default), use the fused Triton CUDA autograd path in eager
        mode. Set False for a pure-PyTorch reference comparison.
    """

    def __init__(
        self,
        init_a: float = 0.5,
        init_b: float = 0.0,
        per_channel: bool = False,
        features: int = 1,
        use_cuda_kernel: bool = True,
    ) -> None:
        super().__init__(
            init_a=init_a,
            init_b=init_b,
            per_channel=per_channel,
            features=features,
            use_cuda_kernel=use_cuda_kernel,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.compiler.is_compiling() is a constant under Dynamo, so the
        # compiled graph always takes the traceable pure-PyTorch autograd path.
        kernel_ok = (
            self.use_cuda_kernel
            and not torch.compiler.is_compiling()
            and x.is_cuda
            and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        )
        return crunchrelu_torch(x, self.a, self.b, use_cuda_kernel=kernel_ok)
