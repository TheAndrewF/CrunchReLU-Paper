# polycrunch

Portable **CrunchReLU** activation library — formerly called **PolyReLU** — with
independent learnable `a` and `b` parameters, split into isolated `numpy`,
`torch`, and `cuda` backends.

> **Naming note (v0.3.0):** PolyReLU was renamed **CrunchReLU** because
> "PolyReLU" is already used for different things in the literature (e.g.
> PolyCom, arXiv:2411.03884, and private-inference work such as
> arXiv:2306.08538). The old names still work as deprecated aliases; see
> [Naming history](#naming-history).
>
> **Source:** [github.com/TheAndrewF/polycrunch](https://github.com/TheAndrewF/polycrunch) ·
> **Test suite:** [CrunchReLU-Test-Suite](https://github.com/TheAndrewF/CrunchReLU-Test-Suite)

## Mathematical contract

$$f(x) = \begin{cases}
x, & x > 1 \\
x\bigl((1 + a) + x(-ax)\bigr), & -1 \le x \le 1 \\
b(x + 1) - 1, & x < -1
\end{cases}$$

- **Parameters:** `a` (cubic curvature in the middle branch) and `b` (slope below −1).
- **Middle branch:** Horner-nested in `x` (`x * ((1 + a) + x * (-a * x))` = `(1 + a)x - a x³`).

## Installation

```bash
pip install polycrunch
```

The default install includes **every backend and the test dependencies**:

- `numpy` — NumPy reference backend
- `torch` — PyTorch autograd and `nn.Module`
- Triton CUDA kernels (`fp16` / `bf16` / `fp32`): `triton` on Linux,
  `triton-windows` on Windows (no Triton package is installed on macOS)
- `pytest` — to run the bundled tests

The old extras (`polycrunch[torch]`, `polycrunch[cuda]`, `polycrunch[dev]`)
are still accepted for backwards compatibility. CUDA execution additionally
requires a compatible NVIDIA driver and a CUDA-enabled PyTorch build; on
Windows, install a CUDA PyTorch build from the PyTorch index if the default
wheel is CPU-only.

Run the installed test suite with:

```bash
python -m pytest --pyargs polycrunch.tests
```

## Quickstart

### NumPy

```python
import numpy as np
from polycrunch import crunchrelu_np, crunchrelu_np_backward

x = np.linspace(-3, 3, 7)
y = crunchrelu_np(x, a=0.4, b=0.15)
dx, da, db = crunchrelu_np_backward(np.ones_like(x), x, a=0.4, b=0.15)
```

### PyTorch

```python
import torch
from polycrunch.torch import CrunchReLU

act = CrunchReLU(init_a=0.0, init_b=0.0)                                  # scalar a, b
act = CrunchReLU(init_a=0.0, init_b=0.0, per_channel=True, features=768)  # one (a, b) per channel

x = torch.randn(2, 16, 768, requires_grad=True)
y = act(x)
y.sum().backward()
```

`from polycrunch import crunchrelu` dispatches automatically: Torch for
`torch.Tensor`, NumPy otherwise.

## Backends

| Backend | Entry points |
|---|---|
| NumPy | `crunchrelu_np`, `crunchrelu_np_backward` |
| PyTorch | `crunchrelu_torch`, `CrunchReLU` (`polycrunch.torch`) |
| CUDA / Triton | `crunchrelu_cuda_forward`, `crunchrelu_cuda_backward`, `crunchrelu_cuda_autograd` (`polycrunch.cuda`) |

`polycrunch.backend_status()` reports which backends are usable.

## Naming history

This activation was first published as **PolyReLU** in `polycrunch` 0.2.0
(git tag `v0.2.0`, commit `3f1ef6c`). It was renamed to **CrunchReLU** in 0.3.0
to avoid confusion with unrelated work that uses the same name. See
[`PROVENANCE.md`](https://github.com/TheAndrewF/polycrunch/blob/main/PROVENANCE.md) for the full record.

Every PolyReLU-era name remains importable as a deprecated alias:
`polyrelu`, `polyrelu_np`, `polyrelu_np_backward`, `polyrelu_torch`,
`PolyReLU`, `polyrelu_cuda_forward`, `polyrelu_cuda_backward`, and
`polyrelu_cuda_autograd`. Each emits a `DeprecationWarning` when called.

## License

MIT
