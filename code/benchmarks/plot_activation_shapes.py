"""Plot activation shapes and derivatives for the CrunchReLU paper.

Writes a fresh timestamped analysis directory under ``results/`` containing
``activation_shapes.png``, ``activation_derivatives.png``, and the sampled
curves in ``curves.csv`` so every figure in the manuscript is traceable to an
append-only run output.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from activations.crunchrelu import CrunchReLU  # noqa: E402
from activations.crunchrelu_variants import CrunchReLUV2, CrunchReLUV3  # noqa: E402


def activation_values() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    x = torch.linspace(-3.0, 3.0, 1201, dtype=torch.float64)
    x_req = x.clone().requires_grad_(True)

    def grad_of(fn):
        y = fn(x_req)
        (g,) = torch.autograd.grad(y.sum(), x_req)
        return x.detach().numpy(), y.detach().numpy(), g.detach().numpy()

    # Avoid the fused Triton path in this small CPU/float64 plotting script.
    fn_v1 = lambda z: torch.nn.functional.gelu(z, approximate="none")
    fn_silu = lambda z: torch.nn.functional.silu(z)
    fn_relu2 = lambda z: torch.relu(z).square()
    fn_v2 = lambda z: CrunchReLUV2(init_a=0.0, init_b=0.0)(z)
    fn_v3 = lambda z: CrunchReLUV3(init_a=0.0, init_b=0.0)(z)

    def v1_formula(z):
        a, b = 0.5, 0.0
        mid = (1.0 + a) * z - a * z.pow(3)
        low = b * (z + 1.0) - 1.0
        return torch.where(z > 1.0, z, torch.where(z < -1.0, low, mid))

    specs = [
        ("GELU", fn_v1, "-", "#1f77b4"),
        ("SiLU", fn_silu, "-", "#ff7f0e"),
        ("ReLU²", fn_relu2, "-", "#2ca02c"),
        ("CrunchReLU V1 (a=0.5, b=0)", v1_formula, "--", "#d62728"),
        ("CrunchReLU V2 (a=0, b=0)", fn_v2, "-.", "#17becf"),
        ("CrunchReLU V3 (a=0, b=0)", fn_v3, ":", "#8c564b"),
    ]
    out = {}
    for name, fn, style, color in specs:
        y, x_np, g = grad_of(fn)
        out[name] = (x_np, y, g, f"{style}|{color}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=WORKSPACE_ROOT / "results")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.results_dir / f"{stamp}_analysis_activation_shapes"
    suffix = 1
    while out_dir.exists():
        out_dir = args.results_dir / f"{stamp}_analysis_activation_shapes_{suffix:02d}"
        suffix += 1
    out_dir.mkdir(parents=True, exist_ok=False)

    data = activation_values()
    with (out_dir / "curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["activation", "x", "f(x)", "f'(x)"])
        for name, (x, y, g, _) in data.items():
            for xi, yi, gi in zip(x, y, g):
                writer.writerow([name, f"{xi:.6f}", f"{yi:.8f}", f"{gi:.8f}"])

    for kind, y_index, title, ylabel, fname in [
        ("shape", 1, "Activation shapes", "f(x)", "activation_shapes.png"),
        ("grad", 2, "Activation derivatives", "f'(x)", "activation_derivatives.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
        for name, (x, y, g, style) in data.items():
            ls, color = style.split("|")
            ax.plot(x, (y, g)[y_index - 1], linestyle=ls, color=color, linewidth=1.8, label=name)
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
        ax.axvline(0.0, color="black", linewidth=0.6, alpha=0.5)
        ax.set_xlim(-3.0, 3.0)
        if kind == "shape":
            ax.set_ylim(-1.2, 4.2)
        else:
            ax.set_ylim(-1.2, 6.2)
        ax.set_xlabel("x")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        fig.tight_layout()
        fig.savefig(out_dir / fname)
        plt.close(fig)

    print(f"Wrote activation plots to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
