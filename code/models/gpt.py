"""Small decoder-only GPT for matched activation comparisons.

Design goals:
- One architecture, one initialization order, and one random seed produce the
  same backbone weights for every activation (only the MLP activation differs).
- Parameter-count matching against CrunchReLU's learnable ``a, b`` scalars via
  an explicit, unused ``param_match_dummy`` parameter vector (documented in the
  run summary). Baseline parameter counts then equal the CrunchReLU count.
- Full shapes are static so the model can run eager or under ``torch.compile``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from activations.crunchrelu import CrunchReLU
from activations.crunchrelu_variants import CrunchReLUV2, CrunchReLUV3, ScaledCrunchReLUV1
from polycrunch.torch import crunchrelu_torch


class SquaredReLU(nn.Module):
    """ReLU-squared activation (``relu(x) ** 2``)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).square()


class FixedCrunchReLU(nn.Module):
    """Parameter-free CrunchReLU with fixed ``a, b`` (diagnostic ablation)."""

    def __init__(self, a: float = 0.5, b: float = 0.0) -> None:
        super().__init__()
        self.a = float(a)
        self.b = float(b)
        self.register_buffer("_a_t", torch.tensor(self.a), persistent=False)
        self.register_buffer("_b_t", torch.tensor(self.b), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pure PyTorch path for compile compatibility; same contract as package.
        a = self._a_t.to(dtype=x.dtype)
        b = self._b_t.to(dtype=x.dtype)
        return crunchrelu_torch(x, a, b, use_cuda_kernel=False)

    def extra_repr(self) -> str:
        return f"a={self.a}, b={self.b}"


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 4
    n_embd: int = 256
    d_ff: int = 1024
    activation: str = "gelu"
    crunch_init_a: float = 0.5
    crunch_init_b: float = 0.0
    use_cuda_kernel: bool = True
    bias: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def build_activation(
    name: str,
    *,
    crunch_init_a: float = 0.5,
    crunch_init_b: float = 0.0,
    use_cuda_kernel: bool = True,
) -> nn.Module:
    """Return a fresh activation module for the requested registry name."""
    if name == "gelu":
        return nn.GELU(approximate="none")
    if name == "silu":
        return nn.SiLU()
    if name == "relu2":
        return SquaredReLU()
    if name == "crunchrelu":
        return CrunchReLU(
            init_a=crunch_init_a,
            init_b=crunch_init_b,
            per_channel=False,
            use_cuda_kernel=use_cuda_kernel,
        )
    if name == "crunchrelu_fixed":
        return FixedCrunchReLU(a=crunch_init_a, b=crunch_init_b)
    if name == "crunchrelu_v2":
        return CrunchReLUV2(init_a=crunch_init_a, init_b=crunch_init_b)
    if name == "crunchrelu_v1_scaled":
        return ScaledCrunchReLUV1(
            init_a=crunch_init_a,
            init_b=crunch_init_b,
            scale=0.4,
            use_cuda_kernel=use_cuda_kernel,
        )
    if name == "crunchrelu_v2_fixed":
        # Parameter-free evaluation of the V2 math with fixed (a, b).
        return _FixedCrunchReLUV2(a=crunch_init_a, b=crunch_init_b)
    if name == "crunchrelu_v3":
        return CrunchReLUV3(init_a=crunch_init_a, init_b=crunch_init_b)
    if name == "crunchrelu_v3_fixed":
        return _FixedCrunchReLUV3(a=crunch_init_a, b=crunch_init_b)
    raise ValueError(
        f"Unknown activation '{name}'. Choose from gelu, silu, relu2, "
        "crunchrelu, crunchrelu_fixed, crunchrelu_v2, crunchrelu_v2_fixed, "
        "crunchrelu_v3, crunchrelu_v3_fixed, crunchrelu_v1_scaled."
    )


class _FixedCrunchReLUV2(nn.Module):
    """Parameter-free V2 math (ablation: does learning a,b matter?)."""

    def __init__(self, a: float = 0.0, b: float = 0.0) -> None:
        super().__init__()
        self.a = float(a)
        self.b = float(b)
        self.register_buffer("_a_t", torch.tensor(self.a), persistent=False)
        self.register_buffer("_b_t", torch.tensor(self.b), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self._a_t.to(dtype=x.dtype)
        b = self._b_t.to(dtype=x.dtype)
        c3 = 0.25 * a
        c2 = 0.25 * (1.0 - a)
        c1 = 0.5 - 0.25 * a
        c0 = 0.25 * (1.0 + a)
        xc = x.clamp(-1.0, 1.0)
        mid = ((c3 * xc + c2) * xc + c1) * xc + c0
        low = b * (x + 1.0)
        return torch.where(x > 1.0, x, torch.where(x < -1.0, low, mid))

    def extra_repr(self) -> str:
        return f"variant=v2_fixed, a={self.a}, b={self.b}"


class _FixedCrunchReLUV3(nn.Module):
    """Parameter-free V3 math (ablation: does learning a,b matter?)."""

    def __init__(self, a: float = 0.0, b: float = 0.0) -> None:
        super().__init__()
        self.a = float(a)
        self.b = float(b)
        self.register_buffer("_a_t", torch.tensor(self.a), persistent=False)
        self.register_buffer("_b_t", torch.tensor(self.b), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self._a_t.to(dtype=x.dtype)
        b = self._b_t.to(dtype=x.dtype)
        c3 = 0.25 * (1.0 + a)
        c2 = 0.5 - 0.25 * a
        c1 = 0.25 - 0.25 * a
        c0 = 0.25 * a
        xc = x.clamp(-1.0, 1.0)
        mid = ((c3 * xc + c2) * xc + c1) * xc + c0
        low = b * (x + 1.0)
        return torch.where(x > 1.0, x * x, torch.where(x < -1.0, low, mid))

    def extra_repr(self) -> str:
        return f"variant=v3_fixed, a={self.a}, b={self.b}"


_CRUNCHLIKE = (CrunchReLU, CrunchReLUV2, CrunchReLUV3, ScaledCrunchReLUV1)


def activation_label(cfg: GPTConfig) -> str:
    if cfg.activation in {
        "crunchrelu",
        "crunchrelu_fixed",
        "crunchrelu_v2",
        "crunchrelu_v2_fixed",
        "crunchrelu_v3",
        "crunchrelu_v3_fixed",
        "crunchrelu_v1_scaled",
    }:
        mode = (
            "fixed"
            if cfg.activation.endswith("_fixed")
            else "learned"
        )
        return (
            f"{cfg.activation}(a0={cfg.crunch_init_a:g},b0={cfg.crunch_init_b:g}"
            f",{mode})"
        )
    return cfg.activation


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = cfg.dropout if hasattr(cfg, "dropout") else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, cfg.d_ff, bias=cfg.bias)
        self.act = build_activation(
            cfg.activation,
            crunch_init_a=cfg.crunch_init_a,
            crunch_init_b=cfg.crunch_init_b,
            use_cuda_kernel=cfg.use_cuda_kernel,
        )
        self.c_proj = nn.Linear(cfg.d_ff, cfg.n_embd, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.act(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig, target_param_count: int | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self.apply(self._init_weights)
        # GPT-2 style residual projection scaling.
        residual_std = 0.02 / math.sqrt(2.0 * cfg.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

        self.param_match_dummy_count = 0
        if target_param_count is not None:
            current = self.param_count()
            delta = int(target_param_count) - current
            if delta < 0:
                raise ValueError(
                    f"target_param_count={target_param_count} is smaller than the "
                    f"model's raw parameter count {current}."
                )
            if delta > 0:
                # Unused, zero-initialized padding so total/trainable counts match
                # the reference (CrunchReLU) model exactly. It receives no gradient
                # and does not enter the forward pass.
                self.param_match_dummy = nn.Parameter(torch.zeros(delta), requires_grad=True)
                self.param_match_dummy_count = delta

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def activation_param_count(self) -> int:
        total = 0
        for module in self.modules():
            if isinstance(module, _CRUNCHLIKE):
                total += sum(p.numel() for p in module.parameters())
        return total

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b, t = idx.shape
        if t > self.cfg.block_size:
            raise ValueError(f"Sequence length {t} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(t, device=idx.device, dtype=torch.long)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def raw_param_count(cfg: GPTConfig) -> int:
    """Parameter count of an unpadded model for the given config."""
    with torch.device("meta"):
        return GPT(cfg).param_count()
