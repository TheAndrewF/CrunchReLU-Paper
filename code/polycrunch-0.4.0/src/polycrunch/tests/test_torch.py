import numpy as np
import pytest

torch = pytest.importorskip("torch")

from polycrunch.numpy.ops import crunchrelu_np, crunchrelu_np_backward
from polycrunch.torch import CrunchReLU, PolyReLU, crunchrelu_torch, polyrelu_torch


def test_torch_matches_numpy_forward_and_backward():
    rng = np.random.default_rng(42)
    x_np = rng.uniform(-3.0, 3.0, size=(8, 16))
    a_np = np.float64(0.3)
    b_np = np.float64(0.18)
    g_np = rng.standard_normal(x_np.shape)

    y_np = crunchrelu_np(x_np, a_np, b_np)
    dx_np, da_np, db_np = crunchrelu_np_backward(g_np, x_np, a_np, b_np)

    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    a_t = torch.tensor(a_np, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)

    y_t = crunchrelu_torch(x_t, a_t, b_t, use_cuda_kernel=False)
    y_t.backward(torch.tensor(g_np, dtype=torch.float64))

    np.testing.assert_allclose(y_np, y_t.detach().numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dx_np, x_t.grad.numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(da_np, a_t.grad.numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(db_np, b_t.grad.numpy(), rtol=1e-12, atol=1e-12)


def test_torch_gradcheck_eager():
    x = torch.cat([
        torch.linspace(-2.8, -1.2, 5),
        torch.linspace(-0.8, 0.8, 6),
        torch.linspace(1.2, 2.8, 5),
    ]).to(torch.float64).requires_grad_(True)
    a = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.10, dtype=torch.float64, requires_grad=True)

    def fn(inp, pa, pb):
        return crunchrelu_torch(inp, pa, pb, use_cuda_kernel=False)

    assert torch.autograd.gradcheck(fn, (x, a, b), eps=1e-6, atol=1e-5)


def test_crunchrelu_module_training_step():
    torch.manual_seed(0)
    mod = CrunchReLU(init_a=0.2, init_b=0.1, use_cuda_kernel=False)
    opt = torch.optim.SGD(mod.parameters(), lr=0.05)

    x = torch.randn(16, 32)
    target = torch.tanh(x)

    loss_before = (mod(x) - target).pow(2).mean()
    opt.zero_grad()
    loss_before.backward()
    assert mod.a.grad is not None and mod.b.grad is not None
    opt.step()

    loss_after = (mod(x) - target).pow(2).mean()
    assert torch.isfinite(loss_after)


def test_crunchrelu_module_per_channel():
    torch.manual_seed(1)
    mod = CrunchReLU(init_a=0.1, init_b=0.05, per_channel=True, features=8, use_cuda_kernel=False)
    assert mod.a.shape == (8,) and mod.b.shape == (8,)

    x = torch.randn(4, 8)
    y = mod(x)
    y.square().mean().backward()
    assert mod.a.grad is not None and mod.a.grad.shape == (8,)
    assert mod.b.grad is not None and mod.b.grad.shape == (8,)


def test_polyrelu_legacy_aliases_warn_and_match():
    x = torch.tensor([-2.0, 0.5, 2.0], requires_grad=True)
    a = torch.tensor(0.2, requires_grad=True)
    b = torch.tensor(0.1, requires_grad=True)
    grad_out = torch.tensor([0.3, -1.2, 0.7])

    with pytest.warns(DeprecationWarning, match="crunchrelu_torch"):
        y_legacy = polyrelu_torch(x, a, b, use_cuda_kernel=False)
    y_legacy.backward(grad_out)

    x2 = x.detach().clone().requires_grad_(True)
    a2 = a.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    y_new = crunchrelu_torch(x2, a2, b2, use_cuda_kernel=False)
    y_new.backward(grad_out)

    torch.testing.assert_close(y_legacy, y_new)
    torch.testing.assert_close(x.grad, x2.grad)
    torch.testing.assert_close(a.grad, a2.grad)
    torch.testing.assert_close(b.grad, b2.grad)

    with pytest.warns(DeprecationWarning, match="CrunchReLU"):
        legacy_mod = PolyReLU(init_a=0.1, init_b=0.2, use_cuda_kernel=False)
    assert isinstance(legacy_mod, CrunchReLU)
    assert legacy_mod.a.ndim == 0 and legacy_mod.b.ndim == 0
