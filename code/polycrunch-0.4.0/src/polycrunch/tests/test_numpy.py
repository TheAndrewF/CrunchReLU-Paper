import numpy as np
import pytest

from polycrunch import (
    backend_status,
    crunchrelu,
    crunchrelu_np,
    crunchrelu_np_backward,
    polyrelu,
    polyrelu_np,
    polyrelu_np_backward,
)


def test_branches_and_continuity():
    a, b = 0.35, 0.20

    # High branch: f(x) = x for x > 1
    x_high = np.array([1.5, 2.0, 10.0])
    np.testing.assert_allclose(crunchrelu_np(x_high, a=a, b=b), x_high, rtol=1e-12, atol=1e-12)

    # Low branch: f(x) = b * (x + 1) - 1 for x < -1
    x_low = np.array([-1.5, -2.0, -5.0])
    expected_low = b * (x_low + 1.0) - 1.0
    np.testing.assert_allclose(crunchrelu_np(x_low, a=a, b=b), expected_low, rtol=1e-12, atol=1e-12)

    # Continuity at x = 1 and x = -1
    np.testing.assert_allclose(crunchrelu_np(np.array([1.0]), a=a, b=b), np.array([1.0]), atol=1e-12)
    np.testing.assert_allclose(crunchrelu_np(np.array([-1.0]), a=a, b=b), np.array([-1.0]), atol=1e-12)


def test_horner_middle_branch_equivalence():
    rng = np.random.default_rng(7)
    x = rng.uniform(-1.0, 1.0, size=(16, 32))
    a, b = 0.4, 0.15

    actual = crunchrelu_np(x, a=a, b=b)
    reference = x + a * x * (1.0 - x * x)
    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)


def test_numpy_backward_finite_difference():
    rng = np.random.default_rng(123)
    # Stay away from the piecewise kinks at x = -1 and x = 1
    x = np.concatenate([
        rng.uniform(-3.0, -1.15, size=12),
        rng.uniform(-0.85, 0.85, size=24),
        rng.uniform(1.15, 3.0, size=12),
    ])
    a = np.array(0.25)
    b = np.array(0.12)
    grad_out = rng.standard_normal(x.shape)

    dx, da, db = crunchrelu_np_backward(grad_out, x, a=a, b=b)
    assert dx.shape == x.shape
    assert da.shape == ()
    assert db.shape == ()

    eps = 1e-6
    num_dx = (crunchrelu_np(x + eps, a, b) - crunchrelu_np(x - eps, a, b)) / (2.0 * eps)
    np.testing.assert_allclose(dx, grad_out * num_dx, rtol=1e-6, atol=1e-6)

    loss_plus_a = np.sum(grad_out * crunchrelu_np(x, a + eps, b))
    loss_minus_a = np.sum(grad_out * crunchrelu_np(x, a - eps, b))
    np.testing.assert_allclose(da, (loss_plus_a - loss_minus_a) / (2.0 * eps), rtol=1e-6, atol=1e-6)

    loss_plus_b = np.sum(grad_out * crunchrelu_np(x, a, b + eps))
    loss_minus_b = np.sum(grad_out * crunchrelu_np(x, a, b - eps))
    np.testing.assert_allclose(db, (loss_plus_b - loss_minus_b) / (2.0 * eps), rtol=1e-6, atol=1e-6)


def test_facade_backend_status_and_numpy_dispatch():
    status = backend_status()
    assert status["numpy"] is True

    x = np.array([-2.0, 0.0, 2.0])
    np.testing.assert_allclose(crunchrelu(x, a=0.2, b=0.1), crunchrelu_np(x, a=0.2, b=0.1))


def test_polyrelu_legacy_aliases_warn_and_match():
    x = np.array([-2.0, 0.5, 2.0])
    grad_out = np.array([0.3, -1.2, 0.7])
    expected = crunchrelu_np(x, a=0.2, b=0.1)

    with pytest.warns(DeprecationWarning, match="CrunchReLU"):
        y_facade = polyrelu(x, a=0.2, b=0.1)
    with pytest.warns(DeprecationWarning, match="crunchrelu_np"):
        y_np = polyrelu_np(x, a=0.2, b=0.1)
    np.testing.assert_allclose(y_facade, expected)
    np.testing.assert_allclose(y_np, expected)

    with pytest.warns(DeprecationWarning, match="crunchrelu_np_backward"):
        legacy = polyrelu_np_backward(grad_out, x, a=0.2, b=0.1)
    expected_backward = crunchrelu_np_backward(grad_out, x, a=0.2, b=0.1)
    for got, want in zip(legacy, expected_backward):
        np.testing.assert_allclose(got, want)
