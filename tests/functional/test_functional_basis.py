"""Numerical references for functional geometry and coefficient estimation."""

import pytest
import torch
from scipy.interpolate import BSpline

from robotorchan.functional import FunctionalBasis, FunctionalData
from robotorchan.reduction import OutputPCAReducer


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_clamped_splines(degree):
    t = torch.linspace(0, 1, 41, dtype=torch.double).square()
    breaks = t.new_tensor([0.0, 0.2, 0.7, 1.0])
    basis = FunctionalBasis.bspline(t, breaks, degree)
    knots = [0.0] * degree + breaks.tolist() + [1.0] * degree
    ref = BSpline.design_matrix(t.numpy(), knots, degree).toarray()
    torch.testing.assert_close(basis.matrix, torch.from_numpy(ref))
    torch.testing.assert_close(basis.matrix.sum(1), torch.ones_like(t))
    assert basis.gram[0, 1] > 0
    y = 3 * t + 2
    coeff = basis.transform(y)
    if degree == 1:
        torch.testing.assert_close(coeff, 3 * breaks + 2)
    torch.testing.assert_close(basis.inverse_transform(coeff), y)
    torch.testing.assert_close(coeff @ basis.gram @ coeff, torch.trapezoid(y.square(), t))


@pytest.mark.parametrize("n", [17, 65])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fourier_and_channels(n, dtype):
    t = torch.linspace(2, 6, n, dtype=dtype)
    basis = FunctionalBasis.fourier(t, 2)
    y = torch.stack((3 + torch.sin(torch.pi * (t - 2)), torch.cos(torch.pi * (t - 2) / 2)), -1)
    data = FunctionalData(t, y.unsqueeze(0))
    curves = data.values.transpose(-1, -2).requires_grad_()
    coeff = basis.transform(curves)
    expected = t.new_tensor([[[3, 0, 0, 1, 0], [0, 0, 1, 0, 0]]])
    torch.testing.assert_close(coeff, expected)
    torch.testing.assert_close(basis.gram, t.new_tensor([4, 2, 2, 2, 2]).diag())
    basis.inverse_transform(coeff).sum().backward()
    assert torch.isfinite(curves.grad).all()


def test_masked_ridge_and_rank():
    t = torch.linspace(0, 1, 5, dtype=torch.double)
    basis = FunctionalBasis.piecewise_linear(t, t[::2])
    y = t.new_tensor(
        [[1.0, torch.nan, 2.0, torch.nan, 3.0], [1.0, torch.nan, torch.nan, torch.nan, 3.0]]
    )
    mask = torch.isfinite(y)
    torch.testing.assert_close(basis.transform(y[0], mask=mask[0]), t.new_tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="Rank"):
        basis.transform(y, mask=mask)
    coeff = basis.transform(y, mask=mask, ridge=0.125)
    torch.testing.assert_close(coeff, t.new_tensor([[0.5, 4 / 3, 1.5], [0.5, 0, 1.5]]))
    with pytest.raises(ValueError, match="finite"):
        basis.transform(y)
    with pytest.raises(ValueError, match="ridge"):
        basis.transform(t, ridge=-1)


def test_fpca_energy_and_frozen_state():
    t = torch.linspace(0, 1, 21, dtype=torch.double).square()
    train = torch.stack((t, -t, t.square(), -t.square())) + 2
    full = FunctionalBasis.fit_fpca(t, train, 2)
    torch.testing.assert_close(full.gram, torch.eye(2, dtype=t.dtype))
    scores = full.transform(train)
    torch.testing.assert_close(full.inverse_transform(scores), train)
    energy = torch.trapezoid((train - train.mean(0)).square(), t)
    torch.testing.assert_close(scores.square().sum(-1), energy)
    reduced = FunctionalBasis.fit_fpca(t, train, 1)
    low = reduced.inverse_transform(reduced.transform(train))
    pca = OutputPCAReducer(1).fit(train)
    ordinary = pca.inverse_transform(pca.transform(train))

    def error(y):
        return torch.trapezoid((train - y).square(), t).sum()

    assert 0 < error(low) < error(ordinary)
    snapshot = full.state_dict()
    restored = FunctionalBasis.from_state_dict(snapshot)
    heldout = 2 + 3 * t - 4 * t.square()
    torch.testing.assert_close(restored.inverse_transform(restored.transform(heldout)), heldout)
    torch.testing.assert_close(full.state_dict(), snapshot)
    with pytest.raises(ValueError, match="rank"):
        FunctionalBasis.fit_fpca(t, train, 3)
    with pytest.raises(ValueError, match="state"):
        FunctionalBasis.from_state_dict({})


def test_domain_and_missing_support():
    t = torch.arange(5, dtype=torch.double)
    with pytest.raises(ValueError, match="support"):
        FunctionalBasis.bspline(t, t[1:])
    with pytest.raises(ValueError):
        FunctionalBasis.fourier(t, 0)
    with pytest.raises(ValueError):
        FunctionalBasis.piecewise_linear(t, t.flip(0))
    with pytest.raises(ValueError):
        FunctionalBasis.fourier(t, 1).transform(t, mask=torch.zeros_like(t, dtype=torch.bool))


def test_no_modes_in_repeated_curves():
    grid = torch.linspace(0, 1, 13)
    with pytest.raises(ValueError, match="rank"):
        FunctionalBasis.fit_fpca(grid, grid.expand(7, -1), 1)
