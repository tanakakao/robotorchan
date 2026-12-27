"""Curve response contracts across irregular, fixed-basis and tensor outputs."""

import pytest
import torch

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    coordinate_posterior,
    make_functional_output_gp,
)
from robotorchan.models import HigherOrderGP, ReducedGP, SingleTaskGP


def test_observed_rows_channel_noise_and_joint_covariance():
    x = torch.tensor([[0.0], [0.6], [1.0]], dtype=torch.double)
    g = x.new_tensor([0, 0.2, 1])
    h = x.new_tensor([0.1, 0.8])
    y = x.new_tensor([[1.0, torch.nan, 2.0], [3.0, 4.0, 5.0]])
    z = x.new_tensor([[6.0, 7.0]])

    def block(t, v):
        data = torch.stack((torch.zeros_like(v), v), -1)
        return FunctionalData(t, data, mask=data.isfinite(), noise_variance=data * 0.001)

    model = make_functional_output_gp(x, [block(g, y), block(h, z)], channel=1)
    assert type(model) is SingleTaskGP
    expected = x.new_tensor([[0, 0], [0, 1], [0.6, 0], [0.6, 0.2], [0.6, 1], [1, 0.1], [1, 0.8]])
    torch.testing.assert_close(model.raw_train_X, expected)
    torch.testing.assert_close(model.raw_train_Y, x.new_tensor([1, 2, 3, 4, 5, 6, 7])[:, None])
    torch.testing.assert_close(model.raw_train_Yvar, model.raw_train_Y * 0.001)
    test = x.new_tensor([[[0.25], [0.35]], [[0.4], [0.45]]], requires_grad=True)
    nodes = x.new_tensor([0.53, 0.37, 0.46])
    p = coordinate_posterior(model, test, nodes)
    manual = torch.stack([torch.cartesian_prod(row[:, 0], nodes) for row in test])
    reference = model.posterior(manual)
    torch.testing.assert_close(p.mean, reference.mean.reshape(2, 2, 3))
    torch.testing.assert_close(p.variance, reference.variance.reshape(2, 2, 3))
    cov = p.distribution.covariance_matrix
    torch.testing.assert_close(cov, reference.distribution.covariance_matrix)
    assert cov[0, 0, 4].abs() > 1e-7
    assert p.rsample(torch.Size([4])).shape == (4, 2, 2, 3)
    (grad,) = torch.autograd.grad(p.mean.sum(), test)
    assert torch.isfinite(grad).all() and grad.norm() > 0
    single = coordinate_posterior(model, x[:1], nodes[:1])
    assert single.mean.shape == (1, 1)
    assert single.rsample(torch.Size([3])).shape == (3, 1, 1)


def test_sparse_fit_and_new_coordinates():
    x = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    grid = torch.linspace(0, 1, 9, dtype=x.dtype)
    y = x + grid.square()
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[::2, 1::2] = False
    model = make_functional_output_gp(
        x, FunctionalData(grid, y.masked_fill(~mask, torch.nan), mask)
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 35}})
    query = x.new_tensor([[0.33], [0.71]])
    t = x.new_tensor([0.13, 0.45, 0.84])
    p = coordinate_posterior(model, query, t)
    assert (p.mean - query - t.square()).abs().max() < 0.03
    assert (p.variance > 0).all()
    outside = t + 1
    with pytest.raises(ValueError, match="range"):
        coordinate_posterior(model, query, outside)
    assert torch.isfinite(
        coordinate_posterior(model, query, outside, allow_extrapolation=True).mean
    ).all()


def test_basis_restoration_and_joint_samples():
    x = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    t = torch.linspace(0, 1, 13, dtype=x.dtype)
    y = x * t + x.square() * (1 - t)
    basis = FunctionalBasis.fit_fpca(t, y, 2)
    model = make_functional_output_gp(x, FunctionalData(t, y), basis=basis)
    assert type(model) is ReducedGP
    model.fit(optimizer_kwargs={"options": {"maxiter": 35}})
    query = x.new_tensor([[0.25], [0.69]])
    p = model.posterior(query)
    assert (p.mean - query * t - query.square() * (1 - t)).abs().max() < 0.03
    assert (p.variance > 0).all()
    draws = p.rsample(torch.Size([32]))
    assert draws.shape == (32, 2, 13)
    torch.testing.assert_close(basis.inverse_transform(basis.transform(draws)), draws)
    restored = make_functional_output_gp(x, FunctionalData(t, y), basis=basis)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.posterior(query).mean, p.mean)


def test_structured_complete_tensor_route():
    x = torch.linspace(0, 1, 6, dtype=torch.double)[:, None]
    t = x.new_tensor([0, 0.5, 1])
    y = torch.stack([x + t, x.square() - t], -1)
    model = HigherOrderGP(x, y)
    p = model.posterior(x[:2] + 0.03)
    assert p.mean.shape == (2, 3, 2)
    assert torch.isfinite(p.mean).all()


def test_unsupported_layouts():
    x = torch.linspace(0, 1, 4, dtype=torch.double)[:, None]
    t = x.new_tensor([0, 0.2, 1])
    data = FunctionalData(t, x + t)
    basis = FunctionalBasis.piecewise_linear(t, t[[0, -1]])
    noisy = FunctionalData(t, x + t, noise_variance=torch.ones_like(x + t))
    missing = FunctionalData(t, x + t, mask=(x + t) > 0)
    for item in (noisy, missing, FunctionalData(t + 0.1, x + t)):
        with pytest.raises(ValueError):
            make_functional_output_gp(x, item, basis=basis)
    with pytest.raises(ValueError, match="noise"):
        make_functional_output_gp(x.repeat(2, 1), [data, noisy])
    with pytest.raises(ValueError, match="metadata"):
        make_functional_output_gp(x.repeat(2, 1), [data, FunctionalData(t, x + t, grid_unit="s")])
    with pytest.raises(ValueError, match="channel"):
        make_functional_output_gp(x, data, channel=1)
    with pytest.raises(ValueError, match="design"):
        make_functional_output_gp(x[:2], data)


def test_channel_selection_and_native_configuration():
    from robotorchan.configuration import build_component

    x = torch.linspace(0, 1, 5, dtype=torch.double)[:, None]
    t = x.new_tensor([0.0, 0.4, 1.0])
    data = FunctionalData(t, torch.stack((x + t, x - t), -1))
    with pytest.raises(ValueError, match="Select a channel"):
        make_functional_output_gp(x, data)
    model = make_functional_output_gp(x, data, channel=1)
    spec = {
        "version": 1,
        "kind": "model",
        "type": "SingleTaskGP",
        "params": {"train_X": {"$ref": "rows"}, "train_Y": {"$ref": "observed"}},
    }
    rebuilt = build_component(
        spec, references={"rows": model.raw_train_X, "observed": model.raw_train_Y}
    )
    query = x.new_tensor([[0.31]])
    p = coordinate_posterior(model, query, t)
    other = coordinate_posterior(rebuilt, query, t)
    torch.testing.assert_close(p.mean, other.mean)
    torch.testing.assert_close(p.variance, other.variance)
