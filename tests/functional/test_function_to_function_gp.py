"""Paired response tests on disjoint design splits and independent grids."""

import pytest
import torch

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    coordinate_posterior,
    make_function_to_function_gp,
    pack_functional_inputs,
)
from robotorchan.models import ReducedGP, SingleTaskGP


@pytest.mark.parametrize("use_basis", [True, False])
def test_paired_fit_vectorization_and_frozen_transforms(use_basis):
    u = torch.linspace(0, 1, 13, dtype=torch.double).square()
    t = torch.linspace(0, 1, 9, dtype=u.dtype)
    a, b, s = (
        torch.quasirandom.SobolEngine(3, scramble=True, seed=17).draw(22).double().split(1, -1)
    )
    profiles = a + b * u
    y = a + b * (t - 0.25) + (s - a + 0.25 * b) * torch.exp(-4 * t)
    train = FunctionalData(u, profiles[:18])
    ib = FunctionalBasis.piecewise_linear(u, u[[0, -1]])
    ob = FunctionalBasis.fit_fpca(t, y[:18], 3)
    if use_basis:
        outputs = FunctionalData(t, y[:18])
    else:
        outputs = []
        for i in range(18):
            idx = [0, 1 + i % 2, 3 + i % 2, 5 + i % 2, 8]
            outputs.append(FunctionalData(t[idx], y[i : i + 1, idx]))
    model = make_function_to_function_gp(
        train, outputs, covariates=s[:18], input_basis=ib, output_basis=ob if use_basis else None
    )
    assert type(model) is (ReducedGP if use_basis else SingleTaskGP)
    assert model.raw_train_X.size(0) == (18 if use_basis else 90)
    model.fit(optimizer_kwargs={"options": {"maxiter": 45}})
    query = pack_functional_inputs(FunctionalData(u, profiles[18:]), s[18:]).reshape(2, 2, -1)
    query.requires_grad_()

    def predict(x):
        return model.posterior(x) if use_basis else coordinate_posterior(model, x, t)

    p = predict(query)
    assert p.mean.shape == p.variance.shape == (2, 2, 9)
    assert p.rsample(torch.Size([5])).shape == (5, 2, 2, 9)
    assert torch.isfinite(p.variance).all() and (p.variance >= 0).all()
    assert (p.mean - y[18:].reshape(2, 2, 9)).square().mean().sqrt() < 0.04
    individual = torch.cat([predict(row[None]).mean for row in query.flatten(0, 1)])
    torch.testing.assert_close(p.mean.flatten(0, 1), individual, atol=1e-6, rtol=1e-5)
    (grad,) = torch.autograd.grad(p.mean.sum(), query)
    assert torch.isfinite(grad).all()
    assert grad[..., 0].norm() > 0 and grad[..., 1:].norm() > 0
    # A subsequent change to the caller's tensors cannot rotate the fitted model.
    ib.matrix.zero_()
    ob.matrix.zero_()
    ob.mean.zero_()
    torch.testing.assert_close(predict(query).mean, p.mean)


def test_projected_distance_matches_nonorthogonal_coefficient_metric():
    u = torch.linspace(0, 1, 11, dtype=torch.double).square()
    basis = FunctionalBasis.piecewise_linear(u, u[[0, 3, 10]])
    curves = torch.stack((u, u.sin(), u.square(), 2 * u))
    t = u.new_tensor([0, 0.5, 1])
    outputs = FunctionalData(t, curves[:, :3])
    model = make_function_to_function_gp(FunctionalData(u, curves), outputs, input_basis=basis)
    coeff = basis.transform(curves)
    delta = coeff[:, None, :] - coeff[None, :, :]
    expected = ((delta @ basis.gram) * delta).sum(-1)
    kernel = model.covar_module.base_kernel.kernels[0]
    actual = torch.cdist(kernel.features(curves), kernel.features(curves)).square()
    torch.testing.assert_close(actual, expected)


def test_raw_channels_and_partial_noise():
    t = torch.linspace(0, 1, 6, dtype=torch.double)
    x = FunctionalData(t, torch.stack([t[:, None] * t, t[:, None] + t], -1))
    v = t[::2]
    y = t[:, None] + v
    mask = y > 0
    data = FunctionalData(v, y, mask=mask, noise_variance=torch.full_like(y, 0.01))
    model = make_function_to_function_gp(x, data)
    assert model.raw_train_X.shape == (17, 13)
    torch.testing.assert_close(model.raw_train_Yvar, y[mask].new_full((17, 1), 0.01))
    p = coordinate_posterior(model, pack_functional_inputs(x)[:2], v)
    assert p.mean.shape == (2, 3) and torch.isfinite(p.mean).all()


def test_invalid_pairing():
    t = torch.linspace(0, 1, 7, dtype=torch.double)
    y = t[:, None] * t
    data = FunctionalData(t, y)
    wrong = FunctionalBasis.piecewise_linear(t + 1, t[[0, -1]] + 1)
    for kwargs in (
        {"input_basis": wrong},
        {"output_basis": wrong},
        {"input_basis": FunctionalBasis(t, torch.ones_like(y))},
    ):
        with pytest.raises(ValueError):
            make_function_to_function_gp(data, data, **kwargs)
    with pytest.raises(ValueError, match="design"):
        make_function_to_function_gp(data, FunctionalData(t, y[:-1]))
    with pytest.raises(ValueError, match="incomplete"):
        make_function_to_function_gp(FunctionalData(t, y, mask=y > 0), data)


def test_coordinate_configuration_equivalence():
    from robotorchan.configuration import build_component

    def spec(kind, name, **params):
        return {"version": 1, "kind": kind, "type": name, "params": params}

    t = torch.linspace(0, 1, 5, dtype=torch.double)
    x = FunctionalData(t, t[:, None] * t)
    y = FunctionalData(t[::2], t[:, None] + t[::2])
    model = make_function_to_function_gp(x, y)
    product = spec(
        "kernel",
        "ProductKernel",
        kernels=[
            spec("kernel", "FunctionalKernel", grid={"$ref": "grid"}, active_dims=list(range(5))),
            spec("kernel", "RBFKernel", active_dims=[5]),
        ],
    )
    config = spec(
        "model",
        "SingleTaskGP",
        train_X={"$ref": "rows"},
        train_Y={"$ref": "values"},
        covar_module=spec("kernel", "ScaleKernel", base_kernel=product),
    )
    rebuilt = build_component(
        config, references={"rows": model.raw_train_X, "values": model.raw_train_Y, "grid": t}
    )
    test = pack_functional_inputs(x)[:2] + 0.05
    direct = coordinate_posterior(model, test, t)
    other = coordinate_posterior(rebuilt, test, t)
    torch.testing.assert_close(direct.mean, other.mean)
    torch.testing.assert_close(
        direct.distribution.covariance_matrix, other.distribution.covariance_matrix
    )
