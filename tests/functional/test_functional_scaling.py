"""Memory accounting and streaming predictions for curve GPs."""

import pytest
import torch

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    check_curve_covariance_size,
    coordinate_posterior,
    curve_covariance,
    curve_integral_moments,
    iter_curve_marginals,
    make_functional_output_gp,
)
from robotorchan.models import KroneckerMultiTaskGP, SingleTaskVariationalGP


@pytest.fixture
def data():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        x = torch.linspace(0, 1, 7, dtype=torch.double)[:, None]
        t = torch.linspace(0, 1, 9, dtype=x.dtype)
        yield x, t, x * t + x.square() * t.square()


def test_dense_budget_includes_batches_and_precision(data):
    x, t, y = data
    model = make_functional_output_gp(x, FunctionalData(t, y))
    query = x[:3].expand(2, 3, 1)
    size = 2 * (3 * 9) ** 2 * 8
    assert check_curve_covariance_size((2, 3, 9), torch.float32) == size // 2
    with pytest.raises(MemoryError, match=str(size)):
        coordinate_posterior(model, query, t, max_covariance_bytes=size - 1)
    posterior = coordinate_posterior(model, query, t, max_covariance_bytes=size)
    with pytest.raises(MemoryError):
        curve_covariance(posterior, max_covariance_bytes=size - 1)
    assert curve_covariance(posterior, max_covariance_bytes=size).shape == (2, 27, 27)
    with pytest.raises(ValueError, match="positive"):
        check_curve_covariance_size((3, 9), torch.double, 0)


@pytest.mark.parametrize("variational", [False, True])
def test_coordinate_blocks_are_marginals(data, variational):
    x, t, y = data
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[:, 2::3] = False
    model = make_functional_output_gp(
        x, FunctionalData(t, y, mask=mask), inducing_points=6 if variational else None
    )
    if variational:
        assert isinstance(model, SingleTaskVariationalGP)
        model.fit(epochs=2, batch_size=8)
    assert len(model.raw_train_X) == int(mask.sum())
    query = x[:5].expand(2, 5, 1).clone().requires_grad_()
    joint = coordinate_posterior(model, query, t[:-1])
    assert joint.rsample(torch.Size([4])).shape == (4, 2, 5, 8)
    blocks = list(
        iter_curve_marginals(
            model,
            query,
            grid=t[:-1],
            chunk_size=2,
            node_chunk_size=3,
            max_covariance_bytes=2 * (2 * 3) ** 2 * 8,
        )
    )
    assert torch.is_grad_enabled() and len(blocks) == 3
    for parts, expected in zip(
        zip(*blocks, strict=True), (joint.mean, joint.variance), strict=True
    ):
        actual = torch.cat(parts, -2)
        assert not actual.requires_grad
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("correlated", [False, True])
def test_coefficient_marginals(data, correlated):
    x, t, y = data
    basis = FunctionalBasis.fit_fpca(t, y, 2)
    if correlated:
        model = KroneckerMultiTaskGP(x, basis.transform(y), posterior_mode="exact")
        joint = basis.restore_posterior(model.posterior(x))
    else:
        model = make_functional_output_gp(x, FunctionalData(t, y), basis=basis)
        joint = model.posterior(x)
    blocks = list(iter_curve_marginals(model, x, chunk_size=3, basis=basis if correlated else None))
    torch.testing.assert_close(torch.cat([a for a, _ in blocks]), joint.mean)
    torch.testing.assert_close(torch.cat([b for _, b in blocks]), joint.variance)


def test_unsupported_combinations(data):
    x, t, y = data
    for bad in (True, 0, 64, x):
        with pytest.raises(ValueError, match="inducing"):
            make_functional_output_gp(x, FunctionalData(t, y), inducing_points=bad)
    noisy = FunctionalData(t, y, noise_variance=torch.ones_like(y))
    with pytest.raises(ValueError, match="learned noise"):
        make_functional_output_gp(x, noisy, inducing_points=3)
    with pytest.raises(ValueError, match="fidelity"):
        make_functional_output_gp(x, FunctionalData(t, y), inducing_points=3, data_fidelity=0)
    model = make_functional_output_gp(x, noisy)
    with pytest.raises(ValueError, match="node_chunk_size"):
        list(iter_curve_marginals(model, x, chunk_size=2, grid=t, node_chunk_size=0))


@pytest.mark.parametrize("correlated", [True, False])
def test_area_covariance_fits_latent_budget(data, correlated):
    x, t, y = data
    basis = FunctionalBasis.fit_fpca(t, y, 2)
    if correlated:
        model = KroneckerMultiTaskGP(x, basis.transform(y), posterior_mode="exact")
        posterior = basis.restore_posterior(model.posterior(x[:3]))
    else:
        model = make_functional_output_gp(x, FunctionalData(t, y), basis=basis)
        posterior = model.posterior(x[:3])
    budget = (3 * 2) ** 2 * 8
    with pytest.raises(MemoryError):
        curve_covariance(posterior, max_covariance_bytes=budget)
    mean, cov = curve_integral_moments(posterior, t, max_covariance_bytes=budget)
    torch.testing.assert_close(mean, torch.trapezoid(posterior.mean, t))
    dense = curve_covariance(posterior).reshape(3, 9, 3, 9)
    expected = torch.trapezoid(torch.trapezoid(dense, t), t, dim=1)
    torch.testing.assert_close(cov, expected)
