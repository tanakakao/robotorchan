"""Analytic distances, posterior equivalence and composable functional GP kernels."""

import pytest
import torch
from gpytorch.kernels import LinearKernel, MaternKernel, RBFKernel

from robotorchan.configuration import build_component, list_configurable_components
from robotorchan.functional import FunctionalBasis, FunctionalKernel
from robotorchan.models import MixedSingleTaskGP, SingleTaskGP


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [0.0, 0.4])
def test_weighted_metric_batch_and_psd(dtype, scale):
    t = torch.tensor([0.0, 0.1, 0.3, 1.0], dtype=dtype)
    w = t.new_tensor([0.0, 0.0, 1.0, 2.0])
    k = FunctionalKernel(t, weights=w, derivative_scale=scale)
    k.base_kernel.lengthscale = 1.0
    x = torch.stack([0 * t, t, t.square(), t]).repeat(2, 1, 1)
    cov = k(x).to_dense()
    expected = torch.trapezoid(t.square() * w, t) + scale**2 * torch.trapezoid(w, t)
    torch.testing.assert_close(cov[0, 0, 1], torch.exp(-expected / 2))
    torch.testing.assert_close(k(x, diag=True), cov.diagonal(dim1=-2, dim2=-1))
    assert torch.linalg.eigvalsh(cov).min() >= -20 * torch.finfo(dtype).eps
    assert k(x[:, :2], x).to_dense().shape == (2, 2, 4)


def test_refinement_and_units():
    for n in [33, 65, 129]:
        t = torch.linspace(0, 2, n, dtype=torch.double)
        k = FunctionalKernel(t, derivative_scale=0.5)
        k.base_kernel.lengthscale = 1.0
        cov = k(t[None], torch.zeros_like(t[None])).to_dense().item()
        exact = torch.exp(t.new_tensor(-0.5 * (8 / 3 + 0.5))).item()
        assert abs(cov - exact) < 1.5e-4


def test_semidefinite_and_invalid_metrics():
    g = torch.ones(2, 2, dtype=torch.double)
    k = FunctionalKernel(gram=g)
    torch.testing.assert_close(k.features(g.new_tensor([1, -1.0])), g.new_zeros(2))
    for bad in ([[1.0, 2.0], [2.0, 1.0]], [[1.0, 0.0], [1.0, 1.0]], [[torch.nan]]):
        with pytest.raises(ValueError):
            FunctionalKernel(gram=g.new_tensor(bad))
    t = torch.arange(3, dtype=torch.double)
    for kwargs in ({"gram": g}, {"weights": -t}, {"derivative_scale": -1}, {"weights": t[:2]}):
        with pytest.raises(ValueError):
            FunctionalKernel(t, **kwargs)
    with pytest.raises(ValueError):
        FunctionalKernel(t.flip(0))
    with pytest.raises(ValueError):
        FunctionalKernel(t).features(t[:-1])


def test_coefficients_and_curves_have_equal_posteriors_and_gradients():
    t = torch.linspace(0, 1, 17, dtype=torch.double).square()
    basis = FunctionalBasis.piecewise_linear(t, t[::8])
    a = torch.linspace(0.05, 0.95, 8, dtype=t.dtype)
    train = torch.stack((a, a.square(), 1 - a), -1)
    y = a.sin()[:, None]
    curves = SingleTaskGP(basis.inverse_transform(train), y, covar_module=FunctionalKernel(t))
    coeff = SingleTaskGP(train, y, covar_module=FunctionalKernel(gram=basis.gram))
    x = t.new_tensor(
        [[[0.2, 0.3, 0.7], [0.1, 0.4, 0.6]], [[0.6, 0.1, 0.8], [0.4, 0.7, 0.3]]], requires_grad=True
    )
    p = curves.posterior(basis.inverse_transform(x))
    q = coeff.posterior(x)
    assert q.mean.shape == (2, 2, 1)
    torch.testing.assert_close(p.mean, q.mean)
    torch.testing.assert_close(p.distribution.covariance_matrix, q.distribution.covariance_matrix)
    (ga,) = torch.autograd.grad(p.mean.sum(), x)
    (gb,) = torch.autograd.grad(q.mean.sum(), x)
    torch.testing.assert_close(ga, gb)
    assert gb.norm() > 0


def test_composition_and_config():
    t = torch.linspace(0, 1, 5, dtype=torch.double)
    assert "FunctionalKernel" in list_configurable_components("kernel")
    spec = {
        "version": 1,
        "kind": "kernel",
        "type": "FunctionalKernel",
        "params": {
            "grid": {"$ref": "grid"},
            "active_dims": [1, 2, 3, 4, 5],
            "base_kernel": {
                "version": 1,
                "kind": "kernel",
                "type": "MaternKernel",
                "params": {"nu": 1.5},
            },
        },
    }
    f = build_component(spec, references={"grid": t})
    assert isinstance(f.base_kernel, MaternKernel)
    scalar = RBFKernel(active_dims=[0]).double()
    x = torch.cat([t[:, None], t[:, None] * t], 1)
    a = scalar(x).to_dense()
    b = FunctionalKernel(t, base_kernel=MaternKernel(nu=1.5))(x[:, 1:]).to_dense()
    torch.testing.assert_close((scalar + f)(x).to_dense(), a + b)
    torch.testing.assert_close((scalar * f)(x).to_dense(), a * b)
    linear = FunctionalKernel(t, base_kernel=LinearKernel())
    linear.base_kernel.variance = 1.0
    torch.testing.assert_close(
        linear(x[:, 1:]).to_dense(), torch.outer(t, t) * torch.trapezoid(t * t, t)
    )


def test_mixed_native_factory():
    t = torch.linspace(0, 1, 5, dtype=torch.double)
    x = torch.cat([t[:, None] * t, (t > 0.5).double()[:, None]], 1)

    def factory(batch_shape, ard_num_dims, active_dims):
        return FunctionalKernel(
            t, active_dims=active_dims, base_kernel=RBFKernel(batch_shape=batch_shape)
        )

    model = MixedSingleTaskGP(x, t[:, None], cat_dims=[5], cont_kernel_factory=factory)
    assert torch.isfinite(model.posterior(x[:2]).mean).all()


def test_h1_projection_gradients_and_device_transfer():
    grid = torch.linspace(0, 1, 9, dtype=torch.double)
    kernel = FunctionalKernel(grid, derivative_scale=0.2)
    a = grid[None].clone().requires_grad_()
    b = grid.square()[None]
    assert torch.autograd.gradcheck(lambda z: kernel(z, b).to_dense(), (a,))
    kernel(a, b).to_dense().sum().backward()
    assert kernel.base_kernel.raw_lengthscale.grad.abs().item() > 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    moved = kernel.to(device=device, dtype=torch.float32)
    assert moved.features(b.to(device=device, dtype=torch.float32)).device.type == device


def test_coefficient_config_and_fixed_metric_state():
    g = torch.tensor([[2.0, 0.5], [0.5, 1.0]], dtype=torch.double)
    spec = {
        "version": 1,
        "kind": "kernel",
        "type": "FunctionalKernel",
        "params": {"gram": {"$ref": "G"}},
    }
    k = build_component(spec, references={"G": g})
    x = torch.eye(2, dtype=g.dtype)
    torch.testing.assert_close(k.features(x) @ k.features(x).T, g)
    restored = FunctionalKernel(gram=x)
    restored.load_state_dict(k.state_dict())
    torch.testing.assert_close(k(x).to_dense(), restored(x).to_dense())
