"""Scalar response GP checks on complete curves and finite representations."""

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.models import SingleTaskGP as NativeGP
from botorch.optim import optimize_acqf
from gpytorch.kernels import RBFKernel, ScaleKernel

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    make_functional_input_gp,
    pack_functional_inputs,
)
from robotorchan.models import MixedSingleTaskGP, SingleTaskGP
from robotorchan.physics.integral import trapezoid_weights


def test_native_feature_map_posterior_and_noise():
    t = torch.linspace(0, 1, 13, dtype=torch.double).square()
    x = torch.linspace(0, 1, 8, dtype=t.dtype)[:, None] * t
    y = torch.trapezoid(x, t)[:, None]
    noise = torch.full_like(y, 1e-4)
    gp = make_functional_input_gp(FunctionalData(t, x), y, train_Yvar=noise)
    assert type(gp) is SingleTaskGP
    root = trapezoid_weights(t).sqrt()
    ref = NativeGP(x * root, y, train_Yvar=noise, covar_module=ScaleKernel(RBFKernel()))
    test = (x[:4] + 0.02).reshape(2, 2, -1).requires_grad_()
    a = gp.posterior(test)
    b = ref.posterior(test * root)
    torch.testing.assert_close(a.mean, b.mean)
    torch.testing.assert_close(a.distribution.covariance_matrix, b.distribution.covariance_matrix)
    assert a.rsample(torch.Size([5])).shape == (5, 2, 2, 1)
    assert (gp.posterior(test, observation_noise=True).variance > a.variance).all()
    (grad,) = torch.autograd.grad(a.mean.sum(), test)
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_fitted_integral_response_and_proposal():
    t = torch.linspace(0, 1, 17, dtype=torch.double)
    basis = FunctionalBasis.piecewise_linear(t, t[[0, -1]])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        x = torch.quasirandom.SobolEngine(3, scramble=True, seed=17).draw(24).double()
        s, z = x[:, :1], x[:, 1:]
        y = z.mean(-1, keepdim=True) + 0.4 * s
        curves = FunctionalData(t, basis.inverse_transform(z[:18]))
        direct = make_functional_input_gp(curves, y[:18], covariates=s[:18])
        gp = make_functional_input_gp(z[:18], y[:18], covariates=s[:18], gram=basis.gram)
        held = x[18:]
        packed = pack_functional_inputs(basis.inverse_transform(z[18:]), s[18:])
        torch.testing.assert_close(direct.posterior(packed).mean, gp.posterior(held).mean)
        for model, test in [(gp, held), (direct, packed)]:
            model.fit(optimizer_kwargs={"options": {"maxiter": 50}})
            post = model.posterior(test)
            assert (post.mean - y[18:]).square().mean().sqrt() < 0.02
            assert torch.isfinite(post.variance).all() and (post.variance > 0).all()
            assert post.variance.mean() < y[:18].var()
        candidate, value = optimize_acqf(
            LogExpectedImprovement(gp, best_f=y[:18].max()),
            bounds=t.new_tensor([[0, 0, 0], [1, 1, 1]]),
            q=1,
            num_restarts=3,
            raw_samples=32,
        )
        assert torch.isfinite(value).all() and candidate.shape == (1, 3)
        decoded = basis.inverse_transform(candidate[:, 1:])
        assert (decoded >= 0).all() and (decoded <= 1).all()
        assert torch.trapezoid(decoded, t).item() + 0.4 * candidate[0, 0].item() > 1.2


def test_two_channels_and_categories():
    t = torch.linspace(0, 1, 8, dtype=torch.double)
    x = torch.stack([t[:, None] * t, t[:, None] * t.square()], -1)
    s = torch.stack((t, (torch.arange(8) % 2).double()), -1)
    y = t[:, None] * 5 / 6 + s[:, 1:] * 0.2
    data = FunctionalData(t, x)
    gp = make_functional_input_gp(data, y, covariates=s, cat_dims=[1])
    assert type(gp) is MixedSingleTaskGP
    expected = torch.cat((s, x[..., 0], x[..., 1]), -1)
    torch.testing.assert_close(gp.raw_train_X, expected)
    gp.fit(optimizer_kwargs={"options": {"maxiter": 20}})
    test = pack_functional_inputs(x[:2], s[:2])
    assert torch.isfinite(gp.posterior(test).mean).all()


def test_reject_ambiguous_layouts():
    t = torch.arange(4, dtype=torch.double)
    x = t.expand(3, -1)
    data = FunctionalData(t, x)
    y = x[:, :1]
    with pytest.raises(ValueError, match="incomplete"):
        pack_functional_inputs(FunctionalData(t, x, mask=x > 0))
    with pytest.raises(ValueError, match="covariates"):
        pack_functional_inputs(data, y.float())
    with pytest.raises(ValueError, match="gram"):
        make_functional_input_gp(x, y)
    with pytest.raises(ValueError, match="Gram"):
        make_functional_input_gp(x, y, gram=t[:, None])
    for kwargs in [{"cat_dims": [1]}, {"cat_dims": [0, 0]}, {"train_Yvar": y - 1}, {"gram": t}]:
        with pytest.raises(ValueError):
            make_functional_input_gp(data, y, covariates=y, **kwargs)


def test_configuration_rebuilds_native_profile_model():
    from robotorchan.configuration import build_component

    t = torch.linspace(0, 1, 7, dtype=torch.double)
    curves = FunctionalData(t, t[:, None] * t)
    x = pack_functional_inputs(curves)
    y = curves.integrate()

    def spec(kind, name, **params):
        return {"version": 1, "kind": kind, "type": name, "params": params}

    metric = spec("kernel", "FunctionalKernel", grid={"$ref": "grid"}, active_dims=list(range(7)))
    config = spec(
        "model",
        "SingleTaskGP",
        train_X={"$ref": "X"},
        train_Y={"$ref": "Y"},
        covar_module=spec("kernel", "ScaleKernel", base_kernel=metric),
    )
    native = build_component(config, references={"X": x, "Y": y, "grid": t})
    direct = make_functional_input_gp(curves, y)
    test = x[:3] + 0.01
    torch.testing.assert_close(native.posterior(test).mean, direct.posterior(test).mean)
