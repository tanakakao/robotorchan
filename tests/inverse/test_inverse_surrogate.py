from dataclasses import replace

import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.models.deterministic import GenericDeterministicModel
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal
from torch.distributions import Independent, MultivariateNormal, Normal, StudentT

from robotorchan.inverse import (
    BoTorchForward,
    InversePosterior,
    InverseProblem,
    evaluate_surrogate,
    fit_inverse_map,
)


class _CorrelatedModel(Model):
    """Exact two-output test posterior with known cross-site and cross-output blocks."""

    def __init__(self, interleaved):
        super().__init__()
        self.interleaved = interleaved
        self.calls = 0

    @property
    def batch_shape(self):
        return torch.Size()

    def posterior(self, X, *, observation_noise):
        self.calls += 1
        assert observation_noise is False
        mean = torch.cat((X, X.square()), -1)
        sites = X.new_tensor([[1.0, 0.5], [0.5, 2.0]])
        outputs = X.new_tensor([[1.0, 0.3], [0.3, 1.5]])
        cov = torch.kron(sites, outputs) if self.interleaved else torch.kron(outputs, sites)
        return GPyTorchPosterior(
            MultitaskMultivariateNormal(
                mean, cov.expand(*X.shape[:-2], 4, 4), interleaved=self.interleaved
            )
        )


@pytest.mark.parametrize("interleaved", [True, False])
def test_joint_sites_and_outputs_follow_mask_and_batches(interleaved):
    model = _CorrelatedModel(interleaved)
    forward = BoTorchForward(model, input_map=lambda t: torch.stack((t, t + 1), -2))
    y = torch.tensor([[1.0, float("nan")], [2.0, 3.0]], dtype=torch.double)
    p = InverseProblem(parameter_dim=1, observed=y, mask=y.isfinite(), forward=forward)
    theta = torch.arange(6, dtype=y.dtype).reshape(2, 3, 1).requires_grad_()
    result, cov = evaluate_surrogate(p, theta)
    assert model.calls == 1
    assert result.indices.tolist() == [0, 2, 3]
    torch.testing.assert_close(
        result.predicted, torch.cat((theta, theta + 1, (theta + 1).square()), -1)
    )
    expected = y.new_tensor([[1.0, 0.5, 0.15], [0.5, 2.0, 0.6], [0.15, 0.6, 3.0]])
    torch.testing.assert_close(cov, expected.expand(2, 3, 3, 3))
    gradient = torch.autograd.grad(result.predicted.sum(), theta)[0]
    torch.testing.assert_close(gradient, 2 * theta + 4)
    with pytest.raises(MemoryError):
        evaluate_surrogate(p, theta, max_covariance_bytes=6 * 4 * 4 * 8 - 1)


def test_native_multioutput_latent_and_singleton_shapes():
    x = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    y = torch.cat((x.square(), x.sin()), dim=-1)
    model = SingleTaskGP(x, y, torch.full_like(y, 0.02))
    p = InverseProblem(parameter_dim=1, observed=y[0], forward=BoTorchForward(model))
    theta = x.new_tensor([0.45], requires_grad=True)
    result, cov = evaluate_surrogate(p, theta)
    expected = model.posterior(theta[None], observation_noise=False)
    torch.testing.assert_close(result.predicted, expected.mean[0])
    torch.testing.assert_close(cov, torch.diag(expected.variance[0]))
    assert cov.requires_grad
    assert p.evaluate(theta[None]).predicted.shape == (1, 2)
    assert p.evaluate(theta).predicted.shape == (2,)


def test_non_gaussian_mean_does_not_require_covariance():
    model = GenericDeterministicModel(lambda x: x.square())
    t = torch.tensor([0.5], dtype=torch.double)
    p = InverseProblem(parameter_dim=1, observed=t, forward=BoTorchForward(model))
    torch.testing.assert_close(p.evaluate(t).predicted, t.square())
    with pytest.raises(NotImplementedError, match="joint moments"):
        evaluate_surrogate(p, t)
    with pytest.raises(TypeError, match="BoTorchForward"):
        evaluate_surrogate(replace(p, forward=torch.square), t)
    mapped = replace(p, observation_operator=torch.exp)
    torch.testing.assert_close(mapped.evaluate(t).predicted, t.square().exp())
    with pytest.raises(ValueError, match="operator"):
        evaluate_surrogate(mapped, t)


@pytest.mark.parametrize(
    "mapping",
    [
        lambda t: t,
        lambda t: t[0].unsqueeze(-2),
        lambda t: t.unsqueeze(-2).float(),
        lambda t: t.unsqueeze(-2) * torch.nan,
    ],
)
def test_invalid_model_inputs(mapping):
    model = _CorrelatedModel(True)
    with pytest.raises(ValueError, match="model inputs"):
        BoTorchForward(model, mapping)(torch.ones(2, 1, dtype=torch.double))
    assert model.calls == 0


def test_model_batch_is_not_a_parameter_batch():
    with pytest.raises(ValueError, match="Model batches"):
        BoTorchForward(GenericDeterministicModel(torch.square, batch_shape=torch.Size([2])))
    with pytest.raises(TypeError, match="BoTorch Model"):
        BoTorchForward(torch.square)


def test_nonlinear_plugin_against_direct_quadrature_and_map():
    y = torch.tensor([0.6], dtype=torch.double)

    def simulator(x):
        return x + 0.1 * torch.sin(2 * torch.pi * x)

    problem = InverseProblem(
        parameter_dim=1, observed=y, forward=simulator, bounds=y.new_tensor([[0.0], [1.0]])
    )
    direct = InversePosterior(
        problem=problem,
        prior=Independent(Normal(y.new_tensor([0.5]), 0.35), 1),
        noise=Independent(Normal(y.new_zeros(1), 0.08), 1),
    )
    x = torch.linspace(0, 1, 25, dtype=y.dtype)[:, None]
    model = SingleTaskGP(x, simulator(x), torch.full_like(x, 1.0e-6))
    plugin = replace(direct, problem=replace(problem, forward=BoTorchForward(model)))

    @torch.no_grad()
    def moments(target, n):
        points = torch.linspace(0, 1, n, dtype=y.dtype)[:, None]
        logp = target.log_likelihood(points) + target.prior.log_prob(points)
        logp[[0, -1]] -= y.new_tensor(2.0).log()
        w = logp.softmax(0)
        z = points[:, 0]
        mean = w @ z
        return torch.stack((mean, w @ (z - mean).square()))

    reference = moments(direct, 4097)
    torch.testing.assert_close(moments(direct, 2049), reference, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(moments(plugin, 4097), reference, rtol=1e-3, atol=1e-6)
    starts = y.new_tensor([[0.2], [0.5], [0.8]])
    torch.testing.assert_close(
        fit_inverse_map(plugin, starts).estimates,
        fit_inverse_map(direct, starts).estimates,
        atol=1e-3,
        rtol=0.0,
    )


def test_native_joint_query_is_latent_and_differentiable():
    x = torch.linspace(0, 1, 9, dtype=torch.double)[:, None]
    model = SingleTaskGP(x, x.sin(), torch.full_like(x, 0.01))
    offsets = x.new_tensor([[0.0], [0.04], [0.08]])
    forward = BoTorchForward(model, input_map=lambda t: t.unsqueeze(-2) + offsets)
    theta = x.new_tensor([[0.22], [0.63]], requires_grad=True)
    p = InverseProblem(parameter_dim=1, observed=x[:3], forward=forward)
    result, covariance = evaluate_surrogate(p, theta)
    reference = model.posterior(theta.unsqueeze(-2) + offsets, observation_noise=False)
    torch.testing.assert_close(result.predicted, reference.mean.squeeze(-1))
    torch.testing.assert_close(covariance, reference.distribution.covariance_matrix)
    assert (covariance[:, 0, 1].abs() > 0).all()
    gradient = torch.autograd.grad(covariance.sum(), theta)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_invalid_prediction_and_out_of_box_candidate():
    bad = BoTorchForward(GenericDeterministicModel(lambda x: x * torch.nan))
    with pytest.raises(ValueError, match="latent mean"):
        bad(torch.ones(1))
    model = _CorrelatedModel(False)
    p = InverseProblem(
        parameter_dim=1,
        observed=torch.ones(2, 2),
        forward=BoTorchForward(model, input_map=lambda x: x.expand(2, 1)),
        bounds=torch.tensor([[0.0], [1.0]]),
    )
    with pytest.raises(ValueError, match="outside bounds"):
        evaluate_surrogate(p, torch.tensor([1.1]))
    assert model.calls == 0


@pytest.mark.parametrize("interleaved", [True, False])
def test_integrated_joint_density_keeps_all_three_covariances(interleaved):
    model = _CorrelatedModel(interleaved)
    forward = BoTorchForward(model, input_map=lambda t: torch.stack((t, t + 1), -2))
    y = torch.tensor([[1.0, float("nan")], [2.0, 3.0]], dtype=torch.double)
    problem = InverseProblem(parameter_dim=1, observed=y, mask=y.isfinite(), forward=forward)
    r = torch.diag(y.new_tensor([0.1, 0.2, 0.3, 0.4])) + 0.01
    b = y.new_tensor([0.1, 1.0, 0.2, -0.3])
    target = InversePosterior(
        problem=problem,
        prior=Independent(Normal(y.new_zeros(1), 1), 1),
        noise=r,
        discrepancy_covariance=b.outer(b),
        marginalize_surrogate=True,
    )
    t = y.new_tensor([[[0.1], [0.2]]])
    actual = target.log_likelihood(t)
    assert model.calls == 1
    k = y.new_tensor([[1.0, 0.5, 0.15], [0.5, 2.0, 0.6], [0.15, 0.6, 3.0]])
    v = y.new_tensor([0.1, 0.2, -0.3])
    retained = torch.diag(y.new_tensor([0.1, 0.3, 0.4])) + 0.01
    mean = torch.cat((t, t + 1, (t + 1).square()), -1)
    expected = MultivariateNormal(mean, retained + v.outer(v) + k).log_prob(y[y.isfinite()])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(target.log_likelihood(t[0, 0]), expected[0, 0])
    shifted = MultivariateNormal(v, retained)
    torch.testing.assert_close(
        replace(target, noise=shifted).log_likelihood(t),
        MultivariateNormal(mean + v, retained + v.outer(v) + k).log_prob(y[y.isfinite()]),
    )
    with pytest.raises(MemoryError):
        replace(target, max_covariance_bytes=16).log_likelihood(t)


def test_integrated_native_gp_normalization_and_gradient():
    x = torch.tensor([[0.0], [0.2], [1.0]], dtype=torch.double)
    gp = SingleTaskGP(x, x.square(), torch.full_like(x, 0.01))
    y = x.new_tensor([0.4])
    p = InverseProblem(parameter_dim=1, observed=y, forward=BoTorchForward(gp))
    noise = Independent(Normal(y.new_tensor([0.03]), 0.08), 1)
    target = InversePosterior(
        problem=p,
        prior=Independent(Normal(y, 1), 1),
        noise=noise,
        discrepancy_covariance=y.new_tensor([[0.02]]),
        marginalize_surrogate=True,
    )
    theta = x.new_tensor([0.48], requires_grad=True)
    latent = gp.posterior(theta[None], observation_noise=False)
    mean = latent.mean.squeeze() + 0.03
    for integrate in (True, False):
        variance = 0.08**2 + 0.02 + (latent.variance.squeeze() if integrate else 0)
        expected = Normal(mean, variance**0.5).log_prob(y[0])
        torch.testing.assert_close(
            replace(target, marginalize_surrogate=integrate).log_likelihood(theta), expected
        )
    assert torch.autograd.gradcheck(target, (theta,))
    assert fit_inverse_map(target, x[1:2]).estimate.isfinite().all()


def test_gauss_hermite_student_t_convolution():
    from scipy.integrate import quad
    from scipy.stats import norm, t

    y = torch.tensor([0.6], dtype=torch.double)
    p = InverseProblem(parameter_dim=1, observed=y, forward=lambda x: x)
    noise = Independent(StudentT(y.new_tensor([4.0]), scale=0.3), 1)
    target = InversePosterior(problem=p, prior=Independent(Normal(y, 1), 1), noise=noise)
    d = y.new_tensor([[0.04]])
    with pytest.raises(ValueError, match="quadrature_order"):
        replace(target, discrepancy_covariance=d)
    integrated = replace(target, discrepancy_covariance=d, quadrature_order=32)
    theta = y.new_tensor([[0.1], [0.5]], requires_grad=True)
    expected = [
        quad(lambda z, a=a: norm.pdf(z) * t.pdf(0.6 - a - 0.2 * z, 4, scale=0.3), -12, 12)[0]
        for a in (0.1, 0.5)
    ]
    torch.testing.assert_close(
        integrated.log_likelihood(theta), y.new_tensor(expected).log(), atol=1e-8, rtol=1e-6
    )
    assert torch.autograd.gradcheck(integrated.log_likelihood, (theta,))
    with pytest.raises(ValueError, match="positive semidefinite"):
        replace(integrated, discrepancy_covariance=-d)
    with pytest.raises(ValueError, match="full event"):
        replace(integrated, discrepancy_covariance=d[0])
    with pytest.raises(TypeError, match="BoTorchForward"):
        replace(integrated, marginalize_surrogate=True).log_likelihood(theta)


def test_student_t_integrates_latent_and_discrepancy_together():
    x = torch.tensor([[0.0], [0.2], [1.0]], dtype=torch.double)
    gp = SingleTaskGP(x, x.square(), torch.full_like(x, 0.01))
    y = x.new_tensor([0.4])
    p = InverseProblem(parameter_dim=1, observed=y, forward=BoTorchForward(gp))
    target = InversePosterior(
        problem=p,
        prior=Independent(Normal(y, 1), 1),
        noise=Independent(StudentT(y.new_tensor([4.0]), scale=0.5), 1),
        discrepancy_covariance=y.new_tensor([[0.02]]),
        marginalize_surrogate=True,
        quadrature_order=32,
    )
    theta = x.new_tensor([[0.3], [0.48]], requires_grad=True)
    latent = gp.posterior(theta.unsqueeze(-2), observation_noise=False)
    z = torch.linspace(-10, 10, 4097, dtype=y.dtype)
    errors = y - latent.mean - z[:, None] * (latent.variance + 0.02).sqrt()
    weights = Normal(0.0, 1.0).log_prob(z).exp()
    reference = torch.trapezoid(target.noise.log_prob(errors).exp() * weights, z)
    torch.testing.assert_close(target.log_likelihood(theta), reference.log(), atol=1e-8, rtol=1e-6)
    assert torch.autograd.gradcheck(target.log_likelihood, (theta,))
