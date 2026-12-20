"""General likelihood experimental design contracts."""

import math

import pytest
import torch
from torch.distributions import Bernoulli, Independent, Normal, Poisson

from robotorchan.acquisition import create_acquisition, qBayesianInformationGain
from robotorchan.optim.dispatch import optimize_acqf


def _normal(X, theta):
    loc = X[..., 0].unsqueeze(-2) * theta[:, :1]
    return Independent(Normal(loc, torch.ones_like(loc)), 1)


def _normal_sample(distribution, base):
    normal = distribution.base_dist
    return normal.loc + normal.scale * base[:, : normal.loc.shape[-1]]


def _bernoulli(X, theta):
    logits = X[..., 0].unsqueeze(-2) * theta[:, :1]
    return Independent(Bernoulli(logits=logits), 1)


def _bernoulli_sample(distribution, base):
    probs = distribution.base_dist.probs
    return (base[:, : probs.shape[-1]] < probs).to(probs)


@pytest.mark.parametrize("estimator", ["nmc", "pce"])
def test_gaussian_information_and_gradient(estimator):
    generator = torch.Generator().manual_seed(17)
    outer = torch.randn(512, 1, generator=generator, dtype=torch.double)
    inner = torch.randn(512, 1, generator=generator, dtype=torch.double)
    noise = torch.randn(512, 2, generator=generator, dtype=torch.double)
    acq = qBayesianInformationGain(
        _normal, _normal_sample, outer, inner, noise, estimator=estimator
    )
    x = outer.new_tensor([[[0.0]], [[1.0]]]).requires_grad_()
    score = acq(x)
    torch.testing.assert_close(score[0], score.new_tensor(0.0))
    assert abs(score[1].item() - 0.5 * math.log(2.0)) < 0.10
    assert torch.isfinite(torch.autograd.grad(score.sum(), x)[0]).all()
    acq.set_X_pending(x.new_tensor([[0.5]]))
    joint_score = acq(x)
    acq.set_X_pending(None)
    joint = torch.cat((x, x.new_full(x.shape, 0.5)), dim=-2)
    torch.testing.assert_close(joint_score, acq(joint))


def test_bernoulli_exact_finite_quadrature_and_factory():
    # Symmetric binary hypotheses and a midpoint grid over uniform noise.
    outer = torch.tensor([[-1.0], [1.0]], dtype=torch.double).repeat_interleave(100, dim=0)
    contrast = outer[::100]
    base = ((torch.arange(100, dtype=outer.dtype) + 0.5) / 100).repeat(2).unsqueeze(-1)
    acq = create_acquisition(
        "qBayesianInformationGain", _bernoulli, _bernoulli_sample, outer, contrast, base
    )
    assert isinstance(acq, qBayesianInformationGain)
    x = outer.new_tensor([[[0.0]], [[math.log(4)]]])
    expected = 0.8 * math.log(1.6) + 0.2 * math.log(0.4)
    torch.testing.assert_close(acq(x), x.new_tensor([0.0, expected]))
    candidate, score = optimize_acqf(
        acq, x.new_tensor([[0.0], [2.0]]), q=1, optimizer="sobol", raw_samples=16, seed=3
    )
    assert candidate.shape == (1, 1)
    assert score.isfinite().all()


def test_pce_includes_generating_likelihood():
    outer = torch.tensor([[1.0]], dtype=torch.double)
    contrast = -outer
    base = outer.new_tensor([[0.1]])
    acq = qBayesianInformationGain(
        _bernoulli, _bernoulli_sample, outer, contrast, base, estimator="pce"
    )
    x = outer.new_tensor([[math.log(4)]])
    torch.testing.assert_close(acq(x), x.new_tensor(math.log(1.6)))


def test_poisson_joint_likelihood_and_multidimensional_design_batch():
    def distribution(X, theta):
        rate = (X[..., 0].unsqueeze(-2) * theta[:, :1]).exp()
        return Independent(Poisson(rate), 1)

    def sample(dist, base):
        # Fixed valid count outcomes for checking shape and likelihood algebra.
        return base.expand(dist.batch_shape + dist.event_shape)

    outer = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    base = outer.new_tensor([[0.0, 1.0], [2.0, 3.0]])
    acq = qBayesianInformationGain(distribution, sample, outer, outer, base, estimator="pce")
    x = outer.new_ones(2, 3, 2, 1)
    score = acq(x)
    assert score.shape == (2, 3)
    logp = distribution(x[0, 0], outer).log_prob(base[:, None, :])
    conditional = logp.diagonal()
    evidence = torch.logsumexp(torch.cat((logp, conditional[:, None]), dim=-1), -1)
    expected = (conditional - evidence + math.log(3)).mean()
    torch.testing.assert_close(score, expected.expand_as(score))


def test_validation():
    theta = torch.ones(2, 1)
    with pytest.raises(ValueError, match="estimator"):
        qBayesianInformationGain(_normal, _normal_sample, theta, theta, theta, estimator="bad")
    with pytest.raises(ValueError, match="dimensions"):
        qBayesianInformationGain(_normal, _normal_sample, theta, theta, theta[:1])
    acq = qBayesianInformationGain(_normal, lambda d, b: b[:1], theta, theta, theta)
    with pytest.raises(ValueError, match="Sampler"):
        acq(theta.unsqueeze(0))
