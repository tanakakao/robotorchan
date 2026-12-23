"""General likelihood experimental design contracts."""

import math

import pytest
import torch
from torch.distributions import Bernoulli, Independent, Normal, Poisson

from robotorchan.acquisition import (
    ExperimentalDesignCost,
    RobustExperimentalDesign,
    create_acquisition,
    qBayesianInformationGain,
    qExpectedValueOfSampleInformation,
    qGaussianParameterInformationGain,
    qGoalOrientedInformationGain,
    qTwoStageExpectedValueOfSampleInformation,
    qVariationalBayesianInformationGain,
    update_hypothesis_log_weights,
)
from robotorchan.configuration import build_component
from robotorchan.objectives.risk import Expectation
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


def _exact_gaussian_proposal(X, y):
    design = X[..., 0].unsqueeze(-2)
    variance = (1 + design.square().sum(dim=-1)).reciprocal()
    mean = variance * (design * y).sum(dim=-1)
    scale = variance.sqrt().expand_as(mean)
    return Independent(Normal(mean.unsqueeze(-1), scale.unsqueeze(-1)), 1)


def _proposal_sample(proposal, base):
    normal = proposal.base_dist
    shape = (base.shape[0], *((1,) * (normal.loc.ndim - 2)), *base.shape[1:])
    return normal.loc + normal.scale * base.reshape(shape)


def _paired_normal(X, theta, y):
    loc = X[..., 0].unsqueeze(-2) * theta
    return Normal(loc, torch.ones_like(loc)).log_prob(y).sum(dim=-1)


@pytest.mark.parametrize("estimator", ["variational", "vnmc", "ace"])
def test_variational_estimators_exact_posterior(estimator):
    generator = torch.Generator().manual_seed(41)
    theta = torch.randn(512, 1, generator=generator, dtype=torch.double)
    noise = torch.randn(512, 2, generator=generator, dtype=torch.double)
    proposal_noise = torch.randn(4, 512, 1, generator=generator, dtype=torch.double)
    prior = Independent(Normal(theta.new_zeros(1), theta.new_ones(1)), 1)
    acq = create_acquisition(
        "qVariationalBayesianInformationGain",
        _normal,
        _normal_sample,
        theta,
        noise,
        prior,
        _exact_gaussian_proposal,
        estimator=estimator,
        proposal_sample_function=_proposal_sample,
        proposal_base_samples=proposal_noise,
        paired_log_likelihood=_paired_normal,
    )
    assert isinstance(acq, qVariationalBayesianInformationGain)
    x = theta.new_tensor([[[0.0]], [[1.0]]]).requires_grad_()
    score = acq(x)
    torch.testing.assert_close(score[0], score.new_tensor(0.0), atol=1e-10, rtol=0)
    assert abs(score[1].item() - 0.5 * math.log(2.0)) < 0.1
    assert torch.isfinite(torch.autograd.grad(score.sum(), x)[0]).all()
    acq.set_X_pending(x.new_tensor([[0.5]]))
    pending_score = acq(x)
    acq.set_X_pending(None)
    joint = torch.cat((x, x.new_full(x.shape, 0.5)), dim=-2)
    torch.testing.assert_close(pending_score, acq(joint))


def test_variational_and_importance_estimators_match_with_exact_proposal():
    theta = torch.tensor([[-1.0], [0.3], [1.2]], dtype=torch.double)
    noise = theta.new_tensor([[0.4], [-0.2], [0.8]])
    prior = Independent(Normal(theta.new_zeros(1), theta.new_ones(1)), 1)
    x = theta.new_tensor([[[0.5]], [[1.5]]])
    scores = []
    for estimator in ("variational", "vnmc", "ace"):
        acq = qVariationalBayesianInformationGain(
            _normal,
            _normal_sample,
            theta,
            noise,
            prior,
            _exact_gaussian_proposal,
            estimator=estimator,
            proposal_sample_function=_proposal_sample,
            proposal_base_samples=theta.new_zeros(2, 3, 1),
            paired_log_likelihood=_paired_normal,
        )
        scores.append(acq(x))
    torch.testing.assert_close(scores[0], scores[1])
    torch.testing.assert_close(scores[0], scores[2])


def test_variational_validation():
    theta = torch.ones(3, 1)
    prior = Independent(Normal(torch.zeros(1), torch.ones(1)), 1)
    with pytest.raises(ValueError, match="require"):
        qVariationalBayesianInformationGain(
            _normal, _normal_sample, theta, theta, prior, _exact_gaussian_proposal, estimator="ace"
        )


def test_goal_oriented_binary_exact_and_nuisance_marginalization():
    theta = torch.tensor([[-1.0, 0.0], [-1.0, 2.0], [1.0, 0.0], [1.0, 2.0]], dtype=torch.double)
    base = ((torch.arange(100, dtype=theta.dtype) + 0.5) / 100).reshape(-1, 1, 1)
    base = base.expand(-1, 4, 1)
    groups = torch.tensor([0, 0, 1, 1])
    acq = create_acquisition(
        "qGoalOrientedInformationGain", _bernoulli, _bernoulli_sample, theta, base, groups=groups
    )
    x = theta.new_tensor([[[0.0]], [[math.log(4)]]])
    expected = 0.8 * math.log(1.6) + 0.2 * math.log(0.4)
    torch.testing.assert_close(acq(x), x.new_tensor([0.0, expected]))
    nuisance = qGoalOrientedInformationGain(
        _bernoulli, _bernoulli_sample, theta, base, groups=torch.tensor([0, 1, 0, 1])
    )
    torch.testing.assert_close(nuisance(x), x.new_zeros(2))


def test_goal_oriented_nonlinear_target_squared_error_reduction():
    theta = torch.tensor([[0.0], [2.0]], dtype=torch.double)
    # P(y=1|theta) is 0.5 or 0.8; integrate both via midpoint quadrature.
    base = ((torch.arange(100, dtype=theta.dtype) + 0.5) / 100).reshape(-1, 1, 1)
    base = base.expand(-1, 2, 1)
    acq = qGoalOrientedInformationGain(
        _bernoulli, _bernoulli_sample, theta, base, target_values=theta.square()
    )
    x = theta.new_tensor([[[0.0]], [[math.log(4) / 2]]])
    expected = 0.65 * (4 * 0.8 / 1.3 - 2) ** 2 + 0.35 * (4 * 0.2 / 0.7 - 2) ** 2
    torch.testing.assert_close(acq(x), x.new_tensor([0.0, expected]))


def test_goal_oriented_continuous_gradient_pending_and_zero_weight():
    theta = torch.tensor([[-1.0], [1.0], [5.0]], dtype=torch.double)
    rng = torch.Generator().manual_seed(5)
    base = torch.randn(16, 3, 2, dtype=theta.dtype, generator=rng)
    kwargs = {"target_values": theta, "weights": theta.new_tensor([1.0, 2.0, 0.0])}
    acq = qGoalOrientedInformationGain(_normal, _normal_sample, theta, base, **kwargs)
    x = theta.new_tensor([[[0.2]], [[0.9]]]).requires_grad_()
    expected = qGoalOrientedInformationGain(
        _normal,
        _normal_sample,
        theta[:2],
        base[:, :2],
        target_values=theta[:2],
        weights=kwargs["weights"][:2],
    )
    torch.testing.assert_close(acq(x), expected(x))
    assert torch.isfinite(torch.autograd.grad(acq(x).sum(), x)[0]).all()
    acq.set_X_pending(x.new_tensor([[0.5]]))
    joint = torch.cat((x, x.new_full(x.shape, 0.5)), dim=-2)
    torch.testing.assert_close(acq(x), expected(joint))


def test_goal_oriented_validation():
    theta = torch.ones(2, 1)
    base = torch.zeros(3, 2, 1)
    with pytest.raises(ValueError, match="exactly one"):
        qGoalOrientedInformationGain(_normal, _normal_sample, theta, base)
    with pytest.raises(ValueError, match="weights"):
        qGoalOrientedInformationGain(
            _normal, _normal_sample, theta, base, groups=torch.arange(2), weights=torch.zeros(2)
        )


@pytest.mark.parametrize("use_losses", [False, True])
def test_decision_design_evsi_evpi_and_asymmetric_loss(use_losses):
    theta = torch.tensor([[-1.0], [1.0]], dtype=torch.double)
    base = ((torch.arange(100, dtype=theta.dtype) + 0.5) / 100).reshape(-1, 1, 1)
    base = base.expand(-1, 2, 1)
    # Correct classification has zero loss; false negatives cost twice as much.
    losses = theta.new_tensor([[0.0, 1.0], [2.0, 0.0]])
    kwargs = {"losses": losses} if use_losses else {"utilities": -losses}
    acq = create_acquisition(
        "qExpectedValueOfSampleInformation",
        _bernoulli,
        _bernoulli_sample,
        theta,
        base,
        **kwargs,
    )
    x = theta.new_tensor([[[0.0]], [[math.log(4)]]])
    torch.testing.assert_close(acq(x), x.new_tensor([0.0, 0.2]))
    torch.testing.assert_close(acq.prior_expected_utilities(), x.new_tensor([-1.0, -0.5]))
    assert acq.prior_optimal_action().item() == 1
    torch.testing.assert_close(acq.expected_value_of_perfect_information(), x.new_tensor(0.5))
    assert (acq(x) <= acq.expected_value_of_perfect_information()).all()


def test_decision_design_fixed_dominant_action_and_zero_weight():
    theta = torch.tensor([[-1.0], [1.0], [9.0]], dtype=torch.double)
    rng = torch.Generator().manual_seed(21)
    base = torch.randn(8, 3, 2, dtype=theta.dtype, generator=rng)
    utilities = theta.new_tensor([[1.0, 0.0], [1.0, -1.0], [-1.0, 100.0]])
    acq = qExpectedValueOfSampleInformation(
        _normal,
        _normal_sample,
        theta,
        base,
        utilities=utilities,
        weights=theta.new_tensor([1.0, 3.0, 0.0]),
    )
    x = theta.new_tensor([[[0.1]], [[0.8]]])
    torch.testing.assert_close(acq(x), x.new_zeros(2))
    torch.testing.assert_close(acq.expected_value_of_perfect_information(), x.new_tensor(0.0))


def test_decision_design_gradient_pending_and_optimization():
    theta = torch.tensor([[-1.0], [1.0]], dtype=torch.double)
    rng = torch.Generator().manual_seed(19)
    base = torch.randn(12, 2, 2, dtype=theta.dtype, generator=rng)
    acq = qExpectedValueOfSampleInformation(
        _normal,
        _normal_sample,
        theta,
        base,
        utilities=theta.new_tensor([[1.0, 0.0], [0.0, 1.0]]),
    )
    x = theta.new_tensor([[[0.1]], [[0.9]]]).requires_grad_()
    score = acq(x)
    assert torch.isfinite(torch.autograd.grad(score.sum(), x)[0]).all()
    acq.set_X_pending(x.new_tensor([[0.5]]))
    pending_score = acq(x)
    acq.set_X_pending(None)
    joint = torch.cat((x, x.new_full(x.shape, 0.5)), dim=-2)
    torch.testing.assert_close(pending_score, acq(joint))
    candidate, value = optimize_acqf(
        acq, x.new_tensor([[0.0], [1.0]]), q=1, optimizer="sobol", raw_samples=8, seed=3
    )
    assert candidate.shape == (1, 1)
    assert torch.isfinite(value).all()


def test_decision_design_validation():
    theta = torch.ones(2, 1)
    base = torch.zeros(3, 2, 1)
    with pytest.raises(ValueError, match="exactly one"):
        qExpectedValueOfSampleInformation(_normal, _normal_sample, theta, base)
    with pytest.raises(ValueError, match="decision table"):
        qExpectedValueOfSampleInformation(
            _normal, _normal_sample, theta, base, losses=torch.ones(3, 2)
        )


def _sensor_design():
    prior = torch.eye(2, dtype=torch.double)

    def sensitivity(X):
        x = X[..., 0]
        sensor = X[..., 1]
        return torch.stack((x * (1 - sensor), x * sensor), dim=-1)

    def covariance(X):
        return torch.eye(X.shape[-2], dtype=X.dtype, device=X.device)

    def cost(X):
        return 0.5 + (1 + X[..., 1]).sum(dim=-1)

    return qGaussianParameterInformationGain(prior, sensitivity, covariance), cost


@pytest.mark.parametrize("mode", ["rate", "net"])
def test_experimental_design_cost_joint_pending(mode):
    acq, cost = _sensor_design()
    pending = torch.tensor([[0.8, 0.0]], dtype=torch.double)
    wrapped = create_acquisition(
        "ExperimentalDesignCost", acq, cost, mode=mode, cost_weight=0.2, X_pending=pending
    )
    assert isinstance(wrapped, ExperimentalDesignCost)
    x = pending.new_tensor([[[0.7, 0.0]], [[0.9, 1.0]]]).requires_grad_()
    p = pending.expand(2, -1, -1)
    gain = acq(torch.cat((x, p), dim=-2)) - acq(p)
    expected = gain / cost(x) if mode == "rate" else gain - 0.2 * cost(x)
    torch.testing.assert_close(wrapped(x), expected)
    assert torch.isfinite(torch.autograd.grad(wrapped(x).sum(), x)[0]).all()
    torch.testing.assert_close(wrapped.budget_constraint(3.0)(x[0]), 3.0 - cost(x[0]))


def test_experimental_design_mixed_sensor_selection_with_hard_budget():
    acq, cost = _sensor_design()
    wrapped = ExperimentalDesignCost(acq, cost)
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    candidate, score = optimize_acqf(
        wrapped,
        bounds,
        q=2,
        optimizer="sobol",
        categorical_values={1: [0, 1]},
        nonlinear_inequality_constraints=((wrapped.budget_constraint(3.5), False),),
        raw_samples=64,
        seed=3,
    )
    assert candidate.shape == (2, 2)
    assert ((candidate[:, 1] == 0) | (candidate[:, 1] == 1)).all()
    assert cost(candidate) <= 3.5
    torch.testing.assert_close(score, wrapped(candidate))


def test_experimental_design_cost_signed_utility_and_validation():
    theta = torch.tensor([[-1.0], [1.0]], dtype=torch.double)
    base = theta.new_full((1, 2, 1), 0.1)
    acq = qExpectedValueOfSampleInformation(
        _bernoulli,
        _bernoulli_sample,
        theta,
        base,
        utilities=theta.new_tensor([[1.0, 0.0], [0.0, 1.0]]),
    )

    def cost(X):
        return X.new_ones(X.shape[:-2])

    x = theta.new_tensor([[[0.0]]])
    wrapped = ExperimentalDesignCost(acq, cost, mode="net", cost_weight=2.0)
    torch.testing.assert_close(wrapped(x), x.new_tensor([-2.0]))
    with pytest.raises(ValueError, match="positive batch cost"):
        ExperimentalDesignCost(acq, lambda X: X.new_zeros(X.shape[:-2]))(x)
    with pytest.raises(ValueError, match="Budget"):
        wrapped.budget_constraint(0.0)
    acq.set_X_pending(x[0])
    with pytest.raises(ValueError, match="pending"):
        ExperimentalDesignCost(acq, cost)


def test_experimental_design_linear_constraints_with_botorch():
    prior = torch.eye(2, dtype=torch.double)

    def sensitivity(X):
        return X

    def covariance(X):
        return torch.eye(X.shape[-2], dtype=X.dtype, device=X.device)

    def cost(X):
        return 1 + X[..., 0].sum(dim=-1)

    acq = qGaussianParameterInformationGain(prior, sensitivity, covariance)
    wrapped = ExperimentalDesignCost(acq, cost, mode="net", cost_weight=0.01)
    candidate, score = optimize_acqf(
        wrapped,
        prior.new_tensor([[0.0, 0.0], [1.0, 1.0]]),
        q=2,
        num_restarts=2,
        raw_samples=16,
        equality_constraints=((torch.tensor([0, 1]), prior.new_ones(2), 1.0),),
        inequality_constraints=(
            (torch.tensor([0]), prior.new_tensor([-1.0]), -0.7),
            (torch.tensor([[0, 0], [1, 0]]), prior.new_tensor([-1.0, -1.0]), -1.0),
        ),
    )
    torch.testing.assert_close(candidate.sum(dim=-1), prior.new_ones(2), atol=1e-6, rtol=0)
    assert (candidate[:, 0] <= 0.7 + 1e-6).all()
    assert candidate[:, 0].sum() <= 1.0 + 1e-6
    assert torch.isfinite(score).all()


def test_sequential_general_likelihood_weight_update():
    theta = torch.tensor([[-1.0], [1.0], [4.0]], dtype=torch.double)
    x = theta.new_tensor([[math.log(4)]])
    prior = theta.new_tensor([0.5, 0.5, 0.0]).log()
    posterior = update_hypothesis_log_weights(prior, _bernoulli(x, theta), theta.new_ones(1))
    torch.testing.assert_close(posterior.exp(), theta.new_tensor([0.2, 0.8, 0.0]))
    posterior = update_hypothesis_log_weights(posterior, _bernoulli(x, theta), theta.new_zeros(1))
    torch.testing.assert_close(posterior.exp(), prior.exp())
    with pytest.raises(ValueError, match="predictive likelihood"):
        update_hypothesis_log_weights(
            theta.new_tensor([0.0, -torch.inf]),
            torch.distributions.Categorical(
                logits=theta.new_tensor([[0.0, -torch.inf], [-torch.inf, 0.0]])
            ),
            torch.tensor(1),
        )


def test_two_stage_evsi_exact_binary_adaptive_choice():
    # Four equally probable states; the first experiment learns the branch.
    # The second experiment can then measure the relevant within-branch bit.
    theta = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.double)

    def likelihood(X, particles):
        branch, bit = particles[:, :1], particles[:, 1:]
        code = X[..., 0].unsqueeze(-2)
        probs = torch.where(
            code == 0,
            branch,
            torch.where(code == 1, (1 - branch) * bit, branch * bit),
        )
        # Use exact deterministic observations and exact log probabilities.
        # Categorical avoids Bernoulli's infinity arithmetic at exact endpoints.
        logits = torch.stack(((1 - probs).log(), probs.log()), dim=-1)
        return Independent(torch.distributions.Categorical(logits=logits), 1)

    def sample(dist, base):
        return (base < dist.base_dist.probs[..., 1]).long()

    # Each terminal action guesses the entire state.
    base = theta.new_full((1, 4, 1), 0.5)
    followup = theta.new_tensor([[[1.0]], [[2.0]]])
    acq = create_acquisition(
        "qTwoStageExpectedValueOfSampleInformation",
        likelihood,
        sample,
        theta,
        base,
        followup,
        base,
        utilities=torch.eye(4, dtype=theta.dtype),
        followup_costs=theta.new_tensor([0.1, 0.1]),
    )
    x = theta.new_tensor([[[0.0]], [[1.0]]])
    result = acq(x)
    torch.testing.assert_close(result[0], theta.new_tensor(0.65))
    assert result[0] > result[1]
    with pytest.raises(ValueError, match="pending"):
        acq.set_X_pending(x[0])


def test_two_stage_expensive_followup_equals_one_stage():
    theta = torch.tensor([[-1.0], [1.0]], dtype=torch.double)
    generator = torch.Generator().manual_seed(27)
    base = torch.randn(8, 2, 1, generator=generator, dtype=theta.dtype)
    second = torch.randn(5, 2, 1, generator=generator, dtype=theta.dtype)
    utilities = torch.eye(2, dtype=theta.dtype)
    first = qExpectedValueOfSampleInformation(
        _normal, _normal_sample, theta, base, utilities=utilities
    )
    two_stage = qTwoStageExpectedValueOfSampleInformation(
        _normal,
        _normal_sample,
        theta,
        base,
        theta.new_tensor([[[0.5]], [[1.0]]]),
        second,
        utilities=utilities,
        followup_costs=theta.new_full((2,), 2.0),
    )
    X = theta.new_tensor([[[0.2]], [[0.8]]]).requires_grad_()
    torch.testing.assert_close(two_stage(X), first(X))
    assert torch.isfinite(torch.autograd.grad(two_stage(X).sum(), X)[0]).all()


def test_robust_experimental_design_reuses_risk_measures():
    theta = torch.tensor([[-1.0], [1.0]], dtype=torch.double)
    generator = torch.Generator().manual_seed(29)
    base = torch.randn(8, 2, 1, generator=generator, dtype=theta.dtype)
    scenarios = [
        qExpectedValueOfSampleInformation(
            _normal,
            _normal_sample,
            theta,
            base,
            utilities=torch.eye(2, dtype=theta.dtype),
            weights=theta.new_tensor(weights),
        )
        for weights in ([0.5, 0.5], [0.1, 0.9])
    ]
    robust = create_acquisition("RobustExperimentalDesign", scenarios)
    X = theta.new_tensor([[[0.1]], [[0.9]]])
    expected = torch.stack([scenario(X) for scenario in scenarios], dim=-1)
    torch.testing.assert_close(robust.scenario_utilities(X), expected)
    torch.testing.assert_close(robust(X), expected.amin(dim=-1))
    mean = RobustExperimentalDesign(scenarios, risk=Expectation())
    torch.testing.assert_close(mean(X), expected.mean(dim=-1))
    with pytest.raises(ValueError, match="scenario"):
        RobustExperimentalDesign([])


def test_bed_factory_direct_and_optimizer_integration():
    theta = torch.tensor([[-1.0], [1.0]], dtype=torch.double)
    base = theta.new_full((16, 2, 1), 0.5)
    kwargs = {"utilities": torch.eye(2, dtype=theta.dtype)}
    direct = qExpectedValueOfSampleInformation(_normal, _normal_sample, theta, base, **kwargs)
    factory = create_acquisition(
        "qExpectedValueOfSampleInformation", _normal, _normal_sample, theta, base, **kwargs
    )
    X = theta.new_tensor([[[0.0]], [[1.0]]])
    torch.testing.assert_close(direct(X), factory(X))
    candidate, score = optimize_acqf(
        factory,
        theta.new_tensor([[0.0], [2.0]]),
        q=1,
        optimizer="sobol",
        raw_samples=16,
        seed=10,
    )
    assert candidate.shape == (1, 1)
    torch.testing.assert_close(score, direct(candidate))


def _design_config(name, **params):
    return {"version": 1, "kind": "acquisition", "type": name, "params": params}


@pytest.mark.parametrize("use_reference", [False, True])
@pytest.mark.parametrize(
    "name",
    [
        "qGoalOrientedInformationGain",
        "qExpectedValueOfSampleInformation",
        "qTwoStageExpectedValueOfSampleInformation",
    ],
)
def test_configured_finite_posterior_design(name, use_reference):
    theta = torch.tensor([[-1.0], [1.0]], dtype=torch.double)
    generator = torch.Generator().manual_seed(27)
    base = torch.randn(8, 2, 1, generator=generator, dtype=theta.dtype)
    references = {"distribution": _normal, "sample": _normal_sample, "theta": theta}
    params = {
        "distribution_function": {"$ref": "distribution"},
        "sample_function": {"$ref": "sample"},
        "particles": {"$ref": "theta"} if use_reference else theta.tolist(),
        "base_samples": base.tolist(),
    }
    if name == "qGoalOrientedInformationGain":
        params["groups"] = [0, 1]
        expected = qGoalOrientedInformationGain(
            _normal, _normal_sample, theta, base, groups=torch.arange(2)
        )
    elif name == "qExpectedValueOfSampleInformation":
        params["utilities"] = [[1.0, 0.0], [0.0, 1.0]]
        expected = qExpectedValueOfSampleInformation(
            _normal, _normal_sample, theta, base, utilities=torch.eye(2, dtype=theta.dtype)
        )
    else:
        followup = theta.new_tensor([[[0.5]], [[1.0]]])
        params.update(
            utilities=[[1.0, 0.0], [0.0, 1.0]],
            followup_designs=followup.tolist(),
            followup_base_samples=base.tolist(),
        )
        expected = qTwoStageExpectedValueOfSampleInformation(
            _normal,
            _normal_sample,
            theta,
            base,
            followup,
            base,
            utilities=torch.eye(2, dtype=theta.dtype),
        )
    configured = build_component(_design_config(name, **params), references=references)
    assert type(configured) is type(expected)
    X = theta.new_tensor([[[0.2]], [[0.8]]])
    torch.testing.assert_close(configured(X), expected(X))


@pytest.mark.parametrize("estimator", ["variational", "vnmc", "ace"])
def test_configured_variational_design(estimator):
    theta = torch.tensor([[-1.0], [0.3], [1.2]], dtype=torch.double)
    noise = theta.new_tensor([[0.4], [-0.2], [0.8]])
    prior = Independent(Normal(theta.new_zeros(1), theta.new_ones(1)), 1)
    proposal_noise = theta.new_zeros(2, 3, 1)
    expected = qVariationalBayesianInformationGain(
        _normal,
        _normal_sample,
        theta,
        noise,
        prior,
        _exact_gaussian_proposal,
        estimator=estimator,
        proposal_sample_function=_proposal_sample,
        proposal_base_samples=proposal_noise,
        paired_log_likelihood=_paired_normal,
    )
    configured = build_component(
        _design_config(
            "qVariationalBayesianInformationGain",
            distribution_function={"$ref": "distribution"},
            sample_function={"$ref": "sample"},
            outer_samples=theta.tolist(),
            base_samples=noise.tolist(),
            prior={"$ref": "prior"},
            proposal_function={"$ref": "proposal"},
            estimator=estimator,
            proposal_sample_function={"$ref": "proposal_sample"},
            proposal_base_samples=proposal_noise.tolist(),
            paired_log_likelihood={"$ref": "paired"},
        ),
        references={
            "distribution": _normal,
            "sample": _normal_sample,
            "prior": prior,
            "proposal": _exact_gaussian_proposal,
            "proposal_sample": _proposal_sample,
            "paired": _paired_normal,
        },
    )
    X = theta.new_tensor([[[0.5]], [[1.5]]])
    assert type(configured) is type(expected)
    torch.testing.assert_close(configured(X), expected(X))


def test_configured_design_wrappers():
    base, cost = _sensor_design()
    X = torch.tensor([[[0.7, 0.0]], [[0.9, 1.0]]], dtype=torch.double)
    wrapped = build_component(
        _design_config(
            "ExperimentalDesignCost", acquisition={"$ref": "base"}, cost={"$ref": "cost"}
        ),
        references={"base": base, "cost": cost},
    )
    torch.testing.assert_close(wrapped(X), ExperimentalDesignCost(base, cost)(X))
    robust = build_component(
        _design_config(
            "RobustExperimentalDesign",
            acquisitions=[{"$ref": "base"}, {"$ref": "wrapped"}],
        ),
        references={"base": base, "wrapped": wrapped},
    )
    torch.testing.assert_close(robust(X), RobustExperimentalDesign([base, wrapped])(X))
