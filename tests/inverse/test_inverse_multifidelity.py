"""Separate target-fidelity inference from costed simulation designs."""

from dataclasses import replace

import pytest
import torch
from botorch.models import SingleTaskMultiFidelityGP as NativeMF
from botorch.models.cost import AffineFidelityCostModel
from botorch.models.deterministic import GenericDeterministicModel
from torch.distributions import Independent, Normal

from robotorchan.acquisition import ExperimentalDesignCost
from robotorchan.functional import FunctionalData, make_functional_output_gp
from robotorchan.inverse import (
    BoTorchForward,
    InversePosterior,
    InverseProblem,
    evaluate_surrogate,
    make_functional_inverse_posterior,
    make_inverse_variance_reduction,
)
from robotorchan.models import SingleTaskMultiFidelityGP
from robotorchan.workflow.cost_budget import CostBudget


def model_data():
    x = torch.tensor(
        [[0.0, 0.25], [0.0, 1.0], [0.4, 0.25], [0.8, 1.0], [1.0, 0.25]], dtype=torch.double
    )
    y = x[:, :1].square() + 0.6 * (1 - x[:, 1:])
    return x, y, torch.full_like(y, 0.001)


def make_target(model, y):
    return InversePosterior(
        problem=InverseProblem(
            parameter_dim=1, observed=y, forward=BoTorchForward(model, target_fidelities={-1: 1.0})
        ),
        prior=Independent(Normal(y, 0.4), 1),
        noise=y.new_tensor([[0.02]]),
        marginalize_surrogate=True,
    )


@pytest.mark.parametrize("model_class", [NativeMF, SingleTaskMultiFidelityGP])
def test_high_fidelity_likelihood_and_gradient(model_class):
    model = model_class(*model_data(), data_fidelities=[1])
    target = make_target(model, torch.tensor([0.35], dtype=torch.double))
    t = (
        target.problem.observed.new_tensor([0.12, 0.45, 0.61, 0.9])
        .reshape(2, 2, 1)
        .requires_grad_()
    )
    high = torch.cat((t, torch.ones_like(t)), -1).unsqueeze(-2)
    post = model.posterior(high, observation_noise=False)
    result, k = evaluate_surrogate(target.problem, t)
    torch.testing.assert_close(result.predicted, post.mean.squeeze(-2))
    torch.testing.assert_close(k, post.distribution.covariance_matrix)
    law = Normal(post.mean[..., 0, 0], (post.variance[..., 0, 0] + 0.02).sqrt())
    expected = law.log_prob(target.problem.observed[0])
    actual = target.log_likelihood(t)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), t)[0], torch.autograd.grad(expected.sum(), t)[0]
    )
    low = replace(target.problem.forward, target_fidelities={1: 0.25})
    assert (low(t) - result.predicted).abs().max() > 0.1
    assert target(t[0, 0]).ndim == 0
    with pytest.raises(ValueError, match="parameter_dim"):
        target.log_likelihood(high)


def test_mapped_joint_designs_and_multiple_fidelity_columns():
    model = GenericDeterministicModel(lambda x: x[..., :1] + 2 * x[..., 1:2] + 3 * x[..., 2:])
    levels = {-1: 2.0, 0: 0.75}
    forward = BoTorchForward(
        model, input_map=lambda t: torch.stack((t, t + 1), -2), target_fidelities=levels
    )
    levels[0] = 0.0
    t = torch.tensor([[0.3], [0.6]], dtype=torch.double)
    torch.testing.assert_close(forward(t), 6.75 + 2 * torch.stack((t, t + 1), -2))


def test_costed_query_reduces_variance_only_at_target():
    model = SingleTaskMultiFidelityGP(*model_data(), data_fidelities=[1])
    ref = torch.tensor([[0.3], [0.7], [0.86]], dtype=torch.double)
    target = make_target(model, ref[0])
    acq = make_inverse_variance_reduction(target, ref, simulator_variance=0.001)
    high = torch.cat((ref, torch.ones_like(ref)), dim=-1)
    torch.testing.assert_close(acq.reference_points, high)
    weights = (target.prior.log_prob(ref) + target.log_likelihood(ref)).softmax(0)
    torch.testing.assert_close(acq.target, weights)
    pool = ref.new_tensor([[0.52, 0.25], [0.52, 1.0], [0.73, 0.25]])
    cost = AffineFidelityCostModel(fidelity_weights={1: 4.0}, fixed_cost=1.0).to(ref)
    rate = ExperimentalDesignCost(acq, lambda x: cost(x).sum((-1, -2)))
    prices = pool.new_tensor([2, 5, 2])
    k = model.posterior(torch.cat((pool, high))).distribution.covariance_matrix
    reduction = (k[:3, 3:].square() @ weights) / (k.diag()[:3] + 0.001)
    torch.testing.assert_close(rate(pool[:, None]), reduction / prices)
    torch.testing.assert_close(acq.measurement_scores(pool)[:, 0], reduction)
    budget = CostBudget(7, spent=5)
    allowed = rate.budget_constraint(budget.remaining)(pool[:, None]) >= 0
    assert allowed.tolist() == [True, False, True]
    chosen = rate(pool[:, None]).masked_fill(~allowed, -torch.inf).argmax()
    budget.record(prices[chosen].item())
    assert budget.exhausted and pool[chosen, 1] == 0.25


def test_masked_coordinate_gp_appends_grid_after_fidelity():
    x, y, _ = model_data()
    grid = x.new_tensor([0.0, 0.2, 0.8, 1.0])
    model = make_functional_output_gp(x, FunctionalData(grid, y + grid), data_fidelity=1)
    values = x.new_tensor([[0.2, torch.nan, 1.0, 1.2]])
    data = FunctionalData(grid, values, values.isfinite(), torch.full_like(values, 0.01))
    target = make_functional_inverse_posterior(
        model, data, Independent(Normal(x.new_zeros(1), 1.0), 1), target_fidelities={-1: 1.0}
    )
    assert target.problem.parameter_dim == 1
    result, k = evaluate_surrogate(target.problem, x.new_tensor([0.4]))
    rows = x.new_tensor([[0.4, 1.0, 0.0], [0.4, 1.0, 0.8], [0.4, 1.0, 1.0]])
    expected = model.posterior(rows)
    torch.testing.assert_close(result.predicted, expected.mean[:, 0])
    torch.testing.assert_close(k, expected.distribution.covariance_matrix)


def test_invalid_target_specification():
    model = SingleTaskMultiFidelityGP(*model_data(), data_fidelities=[1])
    t = torch.tensor([0.4], dtype=torch.double)
    for targets in ({}, {1: float("nan")}, {1: True}, {False: 1.0}, {2: 1.0}):
        with pytest.raises(ValueError, match="target_fidelities"):
            BoTorchForward(model, target_fidelities=targets)(t)
    with pytest.raises(ValueError, match="non-fidelity"):
        BoTorchForward(model, target_fidelities={1: 1.0})(t.repeat(2))
    with pytest.raises(ValueError, match="duplicate"):
        BoTorchForward(
            GenericDeterministicModel(torch.square), target_fidelities={2: 1.0, -1: 0.5}
        )(t)
