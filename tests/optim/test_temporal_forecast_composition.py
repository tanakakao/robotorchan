"""Forecast-conditioned multiobjective and utility composition contracts."""

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models import ModelListGP, SingleTaskGP

from robotorchan.acquisition.forecast import ForecastAwareAcquisition, make_forecast_logehvi
from robotorchan.acquisition.temporal_cost import TemporalCostAwareAcquisition
from robotorchan.acquisition.temporal_multiobjective import make_temporal_logehvi
from robotorchan.acquisition.temporal_robust import TemporalRobustAcquisition
from robotorchan.objectives.risk import Expectation
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.forecast_constraints import forecast_candidate_constraints
from robotorchan.optim.temporal_combinatorial import optimize_temporal_discrete


class LogUtility(AcquisitionFunction):
    def forward(self, X):
        return -(X[..., 1] - X[..., 2]).square().sum(dim=-1)


@pytest.mark.parametrize("q", [1, 2])
def test_forecast_logehvi_matches_conditional_native_acquisitions(q):
    x = torch.tensor([[0.0, 0.0, 0.0], [0.2, 1.0, 1.0], [0.4, 0.5, 0.0]], dtype=torch.double)
    model = ModelListGP(
        SingleTaskGP(x, x[:, 1:2]),
        SingleTaskGP(x, 1 - x[:, 1:2] + x[:, 2:3]),
        SingleTaskGP(x, x[:, 1:2] - 0.8),
    )
    model.eval()
    reference = x.clone()
    reference[:, 0] = 0.5
    scenarios = x.new_tensor([[0.0], [1.0]])
    weights = x.new_tensor([0.25, 0.75])
    point = x.new_tensor([-1.0, -1.0])
    candidate = reference[None, :q].clone()
    kwargs = dict(
        target_time=0.5,
        objective_indices=(0, 1),
        constraint_indices=(2,),
        mc_samples=16,
        seed=21,
    )
    acquisition = make_forecast_logehvi(
        model, reference, point, (2,), scenarios, weights=weights, **kwargs
    )
    values = []
    for scenario in scenarios:
        ref = reference.clone()
        ref[:, 2] = scenario
        z = candidate.clone()
        z[..., 2] = scenario
        native = make_temporal_logehvi(model, ref, point, **kwargs)
        values.append(native(z))
    expected = torch.logsumexp(torch.stack(values, dim=-1) + weights.log(), dim=-1)
    torch.testing.assert_close(acquisition(candidate), expected)
    bounds = x.new_tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1, 2]), x.new_tensor([1.0, -0.2]), 0.0),),
    )
    proposed, _ = optimize_acqf_at_time(
        acquisition,
        bounds,
        target_time=0.5,
        decision_time=0.4,
        context_indices=(2,),
        context=scenarios[0],
        q=q,
        optimizer="sobol",
        constraints=forecast_candidate_constraints(constraints, (2,), scenarios),
        raw_samples=16,
        seed=12,
    )
    assert torch.all(proposed[:, 0] == 0.5)
    assert torch.all(proposed[:, 2] == 0.0)
    assert torch.all(proposed[:, 1] >= 0.2 - 1e-6)


def test_forecast_robust_log_cost_composition():
    x = torch.tensor([[0.0, 0.4, 0.0], [0.5, 0.6, 1.0]], dtype=torch.double)
    model = SingleTaskGP(x, x[:, 1:2])
    base = LogUtility(model)
    offsets = x.new_tensor([[-0.1], [0.1]])
    scenarios = x.new_tensor([[0.0], [1.0]])
    weights = x.new_tensor([0.4, 0.6])
    robust = TemporalRobustAcquisition(base, offsets, dimensions=(1,), log_worst_case=True)
    cost = TemporalCostAwareAcquisition(
        robust,
        cost=lambda z: 1 + z[..., 2],
        delay=lambda z: z[..., 2],
        discount_rate=0.3,
        log_utility=True,
    )
    forecast = ForecastAwareAcquisition(cost, (2,), scenarios, weights=weights, log_utility=True)
    candidate = x.new_tensor([[[0.5, 0.4, 0.0], [0.5, 0.6, 0.0]]])
    values = []
    for scenario in scenarios:
        z = candidate.clone()
        z[..., 2] = scenario
        shifted = []
        for offset in offsets:
            perturbed = z.clone()
            perturbed[..., 1] += offset
            shifted.append(base(perturbed).exp())
        utility = torch.stack(shifted).amin(dim=0)
        values.append(utility * torch.exp(-0.3 * scenario) / (2 * (1 + scenario)))
    expected = (torch.stack(values, dim=-1) * weights).sum(dim=-1).log()
    torch.testing.assert_close(forecast(candidate), expected)
    with pytest.raises(ValueError, match="WorstCase"):
        TemporalRobustAcquisition(
            base, offsets, dimensions=(1,), risk=Expectation(), log_worst_case=True
        )


@pytest.mark.parametrize("log_utility", [False, True])
def test_zero_weight_forecast_does_not_evaluate_utility(log_utility):
    x = torch.tensor([[0.0, 0.4, 0.0], [0.5, 0.6, 1.0]], dtype=torch.double)
    model = SingleTaskGP(x, x[:, 1:2])

    class RestrictedUtility(AcquisitionFunction):
        def forward(self, X):
            if torch.any(X[..., 2] == 1.0):
                raise ValueError("Zero-weight context must not be evaluated")
            return X[..., 1].sum(dim=-1)

    base = RestrictedUtility(model)
    forecast = ForecastAwareAcquisition(
        base,
        (2,),
        x.new_tensor([[0.0], [1.0]]),
        weights=x.new_tensor([1.0, 0.0]),
        log_utility=log_utility,
    )
    candidate = x[:1].unsqueeze(0)
    torch.testing.assert_close(forecast(candidate), base(candidate))


@pytest.mark.parametrize("q", [1, 2])
def test_forecast_constrained_multiobjective_finite_designs(q):
    x = torch.tensor([[0.0, 0.0, 0.0], [0.2, 1.0, 1.0], [0.4, 0.5, 0.0]], dtype=torch.double)
    model = ModelListGP(
        SingleTaskGP(x, x[:, 1:2]),
        SingleTaskGP(x, 1 - x[:, 1:2] + x[:, 2:3]),
        SingleTaskGP(x, x[:, 1:2] - 0.8),
    ).eval()
    reference = x.clone()
    reference[:, 0] = 0.5
    scenarios = x.new_tensor([[0.0], [1.0]])
    acquisition = make_forecast_logehvi(
        model,
        reference,
        x.new_tensor([-1.0, -1.0]),
        (2,),
        scenarios,
        target_time=0.5,
        objective_indices=(0, 1),
        constraint_indices=(2,),
        mc_samples=16,
        seed=21,
    )
    cost = TemporalCostAwareAcquisition(acquisition, cost=lambda z: 1 + z[..., 1], log_utility=True)
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1, 2]), x.new_tensor([1.0, -0.2]), 0.0),)
    )
    candidate, value = optimize_temporal_discrete(
        cost,
        x.new_tensor([[0.0], [0.5], [1.0]]),
        bounds,
        decision_time=0.4,
        target_time=0.5,
        context_indices=(2,),
        context=scenarios[0],
        constraints=forecast_candidate_constraints(
            constraints, (2,), scenarios, include_nominal=False
        ),
        q=q,
    )
    assert torch.all(candidate[:, 0] == 0.5)
    assert torch.all(candidate[:, 2] == 0)
    assert torch.all(candidate[:, 1] >= 0.5)
    assert len(torch.unique(candidate, dim=0)) == q
    assert torch.isfinite(value)
