import math

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.acquisition.forecast import ForecastAwareAcquisition
from robotorchan.acquisition.temporal.cost import TemporalCostAwareAcquisition
from robotorchan.acquisition.temporal.information import TemporalIntegratedVarianceReduction
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.dynamic import optimize_acqf_at_time


@pytest.mark.parametrize("q", [1, 2])
def test_forecast_cost_delay(q):
    X = torch.tensor([[0.0, 0.0, 0.2], [0.2, 0.5, 0.4], [0.4, 1.0, 0.6]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    future = X.new_tensor([[0.8, 0.3, 0.4], [0.9, 0.7, 0.6]])
    base = TemporalIntegratedVarianceReduction(model, future, observation_variance=0.01)
    scenarios = X.new_tensor([[0.2], [0.8]])
    weights = X.new_tensor([0.25, 0.75])
    forecast = ForecastAwareAcquisition(base, (2,), scenarios, weights=weights)

    def cost(z):
        return 1 + z[..., 1]

    def delay(z):
        return 0.1 + z[..., 1]

    adjusted = TemporalCostAwareAcquisition(forecast, cost=cost, delay=delay, discount_rate=2.0)
    candidate = X[:q].clone()
    candidate[:, 0] = 0.5
    candidate = candidate.unsqueeze(0)
    first, second = candidate.clone(), candidate.clone()
    first[..., 2] = 0.2
    second[..., 2] = 0.8
    expected = (
        (0.25 * base(first) + 0.75 * base(second))
        * (-2 * delay(candidate).amax(-1)).exp()
        / cost(candidate).sum(-1)
    )
    torch.testing.assert_close(adjusted(candidate), expected)
    proposed, value = optimize_acqf_at_time(
        adjusted,
        X.new_tensor([[0, 0, 0], [1, 1, 1]]),
        decision_time=0.4,
        target_time=0.5,
        context_indices=(2,),
        context=X.new_tensor([0.5]),
        q=q,
        optimizer="sobol",
        raw_samples=16,
        seed=7,
    )
    torch.testing.assert_close(proposed[:, 0], X.new_full((q,), 0.5))
    torch.testing.assert_close(proposed[:, 2], X.new_full((q,), 0.5))
    assert torch.isfinite(value).all()
    invalid = TemporalCostAwareAcquisition(base, cost=lambda z: torch.zeros_like(z[..., 0]))
    with pytest.raises(ValueError, match="Costs must be positive"):
        invalid(candidate)


class _SumUtility(AcquisitionFunction):
    def __init__(self):
        super().__init__(model=None)

    def forward(self, X: Tensor) -> Tensor:
        return X[..., 0].sum(dim=-1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cost_rate_avoids_overflow_in_total_cost(dtype):
    limit = torch.finfo(dtype).max
    candidate = torch.tensor([[[limit / 2], [limit / 2]]], dtype=dtype)
    acquisition = TemporalCostAwareAcquisition(
        _SumUtility(), cost=lambda x: torch.full_like(x[..., 0], limit)
    )
    actual = acquisition(candidate)
    torch.testing.assert_close(actual, candidate.new_tensor([0.5]), rtol=1e-4, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cost_rate_avoids_premature_discount_underflow(dtype):
    exponent = 60.0 if dtype == torch.float32 else 400.0
    magnitude = math.exp(exponent)
    candidate = torch.tensor([[[magnitude]]], dtype=dtype)
    acquisition = TemporalCostAwareAcquisition(
        _SumUtility(),
        cost=lambda x: torch.full_like(x[..., 0], 1 / magnitude),
        delay=lambda x: torch.full_like(x[..., 0], 2 * exponent),
        discount_rate=1.0,
    )
    # The discount alone underflows, but the final utility rate is one.
    torch.testing.assert_close(acquisition(candidate), candidate.new_ones(1), rtol=1e-4, atol=0)


def test_cost_rate_preserves_gradient_at_zero_utility():
    candidate = torch.tensor([[[0.0]], [[0.5]]], dtype=torch.double, requires_grad=True)
    acquisition = TemporalCostAwareAcquisition(
        _SumUtility(),
        cost=lambda x: torch.full_like(x[..., 0], 2.0),
        delay=lambda x: torch.ones_like(x[..., 0]),
        discount_rate=0.5,
    )
    result = acquisition(candidate)
    expected = candidate[..., 0].sum(-1) * (math.exp(-0.5) / 2)
    torch.testing.assert_close(result, expected)
    gradient = torch.autograd.grad(result.sum(), candidate)[0]
    torch.testing.assert_close(gradient, torch.full_like(candidate, math.exp(-0.5) / 2))
