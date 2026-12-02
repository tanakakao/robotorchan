import pytest
import torch

from robotorchan.acquisition.forecast import ForecastAwareAcquisition
from robotorchan.acquisition.temporal_active import TemporalIntegratedVarianceReduction
from robotorchan.acquisition.temporal_cost import TemporalCostAwareAcquisition
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.dynamic import optimize_acqf_at_time


@pytest.mark.parametrize("q", [1, 2])
def test_forecast_cost_delay(q):
    X = torch.tensor(
        [[0.0, 0.0, 0.2], [0.2, 0.5, 0.4], [0.4, 1.0, 0.6]], dtype=torch.double
    )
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

    adjusted = TemporalCostAwareAcquisition(
        forecast, cost=cost, delay=delay, discount_rate=2.0
    )
    candidate = X[:q].clone()
    candidate[:, 0] = 0.5
    candidate = candidate.unsqueeze(0)
    first, second = candidate.clone(), candidate.clone()
    first[..., 2] = 0.2
    second[..., 2] = 0.8
    expected = (0.25 * base(first) + 0.75 * base(second)) * (
        -2 * delay(candidate).amax(-1)
    ).exp() / cost(candidate).sum(-1)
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
