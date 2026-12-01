import pytest
import torch

from robotorchan.acquisition.temporal_active import TemporalIntegratedVarianceReduction
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.dynamic import optimize_acqf_at_time


@pytest.mark.parametrize("q", [1, 2])
def test_temporal_variance_reduction(q):
    t = torch.linspace(0, 0.4, 8, dtype=torch.double)
    X = torch.stack((t, t.sin()), -1)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.clone()
    reference[:, 0] = 0.8
    weights = torch.arange(1, 9, dtype=X.dtype)
    acq = TemporalIntegratedVarianceReduction(
        model, reference, observation_variance=0.01, weights=weights
    )
    candidate = X[:q].clone()
    candidate[:, 0] = 0.5
    candidate.requires_grad_()
    actual = acq(candidate)
    cov = model.posterior(torch.cat((candidate, reference))).mvn.covariance_matrix
    cross = cov[:q, q:]
    observed = cov[:q, :q] + 0.01 * torch.eye(q, dtype=X.dtype)
    expected = (cross * torch.linalg.solve(observed, cross)).sum(0) @ (weights / weights.sum())
    torch.testing.assert_close(actual.squeeze(), expected)
    assert actual.item() >= 0
    actual.sum().backward()
    assert torch.isfinite(candidate.grad).all()
    proposed, value = optimize_acqf_at_time(
        acq,
        X.new_tensor([[0, 0], [1, 1]]),
        decision_time=0.4,
        target_time=0.5,
        q=q,
        optimizer="sobol",
        raw_samples=16,
        seed=7,
    )
    assert proposed.shape == (q, 2)
    torch.testing.assert_close(proposed[:, 0], X.new_full((q,), 0.5))
    assert torch.isfinite(value).all()


def test_temporal_variance_reduction_redundancy():
    X = torch.tensor([[0.0, 0.0], [0.2, 0.5], [0.4, 1.0]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.8, 0.3], [0.9, 0.7]])
    acq = TemporalIntegratedVarianceReduction(model, reference, observation_variance=0.01)
    candidate = X.new_tensor([[0.5, 0.3]])
    single = acq(candidate)
    duplicate = acq(candidate.expand(2, -1))
    assert (duplicate >= single - 1e-10).all()
    assert (duplicate <= 2 * single + 1e-10).all()
    with pytest.raises(ValueError, match="positive noise"):
        TemporalIntegratedVarianceReduction(model, reference, observation_variance=0.0)
