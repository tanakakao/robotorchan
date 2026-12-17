import pytest
import torch

from robotorchan.acquisition.temporal.information import (
    TemporalInformationGain,
    TemporalIntegratedVarianceReduction,
    TemporalLevelSetReduction,
    TemporalUncertainty,
)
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


@pytest.mark.parametrize("q", [1, 2])
def test_temporal_information_gain(q):
    X = torch.tensor([[0.0, 0.0], [0.2, 0.5], [0.4, 1.0]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.8, 0.3], [0.9, 0.7], [0.9, 0.7]])
    candidate = X[:q].clone()
    candidate[:, 0] = 0.5
    candidate.requires_grad_()
    acq = TemporalInformationGain(model, reference, observation_variance=0.01)
    actual = acq(candidate)
    cov = model.posterior(torch.cat((candidate, reference))).mvn.covariance_matrix
    observed = cov[:q, :q] + 0.01 * torch.eye(q, dtype=X.dtype)
    ref_cov = cov[q:, q:] + 1e-6 * torch.eye(len(reference), dtype=X.dtype)
    joint = torch.cat(
        (
            torch.cat((observed, cov[:q, q:]), dim=-1),
            torch.cat((cov[q:, :q], ref_cov), dim=-1),
        ),
        dim=-2,
    )
    expected = 0.5 * (
        torch.linalg.slogdet(observed).logabsdet
        + torch.linalg.slogdet(ref_cov).logabsdet
        - torch.linalg.slogdet(joint).logabsdet
    )
    torch.testing.assert_close(actual.squeeze(), expected)
    actual.sum().backward()
    assert torch.isfinite(candidate.grad).all()


@pytest.mark.parametrize("q", [1, 2])
def test_temporal_uncertainty_and_level_set(q):
    X = torch.tensor([[0.0, 0.0], [0.2, 0.5], [0.4, 1.0]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.6, 0.2], [0.7, 0.5], [0.8, 0.8]])
    uncertainty = TemporalUncertainty(model, observation_variance=0.01)
    level_set = TemporalLevelSetReduction(
        model, reference, threshold=0.5, observation_variance=0.01
    )
    posterior = model.posterior(reference)
    z = (posterior.mean - 0.5) / posterior.variance.sqrt()
    p = torch.special.ndtr(z).flatten()
    weights = p * (1 - p)
    torch.testing.assert_close(level_set.weights, weights / weights.sum())
    candidate = X[:q].clone()
    cov = model.posterior(candidate).mvn.covariance_matrix
    expected = 0.5 * torch.linalg.slogdet(torch.eye(q, dtype=X.dtype) + cov / 0.01).logabsdet
    torch.testing.assert_close(uncertainty(candidate).squeeze(), expected)
    for acq in (uncertainty, level_set):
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
        torch.testing.assert_close(proposed[:, 0], X.new_full((q,), 0.5))
        assert torch.isfinite(value).all()


def test_unconditional_temporal_acquisitions_reject_pending():
    X = torch.tensor([[0.0, 0.0], [0.2, 0.5], [0.4, 1.0]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.8, 0.3], [0.9, 0.7]])
    acquisitions = (
        TemporalIntegratedVarianceReduction(model, reference, observation_variance=0.01),
        TemporalInformationGain(model, reference, observation_variance=0.01),
        TemporalLevelSetReduction(model, reference, threshold=0.5, observation_variance=0.01),
    )
    for acquisition in acquisitions:
        with pytest.raises(NotImplementedError, match="pending-conditioned"):
            acquisition.set_X_pending(X[:1])
        acquisition.set_X_pending(None)
        assert torch.isfinite(acquisition(X[:1])).all()
