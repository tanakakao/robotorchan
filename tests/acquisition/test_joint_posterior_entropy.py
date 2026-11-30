"""Joint Gaussian entropy acquisition: covariance and optimizer integration."""

import math

import pytest
import torch
from botorch.models import SingleTaskGP

from robotorchan.acquisition import qJointPosteriorEntropy
from robotorchan.acquisition.active_learning.epig import (
    qConditionalExpectedPredictiveInformationGain,
    qExpectedPredictiveInformationGain,
    qJointExpectedPredictiveInformationGain,
)
from robotorchan.acquisition.active_learning.straddle import qBoundaryVariance, qStraddle
from robotorchan.acquisition.registry import get_acquisition_registry_entry
from robotorchan.optim.backends import optimize_acqf_sampling


@pytest.mark.parametrize("q", [1, 2, 4])
def test_joint_entropy_matches_posterior_covariance(q: int) -> None:
    train_x = torch.linspace(0, 1, 7, dtype=torch.double).unsqueeze(-1)
    train_y = (train_x * 4).sin()
    model = SingleTaskGP(train_x, train_y)
    model.eval()
    X = torch.linspace(0.1, 0.9, q, dtype=torch.double).reshape(1, q, 1)
    acquisition = qJointPosteriorEntropy(model, jitter=1e-6)
    covariance = model.posterior(X).mvn.covariance_matrix
    covariance = covariance + 1e-6 * torch.eye(q, dtype=torch.double)
    expected = 0.5 * (
        q * math.log(2 * math.pi * math.e) + torch.linalg.slogdet(covariance).logabsdet
    )
    torch.testing.assert_close(acquisition(X), expected)
    assert acquisition(X).shape == (1,)
    assert get_acquisition_registry_entry("qJointPosteriorEntropy").capabilities.max_q is None


def test_joint_entropy_accounts_for_correlation() -> None:
    train_x = torch.linspace(0, 1, 7, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(train_x, train_x.sin())
    model.eval()
    acquisition = qJointPosteriorEntropy(model, jitter=1e-8)
    distinct = torch.tensor([[[0.2], [0.8]]], dtype=torch.double)
    duplicate = torch.tensor([[[0.2], [0.2]]], dtype=torch.double)
    assert acquisition(distinct).item() > acquisition(duplicate).item()


def test_joint_entropy_optimizes_a_real_q_batch() -> None:
    train_x = torch.linspace(0, 1, 7, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(train_x, train_x.sin())
    model.eval()
    acquisition = qJointPosteriorEntropy(model, jitter=1e-8)
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    candidates, value = optimize_acqf_sampling(
        acquisition, bounds, q=4, num_samples=64, method="sobol", seed=11
    )
    assert candidates.shape == (4, 1)
    torch.testing.assert_close(value.reshape(()), acquisition(candidates.unsqueeze(0)).reshape(()))
    assert torch.isfinite(value).all()


@pytest.mark.parametrize(
    "kind", ["straddle", "boundary", "entropy", "marginal_epig", "joint_epig", "conditional_epig"]
)
def test_regression_acquisitions_pending_contract(kind: str) -> None:
    x = torch.linspace(0, 1, 7, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(x, x.sin()).eval()
    targets = x.new_tensor([[0.15], [0.85]])
    factories = {
        "straddle": lambda: qStraddle(model, target=0.5),
        "boundary": lambda: qBoundaryVariance(model, target=0.5),
        "entropy": lambda: qJointPosteriorEntropy(model),
        "marginal_epig": lambda: qExpectedPredictiveInformationGain(
            model, targets, observation_noise=0.01
        ),
        "joint_epig": lambda: qJointExpectedPredictiveInformationGain(
            model, targets, observation_noise=0.01
        ),
        "conditional_epig": lambda: qConditionalExpectedPredictiveInformationGain(
            model, targets, observation_noise=0.01
        ),
    }
    acq = factories[kind]()
    candidate = x.new_tensor([[[0.25]], [[0.75]]])
    pending = x.new_tensor([[0.5]])
    expanded = pending.expand(2, 1, 1)
    combined = torch.cat([expanded, candidate], dim=-2)
    assert acq.X_pending is None
    with torch.no_grad():
        baseline = acq(candidate)
        expected = acq(combined)
        if kind == "conditional_epig":
            expected = expected - acq(expanded)
        acq.set_X_pending(pending)
        torch.testing.assert_close(acq(candidate), expected)
        acq.set_X_pending(None)
        assert acq.X_pending is None
        torch.testing.assert_close(acq(candidate), baseline)
