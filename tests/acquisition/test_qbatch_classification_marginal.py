"""q-batch marginal classification active-learning contracts."""

from unittest.mock import patch

import pytest
import torch
from botorch.optim import optimize_acqf_mixed

from robotorchan.acquisition import (
    MarginUncertainty,
    PredictiveEntropy,
    qBALD,
    qLatentStraddle,
    qMarginUncertainty,
    qPredictiveEntropy,
    qProbabilityVariance,
)
from robotorchan.acquisition.optimizer_compatibility import (
    CandidateOptimizer,
    check_acquisition_optimizer_compatibility,
)
from robotorchan.models.classification import (
    BinarySingleTaskGPClassifier,
    get_classification_model_class,
)


@pytest.mark.parametrize(
    ("batch_type", "point_type"),
    [(qPredictiveEntropy, PredictiveEntropy), (qMarginUncertainty, MarginUncertainty)],
)
@pytest.mark.parametrize("q", [1, 2, 4])
def test_q_classification_scores_are_mean_marginals(
    batch_type: type, point_type: type, q: int
) -> None:
    train_x = torch.tensor([[0.0], [0.3], [0.7], [1.0]], dtype=torch.double)
    train_y = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.double)
    model = BinarySingleTaskGPClassifier(train_x, train_y, inducing_points=4)
    X = torch.linspace(0.1, 0.9, q, dtype=torch.double).reshape(1, q, 1)
    expected = point_type(model)(X.transpose(0, 1)).mean()
    actual = batch_type(model)(X)
    assert actual.shape == torch.Size([1])
    torch.testing.assert_close(actual.squeeze(0), expected)
    assert check_acquisition_optimizer_compatibility(
        batch_type.__name__, CandidateOptimizer.CONTINUOUS, q=q
    ).compatible


@pytest.mark.parametrize("q", [1, 2, 4])
def test_q_probability_variance_averages_class_and_candidate_dimensions(q: int) -> None:
    train_x = torch.tensor([[0.0], [0.3], [0.7], [1.0]], dtype=torch.double)
    train_y = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.double)
    model = BinarySingleTaskGPClassifier(train_x, train_y, inducing_points=4)
    X = torch.linspace(0.1, 0.9, q, dtype=torch.double).reshape(1, q, 1)
    variance = torch.arange(1, 2 * q + 1, dtype=torch.double).reshape(1, q, 2)
    expected = variance.mean(dim=-1).mean(dim=-1)
    with patch.object(model, "probability_variance", return_value=variance) as predict:
        actual = qProbabilityVariance(model, num_samples=16)(X)
    predict.assert_called_once_with(X, num_samples=16)
    assert actual.shape == torch.Size([1])
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "acquisition_type",
    [qPredictiveEntropy, qMarginUncertainty, qProbabilityVariance, qLatentStraddle, qBALD],
)
def test_q_classification_pending_points(acquisition_type: type) -> None:
    X = torch.linspace(0.1, 0.9, 6, dtype=torch.double).unsqueeze(-1)
    Y = (X[:, 0] > 0.5).long()
    model = BinarySingleTaskGPClassifier(X, Y, inducing_points=4)
    model.eval()
    acquisition = acquisition_type(model)
    assert acquisition.X_pending is None
    candidate = X[:2].reshape(2, 1, 1)
    pending = X[2:3].clone().requires_grad_()
    combined = torch.cat([candidate, pending.detach().expand(2, 1, 1)], dim=-2)
    if acquisition_type is qBALD:
        # Hold the Monte Carlo draws fixed: the first posterior evaluation can
        # initialize variational state and consume random numbers.
        samples = model.sample_class_probabilities(
            combined, sample_shape=torch.Size([acquisition.num_samples])
        )
        with patch.object(model, "sample_class_probabilities", return_value=samples) as predict:
            expected = acquisition(combined)
            acquisition.set_X_pending(pending.detach())
            actual = acquisition(candidate)
            assert predict.call_count == 2
            for call in predict.call_args_list:
                torch.testing.assert_close(call.args[0], combined)
                assert call.kwargs["sample_shape"] == torch.Size([acquisition.num_samples])
    else:
        expected = acquisition(combined)
        acquisition.set_X_pending(pending.detach())
        actual = acquisition(candidate)
    torch.testing.assert_close(actual, expected)
    acquisition.set_X_pending(None)
    assert acquisition.X_pending is None


def test_mixed_infinite_width_entropy_sequential_q_two() -> None:
    torch.manual_seed(23)
    x = torch.linspace(0.05, 0.95, 12, dtype=torch.double)
    X = torch.stack([x, torch.arange(12).remainder(2).to(x)], dim=-1)
    Y = (x > 0.5).long()
    model_class = get_classification_model_class("binary.mixed_infinite_width_bnn")
    model = model_class(X, Y, cat_dims=[1], depth=2, inducing_points=6)
    model.eval()
    acquisition = qPredictiveEntropy(model)
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=X.dtype)
    candidate, value = optimize_acqf_mixed(
        acq_function=acquisition,
        bounds=bounds,
        q=2,
        num_restarts=2,
        raw_samples=8,
        fixed_features_list=[{1: 0.0}, {1: 1.0}],
        options={"maxiter": 10},
    )
    assert candidate.shape == (2, 2)
    assert torch.isfinite(candidate).all() and torch.isfinite(value).all()
    assert torch.isin(candidate[:, 1], X.new_tensor([0.0, 1.0])).all()
    assert acquisition.X_pending is None
