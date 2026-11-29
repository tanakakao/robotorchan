import pytest
import torch
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance

from robotorchan.acquisition import qPosteriorStd, qPosteriorVariance
from robotorchan.models import SingleTaskGP


def _model() -> SingleTaskGP:
    train_X = torch.linspace(0.0, 1.0, 8, dtype=torch.double).unsqueeze(-1)
    train_Y = torch.sin(train_X * 5.0)
    return SingleTaskGP(train_X, train_Y)


def test_posterior_variance_and_std_are_consistent() -> None:
    model = _model()
    X = torch.tensor([[[0.25]], [[0.75]]], dtype=torch.double)

    variance = qPosteriorVariance(model)(X)
    std = qPosteriorStd(model)(X)

    assert variance.shape == torch.Size([2])
    assert torch.isfinite(variance).all()
    assert torch.allclose(std.square(), variance)


def test_posterior_variance_averages_batch_q() -> None:
    model = _model()
    X = torch.tensor([[[0.25], [0.75]]], dtype=torch.double)

    expected = model.posterior(X).variance.squeeze(-1).mean(dim=-1)
    torch.testing.assert_close(qPosteriorVariance(model)(X), expected)


def test_native_negative_integrated_posterior_variance() -> None:
    model = _model()
    mc_points = torch.linspace(0.0, 1.0, 16, dtype=torch.double).unsqueeze(-1)
    acquisition = qNegIntegratedPosteriorVariance(model=model, mc_points=mc_points)
    X = torch.tensor([[[0.3], [0.7]]], dtype=torch.double)

    value = acquisition(X)

    assert value.shape == torch.Size([1])
    assert torch.isfinite(value).all()


def test_posterior_variance_validates_output_index() -> None:
    model = _model()
    X = torch.tensor([[[0.5]]], dtype=torch.double)

    with pytest.raises(ValueError, match="output_index"):
        qPosteriorVariance(model, output_index=1)(X)


@pytest.mark.parametrize("acquisition_type", [qPosteriorVariance, qPosteriorStd])
def test_marginal_uncertainty_pending_points(acquisition_type) -> None:
    model = _model()
    acquisition = acquisition_type(model)
    X = torch.tensor([[[0.25]], [[0.75]]], dtype=torch.double)
    pending = X.new_tensor([[0.4], [0.6]])
    assert acquisition.X_pending is None
    original = acquisition(X)
    acquisition.set_X_pending(pending)
    combined = torch.cat((X, pending.expand(2, -1, -1)), dim=-2)
    expected = model.posterior(combined).variance.squeeze(-1).mean(dim=-1)
    if acquisition_type is qPosteriorStd:
        expected = expected.sqrt()
    torch.testing.assert_close(acquisition(X), expected)
    acquisition.set_X_pending(None)
    torch.testing.assert_close(acquisition(X), original)
