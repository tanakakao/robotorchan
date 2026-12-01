"""Regression tests for multiclass training-objective ownership."""

from unittest.mock import patch

import pytest
import torch
from gpytorch.distributions import MultivariateNormal

from robotorchan.models.classification import (
    LabelNoiseMulticlassGPClassifier,
    MixedMulticlassSingleTaskGPClassifier,
    MulticlassSingleTaskGPClassifier,
)


@pytest.mark.parametrize("mixed", [False, True])
def test_multiclass_does_not_expose_unrelated_single_gp_mll(mixed: bool) -> None:
    train_x = torch.linspace(0, 1, 9, dtype=torch.double).unsqueeze(-1)
    train_y = torch.arange(9) % 3
    if mixed:
        categories = (torch.arange(9) % 2).to(train_x).unsqueeze(-1)
        train_x = torch.cat((train_x, categories), dim=-1)
        model = MixedMulticlassSingleTaskGPClassifier(
            train_x, train_y, num_classes=3, cat_dims=[1], inducing_points=4
        )
    else:
        model = MulticlassSingleTaskGPClassifier(train_x, train_y, num_classes=3, inducing_points=4)

    assert model.supports_fit is True
    assert model.supports_mll is False
    with pytest.raises(NotImplementedError, match="class-wise variational objective"):
        model.make_mll()

    # The public fit and posterior routes remain operational.
    model.fit(epochs=1, lr=0.01)
    assert torch.isfinite(model.posterior(train_x[:2]).mean).all()


@pytest.mark.parametrize(
    "model_type", [MulticlassSingleTaskGPClassifier, LabelNoiseMulticlassGPClassifier]
)
def test_multiclass_fit_only_samples_pointwise_marginals(model_type) -> None:
    train_x = torch.linspace(0, 1, 9, dtype=torch.double).unsqueeze(-1)
    train_y = torch.arange(9) % 3
    model = model_type(train_x, train_y, num_classes=3)
    with patch.object(
        MultivariateNormal, "rsample", side_effect=AssertionError("fit sampled a joint Gaussian")
    ):
        model.fit(epochs=2, batch_size=4)

    probabilities = model.predict_proba(train_x[:2], num_samples=8)
    assert probabilities.shape == (2, 3)
    assert torch.isfinite(probabilities).all()
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(2, dtype=train_x.dtype))
