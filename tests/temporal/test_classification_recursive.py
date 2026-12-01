import pytest
import torch

from robotorchan.models.classification import (
    BinarySingleTaskGPClassifier,
    MulticlassSingleTaskGPClassifier,
    OrdinalSingleTaskGPClassifier,
    RandomForestMulticlassClassifier,
)
from robotorchan.temporal import recursive_classification_forecast


class SharedTransition:
    num_classes = 2

    def sample_class_probabilities(self, X, sample_shape):
        # One randomly selected deterministic transition function per path.
        # A trajectory either always outputs zero or always outputs one.
        z = torch.randint(2, (*sample_shape, 1), device=X.device)
        return torch.nn.functional.one_hot(z.expand(*sample_shape, len(X)), 2).to(X)

    def predict_proba(self, X):
        return X.new_full((len(X), 2), 0.5)


def test_recursive_shared_function_dependence():
    torch.manual_seed(13)
    model = SharedTransition()
    history = torch.zeros(3, dtype=torch.double)
    joint = recursive_classification_forecast(
        model, history, steps=5, response_lags=[0], num_samples=256
    )
    marginal = recursive_classification_forecast(
        model, history, steps=5, response_lags=[0], num_samples=256, mode="marginal"
    )
    assert (joint.label_samples == joint.label_samples[:, :1]).all()
    assert (marginal.label_samples != marginal.label_samples[:, :1]).any()
    assert joint.epistemic_variance is None
    assert joint.mutual_information is None
    assert joint.event_probability((1,)) < marginal.event_probability((1,))
    with pytest.raises(ValueError, match="lattice"):
        recursive_classification_forecast(
            model, history, steps=5, response_lags=[0, 1], max_joint_points=3
        )


@pytest.mark.parametrize("kind", ["binary", "multiclass", "ordinal", "forest"])
def test_fitted_recursive_classification(kind):
    torch.manual_seed(13)
    c = 2 if kind == "binary" else 3
    y = torch.arange(18) % c
    x = torch.nn.functional.one_hot(y[:-1], c).double()
    x = torch.cat((x, torch.linspace(0, 1, len(x), dtype=x.dtype)[:, None]), dim=-1)
    cls = {
        "binary": BinarySingleTaskGPClassifier,
        "multiclass": MulticlassSingleTaskGPClassifier,
        "ordinal": OrdinalSingleTaskGPClassifier,
        "forest": RandomForestMulticlassClassifier,
    }[kind]
    kwargs = {"num_classes": c} if c > 2 else {}
    if kind == "forest":
        model = cls(x, y[1:], n_estimators=5, random_state=13, **kwargs)
        model.fit()
    else:
        model = cls(x, y[1:], inducing_points=x[::3].clone(), **kwargs)
        model.fit(epochs=2)
    with torch.no_grad():
        result = recursive_classification_forecast(
            model,
            y[:4].to(x),
            steps=4,
            response_lags=[0],
            future_features=x[-4:, -1:],
            num_samples=32,
            mode="marginal" if kind == "forest" else "joint",
        )
    assert result.label_samples.shape == (32, 4)
    assert result.probability_samples.shape == (32, 4, c)
    torch.testing.assert_close(result.probabilities.sum(-1), x.new_ones(4))
    assert ((result.label_samples >= 0) & (result.label_samples < c)).all()
    assert result.epistemic_variance is None
