import pytest
import torch

from robotorchan.models.classification import (
    BinarySingleTaskGPClassifier,
    MixedBinarySingleTaskGPClassifier,
    MixedMulticlassSingleTaskGPClassifier,
    MixedOrdinalSingleTaskGPClassifier,
    MulticlassSingleTaskGPClassifier,
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.temporal.classification.forecast import (
    ClassificationForecastResult,
    classification_forecast,
)
from robotorchan.temporal.classification.metrics import evaluate_classification_forecast
from robotorchan.temporal.classification.validation import rolling_classification_backtest
from robotorchan.temporal.kernels import make_temporal_kernel


@pytest.mark.parametrize("kind", ["binary", "multiclass", "ordinal"])
@pytest.mark.parametrize("mixed", [False, True])
def test_classification_forecast(kind, mixed):
    torch.manual_seed(13)
    t = torch.linspace(0, 1, 12, dtype=torch.double)[:, None]
    c = 2 if kind == "binary" else 3
    y = torch.arange(len(t)) % c
    x = torch.cat((t, (torch.arange(len(t)) % 2).to(t)[:, None]), -1) if mixed else t
    classes = {
        "binary": (BinarySingleTaskGPClassifier, MixedBinarySingleTaskGPClassifier),
        "multiclass": (MulticlassSingleTaskGPClassifier, MixedMulticlassSingleTaskGPClassifier),
        "ordinal": (OrdinalSingleTaskGPClassifier, MixedOrdinalSingleTaskGPClassifier),
    }
    cls = classes[kind][int(mixed)]
    kwargs = {"num_classes": c} if c > 2 else {}
    if mixed:
        kwargs.update(cat_dims=[1])
    else:
        kwargs.update(covar_module=make_temporal_kernel("matern").double())
    model = cls(x, y, inducing_points=x[::3].clone(), learn_inducing_points=False, **kwargs)
    model.fit(epochs=2)
    model.eval()
    with torch.no_grad():
        for query in (x[-3:], x[-1:], x[-3:].unsqueeze(0)):
            forecast = classification_forecast(model, query, num_samples=32, sample_labels=True)
            assert forecast.probabilities.shape == (*query.shape[:-1], c)
            assert forecast.label_samples.shape == (32, *query.shape[:-1])
            torch.testing.assert_close(
                forecast.probabilities.sum(-1), torch.ones_like(query[..., 0])
            )
            assert (forecast.epistemic_variance >= 0).all()
            assert (forecast.mutual_information >= 0).all()
            event = forecast.event_probability((c - 1,))
            assert ((event >= 0) & (event <= 1)).all()
            marginal = classification_forecast(model, query)
            assert marginal.probabilities.shape == forecast.probabilities.shape


def test_ordinal_scores_and_missing_targets():
    p = torch.tensor(
        [[[0.2, 0.3, 0.5], [0.1, 0.2, 0.7]], [[0.2, 0.3, 0.5], [0.1, 0.2, 0.7]]],
        dtype=torch.double,
    )
    y = p.new_tensor([[2, float("nan")], [0, float("nan")]])
    result = evaluate_classification_forecast(p, y, ordinal=True)
    assert result.count.tolist() == [2, 0]
    torch.testing.assert_close(result.accuracy[0], p.new_tensor(0.5))
    torch.testing.assert_close(result.brier[0], p.new_tensor(0.68))
    torch.testing.assert_close(result.ranked_probability_score[0], p.new_tensor(0.59))
    assert result.ordinal_mae[0] == 1
    assert torch.isnan(result.ece[1])


def test_rolling_classification_availability():
    t = torch.arange(8, dtype=torch.double)
    labels = torch.arange(8) % 3
    available = t.clone()
    available[2] = 5
    seen = []

    def predictor(history_t, history_y, future_t):
        seen.append(history_y.clone())
        assert history_t[-1] < future_t[0]
        p = future_t.new_full((len(future_t), 3), 1 / 3)
        return ClassificationForecastResult(p)

    result = rolling_classification_backtest(
        t,
        labels,
        origins=[3, 5],
        horizons=2,
        num_classes=3,
        predictor=predictor,
        available_times=available,
        ordinal=True,
    )
    assert torch.isnan(seen[0][2])
    assert seen[1][2] == 2
    assert result.targets.tolist() == [[1, 2], [0, 1]]
    assert result.metrics.count.tolist() == [2, 2]


def test_forecast_entropy_and_information_at_zero_class_probability():
    samples = torch.tensor(
        [[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]], dtype=torch.double, requires_grad=True
    )
    forecast = ClassificationForecastResult(samples.mean(dim=0), probability_samples=samples)
    expected = samples.new_tensor([0.6931471805599453])
    torch.testing.assert_close(forecast.predictive_entropy, expected)
    torch.testing.assert_close(forecast.mutual_information, expected)
    gradient = torch.autograd.grad(forecast.mutual_information.sum(), samples)[0]
    assert torch.isfinite(gradient).all()
