import pytest
import torch

from robotorchan.models.classification import (
    BinarySingleTaskGPClassifier,
    MulticlassSingleTaskGPClassifier,
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.temporal import (
    RetrainingPolicy,
    prequential_classification,
    rolling_temperature_calibration,
)


def test_rolling_calibration_availability():
    t = torch.arange(10, dtype=torch.double)
    target_times = t[:, None] + t.new_tensor([1, 3])
    available = target_times + 1
    p = t.new_tensor([0.1, 0.9]).expand(10, 2, 2).clone()
    y = torch.zeros(10, 2, dtype=torch.long)
    result = rolling_temperature_calibration(
        p, y, t, target_times, available_times=available, min_count=2, max_count=3
    )
    assert result.count[4].tolist() == [3, 1]
    assert result.count[0].tolist() == [0, 0]
    assert result.temperatures[4, 1] == 1
    assert result.probabilities[4, 0, 0] > p[4, 0, 0]
    altered = y.clone()
    altered[6:] = 1
    other = rolling_temperature_calibration(
        p, altered, t, target_times, available_times=available, min_count=2, max_count=3
    )
    torch.testing.assert_close(result.probabilities[:8], other.probabilities[:8])
    torch.testing.assert_close(result.probabilities.sum(-1), t.new_ones(10, 2))


@pytest.mark.parametrize("kind", ["binary", "multiclass", "ordinal"])
def test_prequential_classification_fitted_models(kind):
    torch.manual_seed(13)
    t = torch.linspace(0, 1, 12, dtype=torch.double)
    c = 2 if kind == "binary" else 3
    y = torch.arange(len(t)) % c
    available = t.clone()
    available[6] = t[9]
    seen = []
    cls = {
        "binary": BinarySingleTaskGPClassifier,
        "multiclass": MulticlassSingleTaskGPClassifier,
        "ordinal": OrdinalSingleTaskGPClassifier,
    }[kind]

    def fit(X, Y):
        seen.append(X[:, 0].clone())
        kwargs = {"num_classes": c} if c > 2 else {}
        model = cls(X, Y, inducing_points=X[::2].clone(), **kwargs)
        model.fit(epochs=2)
        model.eval()
        return model

    result = prequential_classification(
        t[:, None],
        y,
        t,
        initial_size=6,
        num_classes=c,
        fit_model=fit,
        available_times=available,
        policy=RetrainingPolicy(min_interval=0, max_interval=1),
        ordinal=kind == "ordinal",
    )
    assert result.actions[:2] == ("initial_fit", "update")
    assert result.actions[2] == "full_refit"
    assert t[6] not in seen[1]
    assert any(t[6] in rows for rows in seen[2:])
    assert result.metrics.count.tolist() == [6]
    torch.testing.assert_close(result.probabilities.sum(-1), t.new_ones(6))
