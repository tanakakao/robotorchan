import pytest
import torch

from robotorchan.temporal import (
    recursive_classification_forecast,
    recursive_scenario_classification_forecast,
    scenario_classification_forecast,
)


class DeterministicTransition:
    num_classes = 2

    def predict_proba(self, X):
        return torch.nn.functional.one_hot(X[..., -1].long(), 2).to(X)

    def sample_class_probabilities(self, X, sample_shape):
        return self.predict_proba(X).expand(*sample_shape, *X.shape[:-1], 2)


def test_elapsed_classification_lag():
    history = torch.tensor([0.0, 1.0, 0.0], dtype=torch.double)
    times = history.new_tensor([0.0, 0.3, 0.7])
    targets = history.new_tensor([1.0, 1.5])
    result = recursive_classification_forecast(
        DeterministicTransition(),
        history,
        steps=2,
        response_lags=[0.4],
        history_times=times,
        target_times=targets,
        encoding="index",
        num_samples=16,
    )
    assert (result.label_samples == history.new_tensor([1, 1])).all()
    with pytest.raises(ValueError, match="max_age"):
        recursive_classification_forecast(
            DeterministicTransition(),
            history,
            steps=2,
            response_lags=[0.4],
            history_times=times,
            target_times=targets,
            max_age=0.1,
            encoding="index",
        )


@pytest.mark.parametrize("mode", ["joint", "marginal"])
def test_classification_scenario_complete_paths(mode):
    torch.manual_seed(14)
    scenarios = torch.tensor(
        [[[0.0], [0.0], [0.0]], [[1.0], [1.0], [1.0]]], dtype=torch.double
    )
    weights = scenarios.new_tensor([0.25, 0.75])
    model = DeterministicTransition()
    fixed = scenario_classification_forecast(
        model, scenarios, weights=weights, num_samples=256, sample_labels=True, mode=mode
    )
    recursive = recursive_scenario_classification_forecast(
        model,
        scenarios.new_zeros(2),
        scenarios,
        response_lags=[0],
        weights=weights,
        num_samples=256,
        mode=mode,
    )
    torch.testing.assert_close(fixed.probabilities, weights.expand(3, -1))
    for result in (fixed, recursive):
        assert (result.label_samples == result.label_samples[:, :1]).all()
        assert result.epistemic_variance is None
        assert result.mutual_information is None
        assert abs(float(result.event_probability((1,))) - 0.75) < 0.15
