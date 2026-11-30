import pytest
import torch

from robotorchan.models.temporal.adaptive import adaptive_streaming_update
from robotorchan.models.temporal.scalable import make_temporal_svgp
from robotorchan.models.temporal.streaming import StreamingVariationalGP
from robotorchan.temporal.drift import CUSUMState, RetrainingPolicy, predictive_residuals


def make_streaming(x, y):
    base = make_temporal_svgp(x, y, num_inducing=min(3, len(x)))
    base.fit(epochs=2)
    return StreamingVariationalGP(base)


@pytest.mark.parametrize(
    ("action", "score", "max_interval"),
    [
        ("update", 0.0, None),
        ("forget", 4.0, None),
        ("window_refit", 6.0, None),
        ("full_refit", 0.0, 1),
    ],
)
def test_adaptive_streaming_actions(action, score, max_interval):
    torch.manual_seed(42)
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    model = make_streaming(x[:6], y[:6])
    new_x = x[6:7]
    with torch.no_grad():
        p = model.posterior(new_x, observation_noise=True)
        new_y = p.mean + score * p.variance.sqrt()
        expected, nlpd = predictive_residuals(new_y, p.mean, p.variance)
    calls = []

    def refit(X, Y):
        calls.append((X.clone(), Y.clone()))
        return make_streaming(X, Y)

    precision_before = model.precision.clone()
    result = adaptive_streaming_update(
        model,
        new_x,
        new_y,
        policy=RetrainingPolicy(min_interval=0, max_interval=max_interval),
        state=CUSUMState(),
        observations_since_fit=0,
        history_X=x[:6],
        history_Y=y[:6],
        refit=refit,
        window_size=4,
        forgetting=0.8,
        allowance=0.0,
    )
    assert result.action == action
    torch.testing.assert_close(result.residuals, expected)
    torch.testing.assert_close(result.nlpd, nlpd)
    if action.endswith("refit"):
        assert len(calls) == 1
        assert result.model is not model
        assert result.observations_since_fit == 0
        assert result.state == CUSUMState()
        assert len(calls[0][0]) == (4 if action == "window_refit" else 7)
        torch.testing.assert_close(calls[0][0][-1:], new_x)
        torch.testing.assert_close(calls[0][1][-1:], new_y)
        torch.testing.assert_close(model.precision, precision_before)
    else:
        assert not calls
        assert result.model is model
        assert result.observations_since_fit == 1
        assert not torch.equal(model.precision, precision_before)


def test_refit_rejects_missing_history_before_mutation():
    x = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    model = make_streaming(x[:5], x[:5].sin())
    before = model.precision.clone()
    with pytest.raises(ValueError, match="Refit requires"):
        adaptive_streaming_update(
            model,
            x[5:],
            x[5:].sin(),
            policy=RetrainingPolicy(min_interval=0, max_interval=1),
            state=CUSUMState(),
            observations_since_fit=0,
        )
    torch.testing.assert_close(model.precision, before)
