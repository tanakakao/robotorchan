import pytest
import torch

from robotorchan.models.temporal.adaptive_multioutput import adaptive_multioutput_streaming_update
from robotorchan.models.temporal.online_multioutput import make_multioutput_streaming_gp
from robotorchan.models.temporal.scalable import make_temporal_multioutput_svgp, make_temporal_svgp
from robotorchan.models.temporal.streaming import StreamingVariationalGP
from robotorchan.temporal.drift import CUSUMState, RetrainingPolicy


def test_selective_adaptive_refit():
    torch.manual_seed(42)
    x = torch.linspace(0, 1, 10, dtype=torch.double).unsqueeze(-1)
    y = torch.cat((x.sin(), x.cos(), x.square()), dim=-1)
    base = make_temporal_multioutput_svgp(x[:8], y[:8], num_inducing=3)
    for member in base.models:
        member.fit(epochs=2)
    model = make_multioutput_streaming_gp(base)
    before = [member.precision.clone() for member in model.models]
    query = x[8:]
    with torch.no_grad():
        p = model.posterior(query, observation_noise=True)
        observed = p.mean.clone()
        observed[0, 0] += 7 * p.variance[0, 0].sqrt()
        observed[:, 2] = torch.nan
    history = y[:8].clone()
    history[-2, 0] = torch.nan
    calls = []

    def refit(i, X, Y):
        calls.append((i, X.clone(), Y.clone()))
        member = make_temporal_svgp(X, Y, num_inducing=3)
        member.fit(epochs=2)
        return StreamingVariationalGP(member)

    result = adaptive_multioutput_streaming_update(
        model,
        query,
        observed,
        policies=[RetrainingPolicy(min_interval=0)] * 3,
        states=[CUSUMState()] * 3,
        observations_since_fit=[2, 2, 2],
        history_X=x[:8],
        history_Y=history,
        refit=refit,
        window_size=4,
    )
    assert result.actions == ("window_refit", "update", "skip")
    assert result.observations_since_fit == (0, 4, 2)
    assert len(calls) == 1
    assert calls[0][0] == 0
    torch.testing.assert_close(calls[0][1], x[[5, 7, 8, 9]])
    assert torch.isfinite(calls[0][2]).all()
    assert torch.isnan(result.residuals[:, 2]).all()
    assert torch.isnan(result.nlpd[:, 2]).all()
    assert torch.isfinite(result.model.posterior(query).mean).all()
    for member, expected in zip(model.models, before, strict=True):
        torch.testing.assert_close(member.precision, expected)
    torch.testing.assert_close(result.model.models[2].precision, before[2])

    with pytest.raises(ValueError, match="strictly precede"):
        adaptive_multioutput_streaming_update(
            model,
            query,
            observed,
            policies=[RetrainingPolicy()] * 3,
            states=[CUSUMState()] * 3,
            observations_since_fit=[0] * 3,
            history_X=x,
            history_Y=y,
        )
