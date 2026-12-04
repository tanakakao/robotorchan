import pytest
import torch

from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.temporal_transfer import make_temporal_taf, temporal_transfer_weights


def test_transfer_weights_follow_resolved_regime():
    X = torch.tensor([[0.0, 0.1], [0.2, 0.3], [0.6, 0.7], [0.8, 0.9]], dtype=torch.double)
    Y = X.new_zeros((4, 1))
    predictions = X.new_tensor([[0, 2, 1], [0, 2, 1], [2, 0, 1], [2, 0, 1]])
    arrivals = X.new_tensor([0.0, 0.2, 0.9, 1.0])
    options = dict(
        available_times=arrivals, half_life=0.1, temperature=0.2, min_target_weight=0.25
    )
    early = temporal_transfer_weights(X, Y, predictions, decision_time=0.8, **options)
    assert early[0] > early[1]
    hidden = Y.clone()
    hidden[2:] = torch.nan
    hidden_predictions = predictions.clone()
    hidden_predictions[2:] = torch.nan
    unchanged = temporal_transfer_weights(
        X, hidden, hidden_predictions, decision_time=0.8, **options
    )
    torch.testing.assert_close(early, unchanged)
    late = temporal_transfer_weights(X, Y, predictions, decision_time=1.0, **options)
    assert late[1] > late[0]
    assert late[-1] >= 0.25
    torch.testing.assert_close(late.sum(), X.new_tensor(1.0))
    target_only = temporal_transfer_weights(
        X, Y, predictions, decision_time=1.0, min_target_weight=1.0
    )
    torch.testing.assert_close(target_only, X.new_tensor([0, 0, 1]))
    with pytest.raises(ValueError, match="No available observations"):
        temporal_transfer_weights(X, Y, predictions, decision_time=-1.0)


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("maximize", [True, False])
def test_temporal_taf_fixed_context(q, maximize):
    torch.manual_seed(7)
    X = torch.tensor(
        [[0.0, 0.1, 0.2], [0.1, 0.5, 0.4], [0.2, 0.9, 0.6], [0.3, 0.3, 0.8]],
        dtype=torch.double,
    )
    Y = (X[:, 1:2] - X[:, :1] - X[:, 2:3]).square()
    arrivals = X.new_tensor([0, 0.1, 0.2, 0.9])
    source = make_dynamic_gp(X, Y + 0.1, decision_time=0.4, available_times=arrivals)
    target = make_dynamic_gp(X, Y, decision_time=0.4, available_times=arrivals)
    for model in (source, target):
        model.fit(optimizer_kwargs={"options": {"maxiter": 2}})
        model.eval()
        assert len(model.raw_train_X) == 3
    predictions = torch.cat((Y + 0.1, Y + 0.2), dim=-1)
    weights = temporal_transfer_weights(
        X, Y, predictions, decision_time=0.4, available_times=arrivals
    )
    reference = X.new_tensor([[0.6, 0.1, 0.5], [0.6, 0.5, 0.5], [0.6, 0.9, 0.5]])
    acq = make_temporal_taf(
        [source],
        target,
        weights,
        reference,
        target_time=0.6,
        decision_time=0.4,
        maximize=maximize,
        mc_samples=16,
    )
    mean = target.posterior(reference).mean.detach()
    expected = mean.max() if maximize else mean.min()
    torch.testing.assert_close(acq.best_f.to(X), expected)
    candidate, value = optimize_acqf_at_time(
        acq,
        X.new_tensor([[0, 0, 0], [1, 1, 1]]),
        target_time=0.6,
        decision_time=0.4,
        context_indices=(2,),
        context=X.new_tensor([0.5]),
        q=q,
        optimizer="sobol",
        raw_samples=16,
        seed=7,
    )
    assert candidate.shape == (q, 3)
    torch.testing.assert_close(candidate[:, 0], X.new_full((q,), 0.6))
    torch.testing.assert_close(candidate[:, 2], X.new_full((q,), 0.5))
    assert torch.isfinite(value).all()
    with pytest.raises(ValueError, match="target time"):
        make_temporal_taf(
            [source], target, weights, reference, target_time=0.7, decision_time=0.4
        )
