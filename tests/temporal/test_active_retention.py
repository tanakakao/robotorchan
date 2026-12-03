import pytest
import torch

from robotorchan.temporal.active_retention import TemporalDriftRetention


def test_temporal_drift_retention():
    policy = TemporalDriftRetention(window_size=3, threshold=2.0)
    old = torch.tensor([[0.0], [0.1], [-0.1]], dtype=torch.double)
    stable = torch.cat((old, old))
    shifted = torch.cat((old, old + 4))
    assert policy.mask(stable).all()
    assert policy.mask(old).all()
    assert policy.mask(shifted).tolist() == [False, False, False, True, True, True]
    arrivals = torch.arange(6, dtype=old.dtype)
    X = arrivals[:, None]
    torch.testing.assert_close(policy(X, shifted, arrivals, 5.0), policy.mask(shifted))
    with pytest.raises(ValueError, match="resolved"):
        policy(X, shifted, arrivals, 4.0)


@pytest.mark.parametrize("classes", [2, 3, 4])
def test_class_distribution_shift(classes):
    labels = torch.tensor([0, 0, 0, classes - 1, classes - 1, classes - 1])
    features = torch.nn.functional.one_hot(labels, num_classes=classes).double()
    policy = TemporalDriftRetention(window_size=3)
    assert policy.mask(features).tolist() == [False, False, False, True, True, True]
    permutation = torch.arange(classes - 1, -1, -1)
    torch.testing.assert_close(policy.score(features), policy.score(features[:, permutation]))
