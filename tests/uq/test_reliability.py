import torch
from botorch.models import SingleTaskGP
from torch.distributions import Normal

from robotorchan.uq import threshold_probability


def test_normal_tail_and_zero_events():
    t = torch.tensor(0.0, dtype=torch.double)
    law = Normal(t, t + 1)
    result = threshold_probability(lambda x: x[:, 0], law, 1.0, 16384, seed=19)
    exact = torch.special.ndtr(t - 1)
    torch.testing.assert_close(result.probability, exact, atol=0.015, rtol=0)
    zero = threshold_probability(lambda x: x[:, 0], law, 100.0, 128, seed=19)
    assert zero.probability == 0
    assert zero.confidence_interval[1] > 0


def test_importance_sampling_rare_normal_tail():
    t = torch.tensor(0.0, dtype=torch.double)
    law = Normal(t, t + 1)
    proposal = Normal(t + 4, t + 1)
    result = threshold_probability(
        lambda x: x[:, 0], law, 4.0, 32768, seed=19, proposal=proposal
    )
    exact = torch.special.ndtr(t - 4)
    torch.testing.assert_close(result.probability, exact, atol=0, rtol=0.06)
    assert 0 < result.effective_sample_size <= result.n_samples


def test_native_gp_predictive_risk():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(x, x.sin()).eval()
    law = Normal(x.new_tensor(0.5), x.new_tensor(0.01))
    upper = threshold_probability(model, law, 0.5, 128, seed=19, predictive=True)
    lower = threshold_probability(
        model, law, 0.5, 128, seed=19, predictive=True, upper=False
    )
    torch.testing.assert_close(upper.probability + lower.probability, x.new_tensor(1.0))
