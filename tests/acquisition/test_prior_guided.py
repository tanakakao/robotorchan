import pytest
import torch
from botorch.acquisition.analytic import ExpectedImprovement, LogExpectedImprovement
from torch import nn

from robotorchan.acquisition import make_pibo_acquisition
from robotorchan.models import SingleTaskGP


class LocationPrior(nn.Module):
    def __init__(self, log):
        super().__init__()
        self.log = log

    def forward(self, x):
        log_weight = -8 * (x[..., 0] - 0.7).square()
        return log_weight if self.log else log_weight.exp()


@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("iteration", [1, 10, 100])
def test_pibo_reference_and_gradient(log, iteration):
    x = torch.tensor([[0.1], [0.5], [0.9]], dtype=torch.double)
    y = -(x - 0.3).square()
    model = SingleTaskGP(x, y).eval()
    cls = LogExpectedImprovement if log else ExpectedImprovement
    base = cls(model, best_f=y.max())
    prior = LocationPrior(log)
    acq = make_pibo_acquisition(base, prior, iteration=iteration, beta=2.0, log=log)
    query = x.new_tensor([[[0.2]], [[0.8]]]).requires_grad_()
    weight = prior(query).squeeze(-1)
    expected = (
        base(query) + weight * (2.0 / iteration)
        if log
        else base(query) * weight.pow(2.0 / iteration)
    )
    actual = acq(query)
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(torch.autograd.grad(actual.sum(), query)[0]).all()
    neutral = make_pibo_acquisition(base, prior, iteration=iteration, beta=0.0, log=log)
    torch.testing.assert_close(neutral(query), base(query))


@pytest.mark.parametrize("iteration,beta", [(0, 1.0), (-1, 1.0), (1, -1.0), (1, float("nan"))])
def test_pibo_invalid_schedule(iteration, beta):
    x = torch.tensor([[0.1], [0.9]], dtype=torch.double)
    model = SingleTaskGP(x, x).eval()
    with pytest.raises(ValueError):
        make_pibo_acquisition(
            LogExpectedImprovement(model, best_f=x.max()),
            LocationPrior(True),
            iteration=iteration,
            beta=beta,
            log=True,
        )
