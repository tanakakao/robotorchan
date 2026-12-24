import pytest
import torch
from botorch.acquisition.analytic import ExpectedImprovement, LogExpectedImprovement
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.prior_guided import PriorGuidedAcquisitionFunction
from botorch.sampling.normal import SobolQMCNormalSampler
from torch import nn

from robotorchan.acquisition import (
    create_acquisition,
    get_acquisition_builder,
    list_acquisition_builders,
    make_pibo_acquisition,
)
from robotorchan.configuration import build_component
from robotorchan.models import SingleTaskGP
from robotorchan.optim import optimize_acqf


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
    configured = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "PiBO",
            "params": {
                "acquisition": {"$ref": "base"},
                "prior_module": {"$ref": "prior"},
                "iteration": iteration,
                "beta": 2.0,
                "log": log,
            },
        },
        references={"base": base, "prior": prior},
    )
    assert type(configured) is type(acq)
    torch.testing.assert_close(configured(query), actual)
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


def test_pibo_factory_and_optimizer():
    x = torch.tensor([[0.1], [0.5], [0.9]], dtype=torch.double)
    y = -(x - 0.3).square()
    model = SingleTaskGP(x, y).eval()
    base = LogExpectedImprovement(model, best_f=y.max())
    prior = LocationPrior(True)
    name = "make_pibo_acquisition"
    assert name in list_acquisition_builders()
    assert get_acquisition_builder(name) is make_pibo_acquisition
    acq = create_acquisition(name, base, prior, iteration=2, log=True)
    direct = make_pibo_acquisition(base, prior, iteration=2, log=True)
    torch.testing.assert_close(acq(x[:, None]), direct(x[:, None]))
    candidate, value = optimize_acqf(
        acq, x.new_tensor([[0.0], [1.0]]), q=1, num_restarts=2, raw_samples=16
    )
    assert candidate.shape == (1, 1)
    assert torch.isfinite(value).all()
    assert ((candidate >= 0) & (candidate <= 1)).all()


def test_pibo_batch_native_reference_and_optimizer():
    x = torch.linspace(0.1, 0.9, 5, dtype=torch.double)[:, None]
    y = -(x - 0.3).square()
    model = SingleTaskGP(x, y).eval()
    base = qLogExpectedImprovement(
        model, best_f=y.max(), sampler=SobolQMCNormalSampler(torch.Size([32]), seed=6)
    )
    prior = LocationPrior(True)
    acq = make_pibo_acquisition(base, prior, iteration=4, beta=2.0, log=True)
    native = PriorGuidedAcquisitionFunction(
        acq_function=base, prior_module=prior, log=True, prior_exponent=0.5
    )
    query = x.new_tensor([[[0.2], [0.8]], [[0.4], [0.7]]]).requires_grad_()
    value = acq(query)
    torch.testing.assert_close(value, native(query))
    assert torch.isfinite(torch.autograd.grad(value.sum(), query)[0]).all()
    candidate, score = optimize_acqf(
        acq,
        x.new_tensor([[0.0], [1.0]]),
        q=2,
        num_restarts=2,
        raw_samples=8,
        options={"maxiter": 5},
    )
    assert candidate.shape == (2, 1)
    assert torch.isfinite(score).all()
