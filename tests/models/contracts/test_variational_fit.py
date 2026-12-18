"""Variational fit contract tests."""

import pytest
import torch

from robotorchan.models import MixedSingleTaskVariationalGP, SingleTaskVariationalGP


@pytest.mark.parametrize("mixed", [False, True])
def test_variational_fit_updates_parameters(mixed: bool) -> None:
    train_X = torch.linspace(0.0, 1.0, 12).unsqueeze(-1)
    train_Y = torch.sin(train_X)
    if mixed:
        categories = (torch.arange(12) % 2).to(train_X).unsqueeze(-1)
        train_X = torch.cat([train_X, categories], dim=-1)
        model = MixedSingleTaskVariationalGP(train_X, train_Y, cat_dims=[1], inducing_points=4)
    else:
        model = SingleTaskVariationalGP(train_X, train_Y, inducing_points=4)

    before = [parameter.detach().clone() for parameter in model.parameters()]
    model.fit(epochs=2, lr=0.01, batch_size=6)

    assert model.supports_fit is True
    assert not model.training
    assert any(
        not torch.equal(old, new) for old, new in zip(before, model.parameters(), strict=True)
    )
    assert torch.isfinite(model.posterior(train_X[:2]).mean).all()


def test_variational_fit_requires_training_targets() -> None:
    train_X = torch.rand(8, 1)
    model = SingleTaskVariationalGP(train_X, inducing_points=4)

    with pytest.raises(ValueError, match="requires train_Y"):
        model.fit()


@pytest.mark.parametrize("layout", ["batched", "multioutput"])
def test_variational_fit_observation_axis_and_scalar_elbo(layout, monkeypatch):
    x = torch.linspace(0.1, 0.9, 8, dtype=torch.double).unsqueeze(-1)
    y = torch.sin(x * 3)
    if layout == "batched":
        x = torch.stack((x, x))
        y = torch.stack((y, -y))
    else:
        y = torch.cat((y, -y), dim=-1)
    model = SingleTaskVariationalGP(x, y, inducing_points=4)
    seen = []
    original_make_mll = model.make_mll

    def make_mll(num_data=None):
        assert num_data == 8
        mll = original_make_mll(num_data=num_data)

        def record(output, targets):
            seen.append(targets.shape)
            return mll(output, targets)

        return record

    monkeypatch.setattr(model, "make_mll", make_mll)
    model.fit(epochs=2, batch_size=3, lr=0.01)
    expected = [(2, 3), (2, 3), (2, 2)] if layout == "batched" else [(3, 2), (3, 2), (2, 2)]
    assert seen == expected * 2
    posterior = model.posterior(x[..., :2, :])
    assert posterior.mean.shape == y[..., :2, :].shape
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": True},
        {"epochs": 1.5},
        {"lr": float("nan")},
        {"lr": float("inf")},
        {"batch_size": True},
        {"batch_size": 2.5},
    ],
)
def test_variational_fit_rejects_invalid_settings(kwargs):
    x = torch.linspace(0.1, 0.9, 6, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskVariationalGP(x, torch.sin(x), inducing_points=3)
    with pytest.raises(ValueError):
        model.fit(**kwargs)


@pytest.mark.parametrize("failure", ["loss", "gradient"])
def test_variational_fit_rejects_nonfinite_step_and_restores_mode(monkeypatch, failure):
    x = torch.linspace(0.1, 0.9, 6, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskVariationalGP(x, torch.sin(x), inducing_points=3)
    model.eval()
    parameter = next(model.parameters())

    def make_mll(**kwargs):
        def mll(output, targets):
            if failure == "loss":
                return parameter.sum() * float("nan")
            # The value is finite at zero, but its square-root derivative is not.
            return (parameter - parameter.detach()).sqrt().sum()

        return mll

    def unexpected_step(*args, **kwargs):
        pytest.fail("Adam must not step on a nonfinite loss or gradient")

    monkeypatch.setattr(model, "make_mll", make_mll)
    monkeypatch.setattr(torch.optim.Adam, "step", unexpected_step)
    with pytest.raises(FloatingPointError, match=f"ELBO {failure}"):
        model.fit(epochs=1, lr=0.01)
    assert not model.training
    assert not model.likelihood.training
