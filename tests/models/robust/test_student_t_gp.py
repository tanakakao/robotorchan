"""Tests for the Student-t observation GP."""

import pytest
import torch
from botorch.acquisition.monte_carlo import qUpperConfidenceBound

from robotorchan.models.robust.contaminated import ContaminatedSingleTaskGP
from robotorchan.models.robust.student_t import StudentTSingleTaskGP


def _data(dtype: torch.dtype = torch.double) -> tuple[torch.Tensor, torch.Tensor]:
    X = torch.linspace(0, 1, 12, dtype=dtype).unsqueeze(-1)
    Y = torch.sin(2 * torch.pi * X)
    return X, Y


def test_student_t_training_loss_is_finite_and_differentiable() -> None:
    X, Y = _data()
    model = StudentTSingleTaskGP(X, Y, num_inducing=6, df=4.0)
    loss = model.training_loss()
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert model.likelihood.raw_deg_free.grad is not None


def test_student_t_posterior_supports_batch_q_shape() -> None:
    X, Y = _data()
    model = StudentTSingleTaskGP(X, Y, num_inducing=6)
    test_X = X[:6].reshape(2, 3, 1)
    posterior = model.posterior(test_X)
    assert posterior.mean.shape == torch.Size([2, 3, 1])
    assert torch.isfinite(posterior.mean).all()


def test_student_t_model_is_accepted_by_mc_acquisition() -> None:
    X, Y = _data()
    model = StudentTSingleTaskGP(X, Y, num_inducing=6)
    acquisition = qUpperConfidenceBound(model=model, beta=0.2)
    value = acquisition(X[:3].unsqueeze(0))
    assert value.shape == torch.Size([1])
    assert torch.isfinite(value).all()


def test_student_t_state_dict_round_trip() -> None:
    X, Y = _data()
    model = StudentTSingleTaskGP(X, Y, num_inducing=6)
    model.eval()
    expected = model.posterior(X).mean.detach().clone()
    state = model.state_dict()
    restored = StudentTSingleTaskGP(X, Y, num_inducing=6)
    restored.load_state_dict(state)
    restored.eval()
    assert torch.allclose(expected, restored.posterior(X).mean)
    assert torch.allclose(model.likelihood.deg_free, restored.likelihood.deg_free)


def test_student_t_dtype_migration() -> None:
    X, Y = _data(torch.float32)
    model = StudentTSingleTaskGP(X, Y, num_inducing=6).double()
    assert model.raw_train_X.dtype == torch.double
    assert model.raw_train_Y.dtype == torch.double
    assert model.posterior(X.double()).mean.dtype == torch.double


def test_student_t_validation() -> None:
    X, Y = _data()
    try:
        StudentTSingleTaskGP(X, Y, df=2.0)
    except ValueError:
        pass
    else:
        raise AssertionError("df <= 2 must be rejected.")


@pytest.mark.parametrize("family", ["student", "contaminated", "warmup"])
@pytest.mark.parametrize("failure", ["loss", "gradient"])
def test_robust_fit_rejects_nonfinite_update_and_restores_mode(monkeypatch, family, failure):
    x, y = _data()
    model_type = StudentTSingleTaskGP if family == "student" else ContaminatedSingleTaskGP
    model = model_type(x, y, num_inducing=4)
    model.eval()
    parameter = next(model.parameters())

    def training_loss():
        if failure == "loss":
            return parameter.sum() * float("nan")
        return (parameter - parameter.detach()).sqrt().sum()

    def unexpected_step(*args, **kwargs):
        pytest.fail("Adam must not update after a nonfinite loss or gradient")

    monkeypatch.setattr(model, "training_loss", training_loss)
    monkeypatch.setattr(torch.optim.Adam, "step", unexpected_step)
    kwargs = {"warmup_steps": 1} if family == "warmup" else {}
    with pytest.raises(FloatingPointError, match=f"observation {failure}"):
        model.fit(steps=2, **kwargs)
    assert not model.training
    if family != "student":
        assert model.inlier_scale == 0.05


@pytest.mark.parametrize("df", [float("nan"), float("inf")])
def test_student_t_rejects_nonfinite_degrees_of_freedom(df):
    x, y = _data()
    with pytest.raises(ValueError, match="df"):
        StudentTSingleTaskGP(x, y, df=df)
