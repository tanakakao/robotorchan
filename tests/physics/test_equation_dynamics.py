import pytest
import torch

from robotorchan.physics import (
    EquationLibrary,
    equation_rollout,
    fit_trajectory_equations,
    select_sparse_equations,
    trajectory_derivative_data,
    validate_equations,
)


def test_irregular_quadratic_derivative():
    t = torch.tensor([0.0, 0.1, 0.4, 0.9, 1.2], dtype=torch.double)
    states = torch.stack((t.square(), 2 * t + 1), dim=-1)
    x, rates = trajectory_derivative_data(t, states)
    torch.testing.assert_close(x, states[1:-1])
    torch.testing.assert_close(
        rates, torch.stack((2 * t[1:-1], torch.full_like(t[1:-1], 2)), dim=-1)
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        trajectory_derivative_data(t.flip(0), states)


def oscillator(t, phase):
    return torch.stack(((t + phase).cos(), -(t + phase).sin()), dim=-1)


def rates(x):
    return torch.stack((x[:, 1], -x[:, 0]), dim=-1)


def test_independent_oscillator_recovery():
    t = torch.linspace(0, 3, 81, dtype=torch.double)
    train = [(t, oscillator(t, 0.0)), (t, oscillator(t, 1.0))]
    test = [(t, 1.5 * oscillator(t, 0.4))]
    library = EquationLibrary(["x", "v"], ["1", "x", "v", "x*v"])
    result = fit_trajectory_equations(
        library, train, derivatives=[rates(x) for _, x in train], threshold=0.05
    )
    assert result.support.sum() == 2
    expected = t.new_tensor([[0, 0], [0, -1], [1, 0], [0, 0]])
    torch.testing.assert_close(result.coefficients, expected)
    score = validate_equations(
        library, result, test, derivatives=[rates(test[0][1])], max_step=0.02
    )
    assert (score.derivative_rmse < 1e-10).all()
    assert (score.trajectory_rmse < 1e-7).all()
    estimated = fit_trajectory_equations(library, train, threshold=0.05)
    torch.testing.assert_close(estimated.coefficients, expected, atol=3e-4, rtol=0)
    with pytest.raises(ValueError, match="substep limit"):
        equation_rollout(library, result, test[0][1][0], t, max_step=0.001, max_substeps=2)


def test_independent_threshold_selection():
    t = torch.linspace(0, 1, 30, dtype=torch.double)
    train = [(t, (2 * t).exp().unsqueeze(-1))]
    validation = [(t, (0.5 * (2 * t).exp()).unsqueeze(-1))]
    library = EquationLibrary(["x"], ["1", "x", "x**2"])
    result, scores = select_sparse_equations(
        library,
        train,
        validation,
        thresholds=[0.0, 0.05, 100.0],
        training_derivatives=[2 * train[0][1]],
        validation_derivatives=[2 * validation[0][1]],
        complexity_penalty=0.001,
    )
    assert len(scores) == 3
    assert result.support.sum() == 1
    torch.testing.assert_close(result.coefficients[:, 0], t.new_tensor([0, 2, 0]))
    assert scores[2].derivative_rmse.item() > scores[1].derivative_rmse.item()
