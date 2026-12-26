"""Numerical checks for the functional-output example."""

from pathlib import Path
from runpy import run_path

import pytest
import torch

example = run_path(str(Path(__file__).resolve().parents[2] / "examples" / "functional_curve.py"))


def test_physical_integral_and_gradient():
    utility = example["utility"]
    grid = torch.tensor([0.0, 0.2, 2.0], dtype=torch.double)
    curves = torch.ones(4, 2, 3, dtype=grid.dtype, requires_grad=True)
    score = utility(curves, torch.zeros_like(grid), grid)
    torch.testing.assert_close(score, curves.new_full((4, 2), -2.0))
    score.sum().backward()
    torch.testing.assert_close(curves.grad[0, 0], grid.new_tensor([-0.2, -2.0, -1.8]))
    with pytest.raises(ValueError):
        utility(curves, grid[:1], grid)
    with pytest.raises(ValueError):
        utility(curves, grid, grid.flip(0))


def test_curve_prediction_and_expected_loss():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        x = torch.tensor([[[0.34], [0.81]], [[0.18], [0.62]]], dtype=torch.double)
        mean, variance, scores = example["predict"](x)
    assert mean.shape == variance.shape == (2, 2, 33)
    assert scores.shape == (256, 2, 2)
    assert mean.dtype == variance.dtype == scores.dtype == x.dtype
    assert (variance >= 0).all() and (scores <= 0).all()
    grid = torch.linspace(0, 1, 33, dtype=x.dtype)
    truth = example["response"](x, grid)
    assert (mean - truth).square().mean().sqrt() < 0.03
    target = example["response"](x.new_tensor([0.35]), grid)
    expected = -torch.trapezoid((mean - target).square() + variance, grid)
    torch.testing.assert_close(scores.mean(0), expected, atol=0.001, rtol=0.03)
    assert scores.mean(0)[0].argmax().item() == 0
