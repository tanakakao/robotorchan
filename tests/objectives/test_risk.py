"""Tests for robust risk and quality aggregations."""

import math

import pytest
import torch

from robotorchan.objectives import (
    CVaR,
    Expectation,
    MeanVariance,
    SNRatio,
    VaR,
    WorstCase,
    make_risk_measure,
)


def test_basic_risk_measures_reduce_scenario_axis() -> None:
    values = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    assert torch.allclose(Expectation()(values), torch.tensor([2.0, 4.0]))
    assert torch.allclose(WorstCase()(values), torch.tensor([1.0, 2.0]))
    expected = values.mean(dim=-1) - values.var(dim=-1, unbiased=False)
    assert torch.allclose(MeanVariance()(values), expected)


def test_var_and_cvar_use_lower_tail_for_maximization() -> None:
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    var = VaR(alpha=0.8)(values)
    cvar = CVaR(alpha=0.8)(values)
    assert torch.allclose(var, torch.tensor([1.8]))
    assert torch.allclose(cvar, torch.tensor([1.0]))


def test_sn_ratio_larger_and_smaller_are_taguchi_forms() -> None:
    values = torch.tensor([[1.0, 2.0]])
    larger_loss = (values.square().reciprocal()).mean(dim=-1)
    smaller_loss = values.square().mean(dim=-1)
    assert torch.allclose(SNRatio("larger_is_better")(values), -10 * torch.log10(larger_loss))
    assert torch.allclose(SNRatio("smaller_is_better")(values), -10 * torch.log10(smaller_loss))


def test_nominal_sn_ratio_requires_target() -> None:
    with pytest.raises(ValueError, match="target is required"):
        SNRatio("nominal_is_best")


def test_nominal_sn_ratio_penalizes_target_deviation() -> None:
    values = torch.tensor([[9.0, 10.0, 11.0]])
    result = SNRatio("nominal_is_best", target=10.0)(values)
    expected_loss = torch.tensor([(1.0 + 0.0 + 1.0) / 3.0])
    assert torch.allclose(result, -10 * torch.log10(expected_loss))


def test_factory_builds_requested_measure() -> None:
    assert isinstance(make_risk_measure("expectation"), Expectation)
    assert isinstance(make_risk_measure("cvar", alpha=0.95), CVaR)
    assert isinstance(make_risk_measure("sn_ratio", sn_type="larger_is_better"), SNRatio)


@pytest.mark.parametrize("measure", [VaR, CVaR])
def test_tail_measures_validate_alpha(measure: type[VaR] | type[CVaR]) -> None:
    with pytest.raises(ValueError, match="strictly between"):
        measure(alpha=1.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sn_type", ["smaller_is_better", "nominal_is_best", "larger_is_better"])
def test_sn_ratio_avoids_intermediate_square_overflow(dtype, sn_type):
    magnitude = 1e20 if dtype == torch.float32 else 1e160
    values = torch.tensor([[magnitude, 2 * magnitude]], dtype=dtype, requires_grad=True)
    kwargs = {"target": 0.0} if sn_type == "nominal_is_best" else {}
    actual = SNRatio(sn_type, **kwargs)(values)
    if sn_type == "larger_is_better":
        expected = 120.0  # The original aggregate epsilon floor is retained.
    else:
        expected = -20 * math.log10(magnitude) - 10 * math.log10(2.5)
    torch.testing.assert_close(actual, values.new_tensor([expected]))
    assert torch.isfinite(torch.autograd.grad(actual.sum(), values)[0]).all()


def test_sn_ratio_zero_scenarios_have_finite_gradient():
    values = torch.zeros(2, 3, dtype=torch.double, requires_grad=True)
    result = SNRatio("smaller_is_better")(values)
    torch.testing.assert_close(result, values.new_full((2,), 120.0))
    torch.testing.assert_close(torch.autograd.grad(result.sum(), values)[0], values.detach())
