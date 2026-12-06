"""Regression tests for mixed-space optimizer dispatch."""

from unittest.mock import Mock

import pytest
import torch

from robotorchan.optim import dispatch
from robotorchan.optim.domains.variable_space import MixedVariableSpace


@pytest.fixture
def categorical_space():
    bounds = torch.tensor([[0.0], [2.0]], dtype=torch.double)
    return bounds, MixedVariableSpace(bounds, categorical_values={0: (0.0, 1.0, 2.0)})


def test_categorical_only_ga_uses_mixed_backend(monkeypatch, categorical_space):
    bounds, space = categorical_space
    backend = Mock(return_value=(torch.zeros(1, 1), torch.zeros(1)))
    monkeypatch.setattr(dispatch, "optimize_acqf_mixed_ga", backend)
    dispatch.optimize_acqf(None, bounds, 1, optimizer="ga", variable_space=space)
    assert backend.call_count == 1
    assert backend.call_args.kwargs["variable_space"] is space


def test_categorical_only_botorch_uses_mixed_backend(monkeypatch, categorical_space):
    bounds, space = categorical_space
    backend = Mock(return_value=(torch.zeros(1, 1), torch.zeros(1)))
    monkeypatch.setattr(dispatch, "optimize_acqf_mixed_botorch", backend)
    dispatch.optimize_acqf(
        None,
        bounds,
        1,
        optimizer="botorch",
        variable_space=space,
        optimizer_options={"fixed_features_list": [{0: 0.0}, {0: 2.0}]},
    )
    assert backend.call_count == 1
    assert backend.call_args.args[4] == [{0: 0.0}, {0: 2.0}]


def test_mixed_botorch_infers_discrete_configs(monkeypatch, categorical_space):
    bounds, space = categorical_space
    backend = Mock(return_value=(torch.zeros(1, 1), torch.zeros(1)))
    monkeypatch.setattr(dispatch, "optimize_acqf_mixed_botorch", backend)
    dispatch.optimize_acqf(None, bounds, 1, variable_space=space)
    assert backend.call_args.args[4] == [{0: 0.0}, {0: 1.0}, {0: 2.0}]


def test_mixed_botorch_rejects_incomplete_configs(categorical_space):
    bounds, space = categorical_space
    with pytest.raises(ValueError, match="every discrete dimension"):
        dispatch.optimize_acqf(
            None,
            bounds,
            1,
            variable_space=space,
            optimizer_options={"fixed_features_list": [{}]},
        )


def test_mixed_botorch_rejects_invalid_category(categorical_space):
    bounds, space = categorical_space
    with pytest.raises(ValueError, match="categorical values"):
        dispatch.optimize_acqf(
            None,
            bounds,
            1,
            variable_space=space,
            optimizer_options={"fixed_features_list": [{0: 0.5}]},
        )


def test_mixed_botorch_auto_configs_respect_context(monkeypatch):
    bounds = torch.tensor([[0.0, 0.2, -2.0], [1.0, 3.9, 8.0]], dtype=torch.double)
    space = MixedVariableSpace(bounds, integer_dims=(1,), categorical_values={2: (8, -2, 3)})
    backend = Mock(return_value=(torch.zeros(1, 3), torch.zeros(1)))
    monkeypatch.setattr(dispatch, "optimize_acqf_mixed_botorch", backend)
    options = {"max_combinations": 3}
    dispatch.optimize_acqf(
        None,
        bounds,
        1,
        variable_space=space,
        fixed_features={0: 0.25, 1: 2.0},
        optimizer_options=options,
    )
    assert backend.call_args.args[4] == [
        {0: 0.25, 1: 2.0, 2: 8.0},
        {0: 0.25, 1: 2.0, 2: -2.0},
        {0: 0.25, 1: 2.0, 2: 3.0},
    ]
    assert options == {"max_combinations": 3}


def test_mixed_botorch_limit_and_explicit_override(monkeypatch):
    bounds = torch.tensor([[0.0], [1000000000.0]], dtype=torch.double)
    space = MixedVariableSpace(bounds, integer_dims=(0,))
    backend = Mock(return_value=(torch.zeros(1, 1), torch.zeros(1)))
    monkeypatch.setattr(dispatch, "optimize_acqf_mixed_botorch", backend)
    with pytest.raises(ValueError, match="1000000001 combinations"):
        dispatch.optimize_acqf(None, bounds, 1, variable_space=space)
    backend.assert_not_called()
    options = {"fixed_features_list": [{0: 7.0}], "max_combinations": 1}
    dispatch.optimize_acqf(None, bounds, 1, variable_space=space, optimizer_options=options)
    assert backend.call_args.args[4] == [{0: 7.0}]
    assert options == {"fixed_features_list": [{0: 7.0}], "max_combinations": 1}


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_enumeration_limit(categorical_space, limit):
    bounds, space = categorical_space
    with pytest.raises(ValueError, match="positive integer"):
        dispatch.optimize_acqf(
            None, bounds, 1, variable_space=space, optimizer_options={"max_combinations": limit}
        )


def test_mixed_botorch_auto_cartesian_product(monkeypatch):
    bounds = torch.tensor([[0.0, 0.2], [5.0, 2.9]], dtype=torch.double)
    space = MixedVariableSpace(bounds, integer_dims=(1,), categorical_values={0: (5, 0)})
    backend = Mock(return_value=(torch.zeros(1, 2), torch.zeros(1)))
    monkeypatch.setattr(dispatch, "optimize_acqf_mixed_botorch", backend)
    dispatch.optimize_acqf(None, bounds, 1, variable_space=space)
    assert backend.call_args.args[4] == [
        {0: 5.0, 1: 1.0},
        {0: 5.0, 1: 2.0},
        {0: 0.0, 1: 1.0},
        {0: 0.0, 1: 2.0},
    ]
