"""Typed search-space contracts and Study initial sampling."""

import pytest
import torch

from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.study import Categorical, Continuous, Integer, SearchSpace, Study, create_study


def test_typed_space_preserves_order_and_numeric_codes() -> None:
    codes = [8, -2, 3]
    space = SearchSpace({"cat": Categorical(codes), "x": Continuous(0, 1), "n": Integer(2, 5)})
    codes.append(99)
    assert list(space.bounds) == ["cat", "x", "n"]
    domain = space.resolve_variable_space()
    assert domain is not None
    assert domain.integer_dims == (2,)
    assert domain.categorical_values == {0: (8.0, -2.0, 3.0)}
    assert torch.equal(domain.bounds, torch.tensor([[-2, 0, 2], [8, 1, 5]], dtype=torch.double))
    space.validate({"cat": 3, "x": 0.5, "n": 4})
    with pytest.raises(ValueError, match="categorical"):
        space.validate({"cat": 0, "x": 0.5, "n": 4})
    with pytest.raises(ValueError, match="integer"):
        space.validate({"cat": 3, "x": 0.5, "n": 4.5})


@pytest.mark.parametrize(
    "factory,args",
    [
        (Continuous, (1, 1)),
        (Continuous, (False, 1)),
        (Integer, (0.5, 3)),
        (Integer, (1, float("inf"))),
        (Categorical, ([],)),
        (Categorical, ([1],)),
        (Categorical, ([1, 1],)),
        (Categorical, ([0, True],)),
        (Categorical, ([0, float("nan")],)),
        (Categorical, (["a", "b"],)),
    ],
)
def test_invalid_definitions(factory, args) -> None:
    with pytest.raises(ValueError):
        factory(*args)


def test_legacy_and_explicit_domains() -> None:
    legacy = SearchSpace({"x": (0, 1), "cat": (0, 3)})
    assert legacy.resolve_variable_space() is None
    domain = MixedVariableSpace(
        torch.tensor([[0, 0], [1, 3]], dtype=torch.double),
        categorical_values={1: (0, 3)},
    )
    assert legacy.resolve_variable_space(domain) is domain
    typed = SearchSpace({"x": Continuous(0, 1), "cat": Categorical([0, 3])})
    assert typed.resolve_variable_space(domain) is domain
    contradictory = SearchSpace({"x": (0, 1), "cat": Integer(0, 3)})
    with pytest.raises(ValueError, match="conflicts"):
        contradictory.resolve_variable_space(domain)


@pytest.mark.parametrize("direct", [False, True])
def test_study_initial_candidates_from_typed_space(direct: bool) -> None:
    definitions = {"x": (0, 1), "n": Integer(1, 4), "cat": Categorical([0, 3, 7])}
    study = (
        Study(SearchSpace(definitions), seed=17, n_initial_trials=8)
        if direct
        else create_study(search_space=definitions, seed=17, n_initial_trials=8)
    )
    for trial in study.ask_batch(8):
        assert trial.params["cat"] in (0, 3, 7)
        assert trial.params["n"].is_integer()
        assert 1 <= trial.params["n"] <= 4
        study.tell(trial, trial.params["x"])
    assert len(study.trials) == 8


def test_typed_continuous_keeps_continuous_domain() -> None:
    assert SearchSpace({"x": Continuous(0, 1)}).resolve_variable_space() is None


def test_study_rejects_near_equal_distinct_bounds_before_generation() -> None:
    space = SearchSpace({"x": (0.0, 1.0), "cat": (0, 3)})
    bounds = torch.tensor([[0.0, 0.0], [1.000001, 3.0]], dtype=torch.double)
    domain = MixedVariableSpace(bounds, categorical_values={1: (0, 3)})
    with pytest.raises(ValueError, match="bounds must match"):
        space.resolve_variable_space(domain)


def test_study_normalizes_explicit_float32_space_to_study_coordinates() -> None:
    space = SearchSpace({"x": (0.1, 0.9), "cat": Categorical([0, 3])})
    bounds = torch.tensor([[0.1, 0], [0.9, 3]], dtype=torch.float32)
    domain = MixedVariableSpace(bounds, categorical_values={1: (0, 3)})
    resolved = space.resolve_variable_space(domain)
    assert resolved is not None
    assert resolved.bounds.dtype == torch.double
    assert torch.equal(resolved.bounds, torch.tensor([[0.1, 0], [0.9, 3]], dtype=torch.double))
    assert resolved.categorical_values == domain.categorical_values
    assert domain.bounds.dtype == torch.float32
