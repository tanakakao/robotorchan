"""Integration contracts for the unified numeric search space."""

import pytest
import torch

from robotorchan.models.capabilities import InputType
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.study import Categorical, Integer, SearchSpace, Trial, TrialState, create_study
from robotorchan.workflow.problem import ProblemSpec
from robotorchan.workflow.recommendation import recommend


def test_integer_initial_sampling_balances_endpoints() -> None:
    study = create_study(search_space={"n": Integer(1, 4)}, seed=17)
    trials = study.ask_batch(64)
    counts = [sum(t.params["n"] == n for t in trials) for n in range(1, 5)]
    assert counts == [16, 16, 16, 16]


def test_fractional_legacy_integer_bounds() -> None:
    bounds = torch.tensor([[0.8], [2.2]], dtype=torch.double)
    domain = MixedVariableSpace(bounds, integer_dims=(0,))
    study = create_study(search_space={"n": (0.8, 2.2)}, variable_space=domain, seed=17)
    assert {t.params["n"] for t in study.ask_batch(16)} == {1, 2}


def test_problem_spec_infers_domain_and_checks_conflicts() -> None:
    space = SearchSpace({"cat": Categorical([0, 2])})
    domain = space.resolve_variable_space()
    spec = ProblemSpec.from_variable_space(
        purpose="bayesian_optimization", variable_space=domain
    )
    assert spec.input_type is InputType.MIXED
    assert ProblemSpec.from_variable_space(purpose="bayesian_optimization").input_type is (
        InputType.CONTINUOUS
    )
    with pytest.raises(ValueError, match="conflicts"):
        ProblemSpec.from_variable_space(
            purpose="bayesian_optimization", variable_space=domain, input_type="continuous"
        )


def test_recommended_mixed_study_restores_and_proposes_feasible_context_batch() -> None:
    space = SearchSpace({"x": (0, 1), "cat": Categorical([0, 2]), "context": Integer(1, 2)})
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([0]), torch.tensor([1.0]), 0.2),),
    )
    spec = ProblemSpec.from_variable_space(
        purpose="bayesian_optimization",
        variable_space=space.resolve_variable_space(),
        candidate_constrained=True,
        q=2,
    )
    choices = recommend(
        spec, model="MixedSingleTaskGP", acquisition="qLogExpectedImprovement", optimizer="botorch"
    )
    assert choices
    history = tuple(
        Trial(i, {"x": x, "cat": cat, "context": ctx}, TrialState.COMPLETE, x + cat)
        for i, (x, cat, ctx) in enumerate(
            [(0.25, 0, 1), (0.5, 2, 2), (0.75, 0, 2), (0.9, 2, 1)]
        )
    )
    study = create_study(
        search_space=space,
        recommendation=choices[0],
        initial_trials=history,
        context_names=("context",),
        constraints=constraints,
        n_initial_trials=4,
        seed=17,
        optimizer_kwargs={"raw_samples": 16, "num_restarts": 2},
    )
    trials = study.ask_batch(2, context={"context": 1})
    assert [t.number for t in trials] == [4, 5]
    for trial in trials:
        assert trial.params["x"] >= 0.2 - 1e-7
        assert trial.params["cat"] in (0, 2)
        assert trial.params["context"] == 1
        study.tell(trial, trial.params["x"] + trial.params["cat"])
    assert len(study.trials) == 6


def test_restoration_rejects_category_inside_bounds_but_not_allowed() -> None:
    trial = Trial(0, {"cat": 1.0}, TrialState.COMPLETE, 0.5)
    with pytest.raises(ValueError, match="categorical"):
        create_study(
            search_space={"cat": Categorical([0, 2])},
            initial_trials=[trial],
        )
