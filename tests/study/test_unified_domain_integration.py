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
    spec = ProblemSpec.from_variable_space(purpose="bayesian_optimization", variable_space=domain)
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
        for i, (x, cat, ctx) in enumerate([(0.25, 0, 1), (0.5, 2, 2), (0.75, 0, 2), (0.9, 2, 1)])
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


@pytest.mark.parametrize(
    "name,definition,values",
    [
        ("cat", Categorical([0, 2, 5]), (0, 2, 5)),
        ("n", Integer(1, 3), (1, 2, 3)),
    ],
)
def test_fully_discrete_botorch_study(name, definition, values) -> None:
    history = tuple(
        Trial(i, {name: float(value)}, TrialState.COMPLETE, float(i))
        for i, value in enumerate(values)
    )
    study = create_study(
        search_space={name: definition},
        initial_trials=history,
        n_initial_trials=3,
        optimizer_kwargs={"raw_samples": 8, "num_restarts": 2},
        seed=17,
    )
    for _ in range(2):
        trial = study.ask()
        assert trial.params[name] in values
        study.tell(trial, float(trial.params[name]))
    assert len(study.trials) == 5


@pytest.mark.parametrize("category", [2.0, 1.0])
def test_decoupled_proposer_respects_typed_domain(category: float) -> None:
    def propose(history, bounds, *, q, fixed_features):
        assert not history
        assert fixed_features == {1: 1}
        assert q == 1
        return bounds.new_tensor([[category, 1.0]]), torch.tensor([[True, False]]), None

    study = create_study(
        search_space={"cat": Categorical([0, 2]), "n": Integer(1, 3)},
        context_names=("n",),
        output_names=("objective", "constraint"),
        decoupled_proposer=propose,
    )
    if category == 1.0:
        with pytest.raises(ValueError, match=r"categorical|infeasible"):
            study.ask(context={"n": 1})
        assert not study.trials
    else:
        trial = study.ask(context={"n": 1})
        assert trial.params["cat"] == 2.0
        assert trial.evaluation_mask == ("objective",)
        completed = study.tell(trial, observations={"objective": 0.5})
        assert completed.state is TrialState.COMPLETE
