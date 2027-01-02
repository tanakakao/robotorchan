"""Domain-aware Study model defaults and explicit model selection."""

import pytest
import torch

from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.study import Categorical, Continuous, Integer, SearchSpace, Study, create_study
from robotorchan.study.generation import CandidateGenerator


@pytest.mark.parametrize(
    "definitions,expected,cat_dims",
    [
        ({"x": Continuous(0, 1)}, SingleTaskGP, None),
        ({"n": Integer(0, 3)}, SingleTaskGP, None),
        ({"x": (0, 1), "n": Integer(0, 3)}, SingleTaskGP, None),
        ({"cat": Categorical([0, 1])}, MixedSingleTaskGP, [0]),
        ({"x": (0, 1), "cat": Categorical([0, 1])}, MixedSingleTaskGP, [1]),
        ({"cat": Categorical([0, 2]), "n": Integer(0, 3)}, MixedSingleTaskGP, [0]),
        (
            {"a": Categorical([0, 1]), "x": (0, 1), "b": Categorical([0, 2])},
            MixedSingleTaskGP,
            [0, 2],
        ),
    ],
)
def test_default_model_selection(definitions, expected, cat_dims) -> None:
    generator = CandidateGenerator(SearchSpace(definitions))
    assert generator.model is expected
    assert generator.model_kwargs.get("cat_dims") == cat_dims


def test_legacy_domain_selects_mixed_model() -> None:
    space = SearchSpace({"x": (0, 1), "cat": (0, 2)})
    domain = MixedVariableSpace(
        torch.tensor([[0, 0], [1, 2]], dtype=torch.double),
        categorical_values={1: (0, 2)},
    )
    generator = CandidateGenerator(space, variable_space=domain)
    assert generator.model is MixedSingleTaskGP
    assert generator.model_kwargs["cat_dims"] == [1]


@pytest.mark.parametrize("model", [SingleTaskGP, "SingleTaskGP"])
def test_explicit_standard_model_wins(model) -> None:
    generator = CandidateGenerator(SearchSpace({"cat": Categorical([0, 1])}), model=model)
    assert generator.model is SingleTaskGP
    assert "cat_dims" not in generator.model_kwargs


@pytest.mark.parametrize("model", [MixedSingleTaskGP, "MixedSingleTaskGP"])
def test_explicit_mixed_model_receives_dimensions(model) -> None:
    space = SearchSpace({"x": (0, 1), "cat": Categorical([0, 1])})
    options = {"cat_dims": [-1]}
    generator = CandidateGenerator(space, model=model, model_kwargs=options)
    assert generator.model is MixedSingleTaskGP
    assert generator.model_kwargs["cat_dims"] == [1]
    assert options == {"cat_dims": [-1]}


@pytest.mark.parametrize("cat_dims", [[], [0], [1, 1], [True], [2], None])
def test_conflicting_categorical_dimensions_rejected(cat_dims) -> None:
    space = SearchSpace({"x": (0, 1), "cat": Categorical([0, 1])})
    with pytest.raises(ValueError, match="cat_dims"):
        CandidateGenerator(space, model_kwargs={"cat_dims": cat_dims})


def test_custom_model_arguments_are_not_injected() -> None:
    def custom_model(train_x, train_y):
        return SingleTaskGP(train_x, train_y)

    generator = CandidateGenerator(SearchSpace({"cat": Categorical([0, 1])}), model=custom_model)
    assert generator.model is custom_model
    assert generator.model_kwargs == {}


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("manual_configs", [False, True])
def test_study_fits_default_mixed_model_and_proposes(direct: bool, manual_configs: bool) -> None:
    definitions = {"x": (0, 1), "cat": Categorical([0, 1, 2])}
    kwargs = {
        "seed": 17,
        "n_initial_trials": 4,
        "optimizer_kwargs": {
            "raw_samples": 16,
            "num_restarts": 2,
        },
    }
    if manual_configs:
        kwargs["optimizer_kwargs"]["optimizer_options"] = {
            "fixed_features_list": [{1: 0.0}, {1: 1.0}, {1: 2.0}]
        }
    study = (
        Study(SearchSpace(definitions), **kwargs)
        if direct
        else create_study(search_space=definitions, **kwargs)
    )
    study.optimize(
        lambda trial: -((trial.params["x"] - 0.4) ** 2) + trial.params["cat"],
        max_evaluations=6,
    )
    assert len(study.trials) == 6
    assert study.best_value is not None
    assert all(t.params["cat"] in (0, 1, 2) for t in study.trials)


@pytest.mark.parametrize(
    "definitions,X",
    [
        ({"cat": Categorical([0, 1, 2])}, [[0], [1], [2], [0]]),
        ({"n": Integer(0, 3)}, [[0], [1], [2], [3]]),
    ],
)
def test_default_model_fit_and_posterior(definitions, X) -> None:
    generator = CandidateGenerator(SearchSpace(definitions))
    train_x = torch.tensor(X, dtype=torch.double)
    train_y = torch.tensor([[0.1], [0.7], [0.4], [0.2]], dtype=torch.double)
    model = generator.model(train_x, train_y, **generator.model_kwargs)
    model.fit()
    posterior = model.posterior(train_x)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
