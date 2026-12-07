"""Mixed temporal model and optimizer integration on original input coordinates."""

from itertools import pairwise

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.knowledge_gradient import qMultiFidelityKnowledgeGradient
from botorch.models import ModelListGP

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.forecast import ForecastAwareAcquisition, make_forecast_logehvi
from robotorchan.acquisition.temporal_cost import TemporalCostAwareAcquisition
from robotorchan.acquisition.temporal_robust import (
    TemporalCategoricalRobustAcquisition,
    TemporalRobustAcquisition,
)
from robotorchan.models.standard.multi_fidelity import MixedSingleTaskMultiFidelityGP
from robotorchan.models.standard.single_task import MixedSingleTaskGP
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim import create_optimizer
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.forecast_constraints import forecast_candidate_constraints
from robotorchan.optim.temporal_combinatorial import discrete_scenario_constraints
from robotorchan.optim.temporal_mixed import optimize_temporal_alternating


def mixed_data():
    x = torch.tensor(
        [
            [0.1, 0.0, 0, 0, 0],
            [0.4, 0.1, 1, 2, 1],
            [0.8, 0.2, 2, 0, 0],
            [0.2, 0.3, 0, 2, 1],
            [0.6, 0.4, 1, 0, 1],
            [0.9, 0.5, 2, 2, 0],
        ],
        dtype=torch.double,
    )
    y = x[:, :1] + x[:, 2:3] - x[:, 1:2] + 0.2 * x[:, 3:4]
    bounds = x.new_tensor([[0, 0, 0, 0, 0], [1, 1, 2, 2, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(2,), categorical_values={3: (0, 2)})
    return x, y, space


def test_native_mixed_temporal_posterior_uses_arrived_history():
    x, y, _ = mixed_data()
    arrivals = x.new_tensor([0.0, 0.1, 0.2, 0.3, 0.8, 0.9])
    altered = y.clone()
    altered[4:] = 1000
    kwargs = {"decision_time": 0.6, "time_dim": 1, "cat_dims": [3], "available_times": arrivals}
    model = make_dynamic_gp(x, y, **kwargs)
    other = make_dynamic_gp(x, altered, **kwargs)
    assert isinstance(model, MixedSingleTaskGP)
    torch.testing.assert_close(model.raw_train_X, x[:4])
    torch.testing.assert_close(model.raw_train_Y, other.raw_train_Y)
    model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    query = x[:2].clone()
    query[:, 1] = 0.7
    posterior = model.posterior(query.unsqueeze(0))
    assert posterior.mean.shape == (1, 2, 1)
    assert torch.isfinite(posterior.variance).all()
    with pytest.raises(ValueError, match="Time must be continuous"):
        make_dynamic_gp(x, y, decision_time=0.6, time_dim=1, cat_dims=[1])


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("optimizer", ["botorch", "sobol"])
def test_fixed_time_mixed_native_acquisition(q, optimizer):
    torch.manual_seed(17)
    x, y, space = mixed_data()
    model = make_dynamic_gp(x, y, decision_time=0.6, time_dim=1, cat_dims=[3]).eval()
    acq = make_dynamic_acquisition(model, method="ucb", q=q)
    kwargs = {}
    if optimizer == "botorch":
        kwargs["optimizer_options"] = {
            "fixed_features_list": [{2: i, 3: c} for i in range(3) for c in (0, 2)]
        }
        kwargs["options"] = {"maxiter": 5}
    else:
        kwargs["seed"] = 17
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([0, 2]), x.new_tensor([1, -0.1]), 0.0),)
    )
    candidate, value = optimize_acqf_at_time(
        acq,
        space.bounds,
        decision_time=0.6,
        target_time=0.7,
        time_dim=1,
        context_indices=(4,),
        context=x.new_tensor([1]),
        variable_space=space,
        constraints=constraints,
        optimizer=optimizer,
        q=q,
        num_restarts=2,
        raw_samples=16,
        **kwargs,
    )
    assert candidate.shape == (q, 5)
    torch.testing.assert_close(candidate[:, 1], x.new_full((q,), 0.7))
    torch.testing.assert_close(candidate[:, 4], x.new_ones(q))
    assert torch.all(candidate[:, 2] == candidate[:, 2].round())
    assert torch.all((candidate[:, 3] == 0) | (candidate[:, 3] == 2))
    assert torch.all(candidate[:, 0] - 0.1 * candidate[:, 2] >= -1e-6)
    assert torch.isfinite(value).all()


def test_mixed_fixed_coordinate_conflicts():
    x, y, space = mixed_data()
    model = make_dynamic_gp(x, y, decision_time=0.6, time_dim=1, cat_dims=[3])

    class Utility(AcquisitionFunction):
        def forward(self, X):
            return X[..., 0].sum(-1)

    acq = Utility(model)
    kwargs = {"decision_time": 0.6, "target_time": 0.7, "time_dim": 1}
    with pytest.raises(ValueError, match="Time must be continuous"):
        optimize_acqf_at_time(
            acq,
            space.bounds,
            variable_space=MixedVariableSpace(space.bounds, integer_dims=(1,)),
            **kwargs,
        )
    with pytest.raises(ValueError, match="Conflicting fixed feature"):
        optimize_acqf_at_time(
            acq,
            space.bounds,
            variable_space=space,
            optimizer_options={"fixed_features_list": [{1: 0.2, 2: 1, 3: 0}]},
            **kwargs,
        )


@pytest.mark.parametrize("q", [1, 2])
def test_mixed_forecast_multiobjective_cost(q):
    x, y, space = mixed_data()
    model = ModelListGP(
        make_dynamic_gp(x, y, decision_time=0.6, time_dim=1, cat_dims=[3]),
        make_dynamic_gp(x, -y + x[:, 4:5], decision_time=0.6, time_dim=1, cat_dims=[3]),
        make_dynamic_gp(x, x[:, :1] - 0.8, decision_time=0.6, time_dim=1, cat_dims=[3]),
    ).eval()
    reference = x.clone()
    reference[:, 1] = 0.7
    scenarios = x.new_tensor([[0], [1]])
    acquisition = make_forecast_logehvi(
        model,
        reference,
        x.new_tensor([-5, -5]),
        (4,),
        scenarios,
        target_time=0.7,
        time_dim=1,
        objective_indices=(0, 1),
        constraint_indices=(2,),
        mc_samples=16,
        seed=21,
    )
    cost = TemporalCostAwareAcquisition(acquisition, cost=lambda z: 1 + z[..., 2], log_utility=True)
    physical = CandidateConstraints(
        inequality_constraints=((torch.tensor([0, 4]), x.new_tensor([1, -0.2]), 0.0),)
    )
    candidate, value = optimize_acqf_at_time(
        cost,
        space.bounds,
        decision_time=0.6,
        target_time=0.7,
        time_dim=1,
        context_indices=(4,),
        context=scenarios[0],
        variable_space=space,
        constraints=forecast_candidate_constraints(physical, (4,), scenarios),
        optimizer="sobol",
        q=q,
        raw_samples=32,
        seed=12,
    )
    assert torch.all(candidate[:, 0] >= 0.2 - 1e-6)
    assert torch.all(candidate[:, 1] == 0.7)
    assert torch.all(candidate[:, 4] == 0)
    assert torch.all(candidate[:, 2] == candidate[:, 2].round())
    assert torch.all((candidate[:, 3] == 0) | (candidate[:, 3] == 2))
    assert torch.isfinite(value).all()


@pytest.mark.parametrize("q", [1, 2])
def test_mixed_continuous_perturbations_and_forecast(q):
    x, y, space = mixed_data()
    model = make_dynamic_gp(x, y, decision_time=0.6, time_dim=1, cat_dims=[3]).eval()

    class Utility(AcquisitionFunction):
        def forward(self, X):
            assert torch.all(X[..., 1] == 0.7)
            assert torch.all(X[..., 2] == X[..., 2].round())
            assert torch.all((X[..., 3] == 0) | (X[..., 3] == 2))
            assert torch.all((X[..., 0] >= 0) & (X[..., 0] <= 1))
            return -(X[..., 0] - X[..., 4]).square().sum(-1)

    robust = TemporalRobustAcquisition(
        Utility(model),
        x.new_tensor([[-0.1], [0.1]]),
        dimensions=(0,),
        time_dim=1,
        log_worst_case=True,
    )
    cost = TemporalCostAwareAcquisition(robust, cost=lambda z: 1 + z[..., 4], log_utility=True)
    scenarios = x.new_tensor([[0], [1]])
    forecast = ForecastAwareAcquisition(cost, (4,), scenarios, log_utility=True)
    physical = CandidateConstraints(
        inequality_constraints=(
            (torch.tensor([0]), x.new_tensor([1]), 0.15),
            (torch.tensor([0]), x.new_tensor([-1]), -0.85),
        )
    )
    candidate, value = optimize_acqf_at_time(
        forecast,
        space.bounds,
        decision_time=0.6,
        target_time=0.7,
        time_dim=1,
        context_indices=(4,),
        context=scenarios[0],
        variable_space=space,
        constraints=physical,
        optimizer="sobol",
        q=q,
        raw_samples=32,
        seed=12,
    )
    assert torch.all((candidate[:, 0] >= 0.15) & (candidate[:, 0] <= 0.85))
    assert torch.isfinite(value).all()


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("optimizer", ["de", "ga"])
def test_mixed_evolutionary_fixed_coordinates(q, optimizer):
    x, y, space = mixed_data()
    model = make_dynamic_gp(x, y, decision_time=0.6, time_dim=1, cat_dims=[3])

    class Utility(AcquisitionFunction):
        def forward(self, X):
            assert torch.all(X[..., 1] == 0.7)
            assert torch.all(X[..., 4] == 1)
            assert torch.all(X[..., 2] == X[..., 2].round())
            assert torch.all((X[..., 3] == 0) | (X[..., 3] == 2))
            return (X[..., 0] + X[..., 2] + X[..., 3]).sum(-1)

    options = (
        {"options": {"maxiter": 2, "popsize": 4}}
        if optimizer == "de"
        else {"population_size": 32, "generations": 3}
    )
    candidate, value = optimize_acqf_at_time(
        Utility(model),
        space.bounds,
        decision_time=0.6,
        target_time=0.7,
        time_dim=1,
        context_indices=(4,),
        context=x.new_tensor([1]),
        variable_space=space,
        optimizer=optimizer,
        optimizer_options=options,
        constraints=CandidateConstraints(
            inequality_constraints=((torch.tensor([0]), x.new_tensor([1]), 0.1),)
        ),
        q=q,
        seed=19,
    )
    assert candidate.shape == (q, 5)
    assert torch.all(candidate[:, 0] >= 0.1 - 1e-6)
    assert torch.isfinite(value).all()


@pytest.mark.parametrize("q", [1, 2])
def test_mixed_category_perturbation_with_fixed_fidelity(q):
    x, y, space = mixed_data()
    # Append a separate, explicitly fixed fidelity coordinate.
    x = torch.cat((x, x[:, :1]), dim=1)
    bounds = torch.cat((space.bounds, x.new_tensor([[0], [1]])), dim=1)
    space = MixedVariableSpace(bounds, integer_dims=(2,), categorical_values={3: (0, 2)})
    model = make_dynamic_gp(x, y, decision_time=0.6, time_dim=1, cat_dims=[3])

    class Utility(AcquisitionFunction):
        def forward(self, X):
            assert torch.all(X[..., 1] == 0.7)
            assert torch.all(X[..., 4] == 1)
            assert torch.all(X[..., 5] == 0.5)
            assert torch.all(X[..., 2] == X[..., 2].round())
            assert torch.all((X[..., 3] == 0) | (X[..., 3] == 2))
            return (X[..., 0] + X[..., 3]).sum(-1)

    robust = TemporalCategoricalRobustAcquisition(
        Utility(model),
        {3: x.new_tensor([0, 2])},
        {3: x.new_tensor([[0, 2], [2, 0]])},
        time_dim=1,
    )

    def physical(z):
        return z[0] - 0.1 * z[3]

    constraints = discrete_scenario_constraints(
        robust.scenario_inputs,
        bounds,
        q=q,
        constraints=CandidateConstraints(nonlinear_inequality_constraints=((physical, True),)),
        variable_space=space,
    )
    candidate, value = optimize_acqf_at_time(
        robust,
        bounds,
        decision_time=0.6,
        target_time=0.7,
        time_dim=1,
        context_indices=(4, 5),
        context=x.new_tensor([1, 0.5]),
        variable_space=space,
        constraints=constraints,
        optimizer="sobol",
        q=q,
        raw_samples=32,
        seed=23,
    )
    for scenario in robust.scenario_inputs(candidate):
        assert torch.all(scenario[:, 0] - 0.1 * scenario[:, 3] >= -1e-6)
    assert torch.isfinite(value).all()


def test_alternating_mixed_feasible_monotone_restarts():
    x, y, space = mixed_data()
    model = make_dynamic_gp(x, y, decision_time=0.6, time_dim=1, cat_dims=[3])

    class Utility(AcquisitionFunction):
        def forward(self, X):
            assert torch.all(X[..., 1] == 0.7)
            assert torch.all(X[..., 4] == 1)
            assert torch.all(X[..., 2] == X[..., 2].round())
            assert torch.all((X[..., 3] == 0) | (X[..., 3] == 2))
            return (-(X[..., 0] - 0.75).square() + X[..., 2] + X[..., 3]).sum(-1)

    def physical(z):
        return z[0] - 0.2 * z[2] - 0.1 * z[3]

    starts = x.new_tensor([[0.25, 0.7, 0, 0, 1], [0.9, 0.7, 0, 2, 1]])
    constraints = CandidateConstraints(nonlinear_inequality_constraints=((physical, True),))
    kwargs = dict(
        decision_time=0.6,
        target_time=0.7,
        time_dim=1,
        context_indices=(4,),
        context=x.new_tensor([1]),
        constraints=constraints,
        max_steps=6,
        num_samples=64,
        seed=31,
    )
    utility = Utility(model)
    result = optimize_temporal_alternating(utility, starts, space, **kwargs)
    repeat = create_optimizer("optimize_temporal_alternating", **kwargs)(utility, starts, space)
    torch.testing.assert_close(result.candidates, repeat.candidates)
    torch.testing.assert_close(result.acquisition_value, repeat.acquisition_value)
    assert result.metadata == repeat.metadata
    point = result.candidates[0]
    assert physical(point) >= 0
    assert point[2] == 2
    assert point[3] == 2
    assert abs(point[0] - 0.75) < 0.05
    assert len(result.metadata["utility_history"]) == 2
    for trace in result.metadata["utility_history"]:
        assert all(a <= b for a, b in pairwise(trace))
    torch.testing.assert_close(result.acquisition_value, utility(result.candidates).reshape(()))
    invalid = starts.clone()
    invalid[:, 1] = 0.6
    with pytest.raises(ValueError, match="Restart does not preserve"):
        optimize_temporal_alternating(utility, invalid, space, **kwargs)
    infeasible = x.new_tensor([[0.0, 0.7, 2, 2, 1]])
    with pytest.raises(ValueError, match="No feasible alternating restart"):
        optimize_temporal_alternating(utility, infeasible, space, **kwargs)


def test_alternating_keeps_feasible_restart_when_sampling_cannot_improve():
    x, y, space = mixed_data()
    model = make_dynamic_gp(x, y, decision_time=0.6, time_dim=1, cat_dims=[3])

    class Utility(AcquisitionFunction):
        def forward(self, X):
            return X[..., 0].sum(-1)

    start = x.new_tensor([[0.5, 0.7, 1, 0, 1]])
    constraints = CandidateConstraints(
        equality_constraints=((torch.tensor([0]), x.new_tensor([1]), 0.5),),
    )
    result = optimize_temporal_alternating(
        Utility(model),
        start,
        space,
        decision_time=0.6,
        target_time=0.7,
        time_dim=1,
        context_indices=(4,),
        context=x.new_tensor([1]),
        constraints=constraints,
        num_samples=1,
        seed=11,
    )
    torch.testing.assert_close(result.candidates, start)
    torch.testing.assert_close(result.acquisition_value, x.new_tensor(0.5))


def test_mixed_temporal_one_shot_requires_dedicated_optimizer():
    x, y, space = mixed_data()
    model = MixedSingleTaskMultiFidelityGP(x, y, cat_dims=[3], data_fidelities=[4])
    acquisition = qMultiFidelityKnowledgeGradient(model, num_fantasies=4)
    with pytest.raises(NotImplementedError, match="one-shot"):
        optimize_acqf_at_time(
            acquisition, space.bounds, decision_time=0.6, target_time=0.7, time_dim=1
        )
    start = x[:1].clone()
    start[:, 1] = 0.7
    with pytest.raises(NotImplementedError, match="one-shot"):
        optimize_temporal_alternating(
            acquisition, start, space, decision_time=0.6, target_time=0.7, time_dim=1
        )
