"""Comparable public API examples for the Phase 8 usability audit."""

import json
from pathlib import Path

import pandas as pd
import torch
from ax.api.client import Client
from ax.api.configs import RangeParameterConfig
from baybe import Campaign
from baybe.objectives import SingleTargetObjective
from baybe.parameters import NumericalContinuousParameter
from baybe.searchspace import SearchSpace
from baybe.targets import NumericalTarget
from bofire.data_models.domain.api import Domain
from bofire.data_models.features.api import ContinuousInput, ContinuousOutput
from bofire.data_models.objectives.api import MaximizeObjective
from bofire.data_models.strategies.api import SoboStrategy
from bofire.strategies.api import map as map_strategy
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP as BoTorchGP
from botorch.optim import optimize_acqf as optimize_botorch
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from optuna import create_study as create_optuna
from optuna import load_study
from optuna.distributions import FloatDistribution
from optuna.samplers import TPESampler
from optuna.trial import create_trial

from robotorchan.acquisition import create_acquisition, list_acquisitions
from robotorchan.models import SingleTaskGP, create_model, list_models
from robotorchan.optim import (
    create_optimizer,
    create_search_strategy,
    list_optimizers,
    list_search_strategies,
    optimize_acqf,
)
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.study import Trial, TrialState, create_study
from robotorchan.workflow import ProblemSpec, check_compatibility, recommend

BOUNDS = torch.tensor([[0.0], [1.0]], dtype=torch.double)
TRAIN_X = torch.tensor([[0.08], [0.23], [0.46], [0.85]], dtype=torch.double)
SEED = 17
OPTIMIZE = {"q": 1, "num_restarts": 2, "raw_samples": 24}


def objective(x):
    return 1 - (x - 0.70) ** 2


def low_level(x, y):
    model = SingleTaskGP(x, y)
    model.fit()
    posterior = model.posterior(x)
    assert posterior.mean.shape == y.shape
    acquisition = qLogExpectedImprovement(model, best_f=y.max())
    candidate, _ = optimize_acqf(acquisition, BOUNDS, **OPTIMIZE)
    return candidate.detach()


def botorch_low_level(x, y):
    model = BoTorchGP(x, y)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    posterior = model.posterior(x)
    assert posterior.mean.shape == y.shape
    acquisition = qLogExpectedImprovement(model, best_f=y.max())
    candidate, _ = optimize_botorch(acquisition, BOUNDS, **OPTIMIZE)
    return candidate.detach()


def factory(x, y):
    model = create_model("SingleTaskGP", x, y)
    model.fit()
    posterior = model.posterior(x)
    assert posterior.mean.shape == y.shape
    acquisition = create_acquisition("qLogExpectedImprovement", model=model, best_f=y.max())
    optimize = create_optimizer("botorch", **OPTIMIZE)
    candidate, _ = optimize(acquisition, BOUNDS)
    return candidate.detach()


def study_from_data(x, y, *, recommendation=None):
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        seed=SEED,
        optimizer_kwargs={"num_restarts": 2, "raw_samples": 24},
        recommendation=recommendation,
    )
    for point, value in zip(x.flatten().tolist(), y.flatten().tolist(), strict=True):
        trial = study.add_trial({"x": point})
        study.start_trial(trial.number)
        study.tell(trial.number, value)
    return study


def study_basic(x, y):
    study = study_from_data(x, y)
    trial = study.ask()
    candidate = x.new_tensor([[trial.params["x"]]])
    study.tell(trial.number, objective(candidate).item())
    return candidate


def study_workflow(x, y):
    spec = ProblemSpec(purpose="bayesian_optimization")
    names = {
        "model": "SingleTaskGP",
        "acquisition": "qLogExpectedImprovement",
        "optimizer": "botorch",
    }
    assert names["model"] in list_models()
    assert names["acquisition"] in list_acquisitions()
    assert names["optimizer"] in list_optimizers()
    assert "SobolSearchStrategy" in list_search_strategies()
    strategy = create_search_strategy("SobolSearchStrategy", BOUNDS, num_samples=16, seed=SEED)
    assert strategy is not None
    compatibility = check_compatibility(spec, **names)
    choices = recommend(spec, **names)
    assert choices and choices[0].compatibility.status == compatibility.status
    study = study_from_data(x, y, recommendation=choices[0])
    trial = study.ask()
    candidate = x.new_tensor([[trial.params["x"]]])
    study.tell(trial.number, objective(candidate).item())
    return candidate


def initial_frame(x, y):
    return pd.DataFrame({"x": x.flatten().tolist(), "score": y.flatten().tolist()})


def dataframe_study(frame):
    x = torch.as_tensor(frame[["x"]].to_numpy(), dtype=torch.double)
    y = torch.as_tensor(frame[["score"]].to_numpy(), dtype=torch.double)
    study = study_from_data(x, y)
    trial = study.ask()
    candidate = x.new_tensor([[trial.params["x"]]])
    value = objective(candidate).item()
    study.tell(trial, value)
    trial_frame = study.trials_dataframe(states=(TrialState.COMPLETE,))
    assert len(trial_frame) == len(frame) + 1
    return candidate, list(trial_frame.columns)


def optuna_from_frame(frame, **settings):
    distribution = {"x": FloatDistribution(0.0, 1.0)}
    study = create_optuna(
        direction="maximize", sampler=TPESampler(seed=SEED, n_startup_trials=4), **settings
    )
    for point, value in frame.itertuples(index=False, name=None):
        study.add_trial(create_trial(params={"x": point}, distributions=distribution, value=value))
    return study, distribution


def optuna_basic(frame):
    study, distribution = optuna_from_frame(frame)
    trial = study.ask(distribution)
    candidate = TRAIN_X.new_tensor([[trial.params["x"]]])
    study.tell(trial.number, objective(candidate).item())
    assert len(study.trials_dataframe()) == len(frame) + 1
    return candidate


def ax_from_frame(frame):
    client = Client(random_seed=SEED)
    client.configure_experiment(parameters=[RangeParameterConfig("x", (0.0, 1.0), "float")])
    client.configure_optimization(objective="score")
    for point, value in frame.itertuples(index=False, name=None):
        index = client.attach_trial(parameters={"x": point})
        client.complete_trial(index, raw_data={"score": value})
    return client


def ax_basic(frame):
    client = ax_from_frame(frame)
    ((index, parameters),) = client.get_next_trials(max_trials=1).items()
    candidate = TRAIN_X.new_tensor([[parameters["x"]]])
    client.complete_trial(index, raw_data={"score": objective(candidate).item()})
    return candidate


def baybe_from_frame(frame):
    space = SearchSpace.from_product([NumericalContinuousParameter("x", (0.0, 1.0))])
    campaign = Campaign(space, SingleTargetObjective(NumericalTarget(name="score")))
    campaign.add_measurements(frame)
    return campaign


def baybe_basic(frame):
    campaign = baybe_from_frame(frame)
    recommendation = campaign.recommend(batch_size=1)
    candidate = torch.as_tensor(recommendation[["x"]].to_numpy(), dtype=torch.double)
    campaign.add_measurements(recommendation.assign(score=objective(candidate).flatten().tolist()))
    assert len(campaign.measurements) == len(frame) + 1
    return candidate


def bofire_from_frame(frame):
    domain = Domain.from_lists(
        inputs=[ContinuousInput(key="x", bounds=(0.0, 1.0))],
        outputs=[ContinuousOutput(key="score", objective=MaximizeObjective())],
    )
    strategy = map_strategy(SoboStrategy(domain=domain, seed=SEED))
    strategy.tell(frame.assign(valid_score=1))
    return strategy


def bofire_basic(frame):
    strategy = bofire_from_frame(frame)
    recommendation = strategy.ask(candidate_count=1)
    candidate = torch.as_tensor(recommendation[["x"]].to_numpy(), dtype=torch.double)
    strategy.tell(recommendation[["x"]].assign(score=objective(candidate).item(), valid_score=1))
    assert len(strategy.experiments) == len(frame) + 1
    return candidate


def known_constrained(x, y, *, use_robotorchan):
    model, optimize = (
        (SingleTaskGP(x, y), optimize_acqf)
        if use_robotorchan
        else (BoTorchGP(x, y), optimize_botorch)
    )
    if use_robotorchan:
        model.fit()
    else:
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    acquisition = qLogExpectedImprovement(model, best_f=y[x >= 0.55].max())
    inequality = [(torch.tensor([0]), x.new_tensor([1.0]), 0.55)]
    constraint_options = (
        {"constraints": CandidateConstraints(inequality_constraints=tuple(inequality))}
        if use_robotorchan
        else {"inequality_constraints": inequality}
    )
    candidate, _ = optimize(acquisition, BOUNDS, **OPTIMIZE, **constraint_options)
    if candidate.item() < 0.55 - 1e-7:
        raise ValueError("Candidate violates the known input constraint.")
    return candidate.detach()


def invalid_fit_botorch():
    return BoTorchGP(TRAIN_X, objective(TRAIN_X).flatten())


def invalid_ax():
    return Client().get_next_trials(max_trials=1)


def ax_out_of_design():
    client = Client()
    client.configure_experiment(parameters=[RangeParameterConfig("x", (0.0, 1.0), "float")])
    index = client.attach_trial(parameters={"x": 1.5})
    return {"attached_trial_id": index, "x": 1.5, "configured_upper_bound": 1.0}


def invalid_optuna():
    return FloatDistribution(1.0, 0.0)


class PosteriorSpread(AcquisitionFunction):
    """Example custom acquisition using a public posterior variance."""

    def forward(self, X):
        return self.model.posterior(X).variance.squeeze(-1).mean(dim=-1)


def custom_model_with_acquisition(x, y, *, use_factory):
    model_class = SingleTaskGP if use_factory else BoTorchGP
    kernel = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=x.shape[-1]))
    if use_factory:
        model = create_model(model_class, x, y, covar_module=kernel)
        model.fit()
        acquisition = create_acquisition(PosteriorSpread, model=model)
        optimize = create_optimizer(optimize_botorch)
    else:
        model = model_class(x, y, covar_module=kernel)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        acquisition = PosteriorSpread(model)
        optimize = optimize_botorch
    candidate, score = optimize(acquisition, BOUNDS, **OPTIMIZE)
    return candidate.detach(), float(score.detach())


def disk_worker(request_path, result_path):
    """Simulate a separate evaluator that sees only the request file."""
    request = json.loads(request_path.read_text())
    x = TRAIN_X.new_tensor([[request["parameters"]["x"]]])
    result = {"trial_id": request["trial_id"], "score": objective(x).item()}
    result_path.write_text(json.dumps(result) + "\n")


def external_result(root, trial_id, parameters):
    request = root / "request.json"
    result = root / "result.json"
    request.write_text(json.dumps({"trial_id": trial_id, "parameters": dict(parameters)}) + "\n")
    disk_worker(request, result)
    returned = json.loads(result.read_text())
    assert returned["trial_id"] == trial_id
    return returned["score"]


def resume_robotorchan(root: Path, frame):
    study = study_from_data(
        torch.as_tensor(frame[["x"]].to_numpy(), dtype=torch.double),
        torch.as_tensor(frame[["score"]].to_numpy(), dtype=torch.double),
    )
    trial = study.ask()
    path = root / "study.json"
    snapshot = [
        dict(number=t.number, params=dict(t.params), state=t.state.value, value=t.value)
        for t in study.trials
    ]
    path.write_text(json.dumps(snapshot) + "\n")
    restored = [
        Trial(**{**row, "state": TrialState(row["state"])}) for row in json.loads(path.read_text())
    ]
    resumed = create_study(
        search_space={"x": (0.0, 1.0)},
        seed=SEED,
        optimizer_kwargs={"num_restarts": 2, "raw_samples": 24},
        initial_trials=restored,
    )
    assert resumed.get_trial(trial.number).state is TrialState.RUNNING
    score = external_result(root, trial.number, trial.params)
    completed = resumed.tell(trial.number, score)
    assert completed.value == score
    next_trial = resumed.ask()
    assert next_trial.number > trial.number
    return {"pending_id": trial.number, "completed_score": score, "next_id": next_trial.number}


def resume_optuna(root: Path, frame):
    uri = f"sqlite:///{root / 'study.db'}"
    study, distribution = optuna_from_frame(frame, storage=uri, study_name="api_comparison")
    trial = study.ask(distribution)
    resumed = load_study(
        study_name="api_comparison", storage=uri, sampler=TPESampler(seed=SEED, n_startup_trials=4)
    )
    assert resumed.trials[trial.number].state.name == "RUNNING"
    score = external_result(root, trial.number, trial.params)
    completed = resumed.tell(trial.number, score)
    assert completed.value == score
    next_trial = resumed.ask(distribution)
    assert next_trial.number > trial.number
    return {"pending_id": trial.number, "completed_score": score, "next_id": next_trial.number}


def resume_ax(root: Path, frame):
    client = ax_from_frame(frame)
    ((index, parameters),) = client.get_next_trials(max_trials=1).items()
    path = root / "ax.json"
    client.save_to_json_file(str(path))
    resumed = Client.load_from_json_file(str(path))
    score = external_result(root, index, parameters)
    resumed.complete_trial(index, raw_data={"score": score})
    ((next_index, _),) = resumed.get_next_trials(max_trials=1).items()
    assert next_index > index
    return {"pending_id": index, "completed_score": score, "next_id": next_index}


def resume_baybe(root: Path, frame):
    campaign = baybe_from_frame(frame)
    path = root / "campaign.json"
    path.write_text(campaign.to_json())
    restored = Campaign.from_json(path.read_text())
    before = len(restored.measurements)
    recommendation = restored.recommend(batch_size=1)
    candidate = torch.as_tensor(recommendation[["x"]].to_numpy(), dtype=torch.double)
    restored.add_measurements(recommendation.assign(score=objective(candidate).item()))
    assert len(restored.measurements) == before + 1
    return {"restored_observations": before, "complete_observations": before + 1}
