"""Native Study integration of an externally supplied physical prior."""

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from gpytorch.kernels import RBFKernel

from robotorchan.models import create_model
from robotorchan.physics import ExternalPhysicsEnsemble, PhysicalCovarianceKernel, PhysicsMean
from robotorchan.study import TrialState, create_study


def test_external_physics_native_study():
    def predict(x):
        baseline = -(x - 0.6).square()
        return torch.stack((baseline - 0.1 * x, baseline, baseline + 0.1 * x), dim=-3)

    external = ExternalPhysicsEnsemble(predict)

    def build(train_X, train_Y):
        return create_model(
            "SingleTaskGP",
            train_X=train_X,
            train_Y=train_Y,
            train_Yvar=torch.full_like(train_Y, 0.001),
            mean_module=PhysicsMean(external.physical_mean),
            covar_module=PhysicalCovarianceKernel(external.physical_covariance) + RBFKernel(),
            outcome_transform=None,
        )

    study = create_study(
        search_space={"x": (0.0, 1.0)},
        model=build,
        acquisition=lambda model, best_f: qLogExpectedImprovement(model, best_f=best_f),
        optimizer="sobol",
        optimizer_kwargs={"raw_samples": 16, "seed": 17},
        n_initial_trials=3,
        seed=17,
    )
    for _ in range(5):
        trial = study.ask()
        x = trial.params["x"]
        assert 0.0 <= x <= 1.0
        study.tell(trial, -((x - 0.65) ** 2))
    assert len(study.trials) == 5
    assert all(trial.state is TrialState.COMPLETE for trial in study.trials)
    assert study.best_value <= 0
