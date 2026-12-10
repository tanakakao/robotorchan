"""Native factory, Study and exact GP conditioning with physical covariance."""

import torch
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import RBFKernel

from robotorchan.models import create_model
from robotorchan.physics import FiniteGroupInvariantKernel
from robotorchan.study import TrialState, create_study


def _kernel(x):
    return FiniteGroupInvariantKernel(RBFKernel(), x.new_tensor([[[1]], [[-1]]]))


def test_physics_kernel_factory_and_conditioning():
    x = torch.linspace(0.1, 0.9, 5, dtype=torch.double).unsqueeze(-1)
    model = create_model("SingleTaskGP", train_X=x, train_Y=x.square(), covar_module=_kernel(x))
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    query = x[:2]
    model.posterior(query)
    conditioned = model.condition_on_observations(X=query, Y=query.square())
    positive = conditioned.posterior(query).mean
    torch.testing.assert_close(positive, conditioned.posterior(-query).mean)
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([4]), seed=17)
    fantasy = model.fantasize(query, sampler=sampler)
    torch.testing.assert_close(fantasy.posterior(query).mean, fantasy.posterior(-query).mean)


def test_physics_kernel_native_study():
    # Rebuild the kernel at each refit rather than sharing trainable parameters.
    def builder(train_X, train_Y):
        return create_model(
            "SingleTaskGP", train_X=train_X, train_Y=train_Y, covar_module=_kernel(train_X)
        )

    study = create_study(
        search_space={"x": (-1.0, 1.0)},
        model=builder,
        acquisition="qLogExpectedImprovement",
        optimizer="sobol",
        optimizer_kwargs={"raw_samples": 16, "seed": 17},
        n_initial_trials=3,
        seed=17,
    )
    for _ in range(4):
        trial = study.ask()
        study.tell(trial, -(trial.params["x"] ** 2))
    assert len(study.trials) == 4
    assert all(trial.state is TrialState.COMPLETE for trial in study.trials)
