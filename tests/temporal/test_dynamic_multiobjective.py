import pytest
import torch
from gpytorch.kernels import RBFKernel

from robotorchan.acquisition.temporal_multiobjective import make_temporal_logehvi
from robotorchan.models.temporal.multiobjective import (
    make_dynamic_model_list,
    temporal_reference_outcomes,
)
from robotorchan.optim.temporal_active import run_temporal_al


@pytest.mark.parametrize("q", [1, 2])
def test_dynamic_constrained_multiobjective_loop(q):
    X = torch.tensor([[0.0, 0.1], [0.1, 0.5], [0.2, 0.9]], dtype=torch.double)

    def evaluate(z):
        t, u = z.unbind(-1)
        return torch.stack((1 - (u - t).square(), 1 - (u - 0.8).square(), u - 0.7), -1)

    Y = evaluate(X)
    bounds = X.new_tensor([[0, 0], [1, 1]])
    counts = []

    def fit_model(x, y, clock):
        counts.append(len(x))
        model = make_dynamic_model_list(
            x, y, decision_time=clock, train_Yvar=torch.full_like(y, 0.01)
        )
        for member in model.models:
            member.fit(optimizer_kwargs={"options": {"maxiter": 2}})
        return model.eval()

    def acquisition(model, clock, target, pending):
        assert len(pending) == (q if 0.4 < clock < 0.7 else 0)
        reference_X = X.new_tensor([[target, 0.1], [target, 0.4], [target, 0.6]])
        return make_temporal_logehvi(
            model,
            reference_X,
            X.new_tensor([-1.0, -1.0]),
            target_time=target,
            objective_indices=[0, 1],
            constraint_indices=[2],
            mc_samples=16,
            seed=1,
        )

    result = run_temporal_al(
        X,
        Y,
        bounds,
        decision_times=X.new_tensor([0.3, 0.5, 0.8]),
        target_times=X.new_tensor([0.4, 0.6, 0.9]),
        available_times=X.new_tensor([0.7, 0.75, 1.0]),
        initial_available_times=X[:, 0],
        fit_model=fit_model,
        make_acquisition=acquisition,
        evaluate=evaluate,
        q=q,
        num_candidates=16,
    )
    assert counts == [3, 3, 3 + 2 * q]
    assert result.outcomes.shape == (3, q, 3)
    torch.testing.assert_close(
        result.candidates[..., 0], result.target_times[:, None].expand(-1, q)
    )
    assert torch.isfinite(result.acquisition_values).all()


def test_dynamic_model_list_excludes_unavailable_outcomes():
    X = torch.tensor([[0.0, 0.1], [0.2, 0.4], [0.3, 0.8]], dtype=torch.double)
    Y = X.new_tensor([[1, 2], [2, 3], [100, -100]])
    arrivals = X.new_tensor([0.0, 0.2, 0.7])
    options = dict(decision_time=0.4, available_times=arrivals)
    a = make_dynamic_model_list(X, Y, **options).eval()
    Y[-1] = X.new_tensor([-500, 500])
    b = make_dynamic_model_list(X, Y, **options).eval()
    reference = X.new_tensor([[0.5, 0.2], [0.5, 0.8]])
    torch.testing.assert_close(
        temporal_reference_outcomes(a, reference), temporal_reference_outcomes(b, reference)
    )
    assert a.posterior(reference).rsample(torch.Size([4])).shape == (4, 2, 2)
    with pytest.raises(ValueError, match="at least two"):
        make_dynamic_model_list(X, Y[:, :1], **options)


def test_reference_time_mismatch_rejected():
    X = torch.tensor([[0.0, 0.1], [0.2, 0.4]], dtype=torch.double)
    model = make_dynamic_model_list(X, X.clone(), decision_time=0.2).eval()
    with pytest.raises(ValueError, match="target time"):
        make_temporal_logehvi(
            model,
            X,
            X.new_tensor([-1, -1]),
            target_time=0.5,
            objective_indices=[0, 1],
        )


def test_dynamic_model_list_owns_independent_covariance_modules():
    X = torch.tensor([[0.0, 0.1], [0.1, 0.5], [0.2, 0.9]], dtype=torch.double)
    Y = X.clone()
    kernel = RBFKernel(ard_num_dims=2).to(X)
    model = make_dynamic_model_list(X, Y, decision_time=0.3, covar_module=kernel)
    first, second = model.models
    assert first.covar_module is not kernel
    assert second.covar_module is not kernel
    assert first.covar_module is not second.covar_module
    first.covar_module.lengthscale = 0.3
    torch.testing.assert_close(second.covar_module.lengthscale, kernel.lengthscale)
