import pytest
import torch
from botorch.acquisition.analytic import UpperConfidenceBound
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.monte_carlo import qUpperConfidenceBound
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import MaternKernel, ScaleKernel

from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.temporal.dynamic_history import select_dynamic_history
from robotorchan.temporal.dynamic_metrics import dynamic_regret
from robotorchan.temporal.kernels import make_temporal_kernel


@pytest.mark.parametrize("method", ["ucb", "q_ucb", "q_logei"])
@pytest.mark.parametrize("mixed", [False, True])
def test_fixed_future_time(method, mixed):
    torch.manual_seed(14)
    t = torch.linspace(0, 0.6, 10, dtype=torch.double)
    X = torch.stack((t, torch.rand_like(t)), -1)
    if mixed:
        X = torch.cat((X, (torch.arange(len(t)) % 2).to(t)[:, None]), -1)
    Y = -(X[:, 1:2] - X[:, :1]).square()
    if mixed:
        model = MixedSingleTaskGP(X, Y, cat_dims=[2])
    else:
        spatial = MaternKernel(nu=2.5, active_dims=(1,))
        temporal = make_temporal_kernel("exponential", time_dim=0)
        model = SingleTaskGP(X, Y, covar_module=ScaleKernel(spatial * temporal).to(X))
    model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    model.eval()
    sampler = SobolQMCNormalSampler(torch.Size([16]), seed=14)
    if method == "ucb":
        acq = UpperConfidenceBound(model, beta=2.0)
    elif method == "q_ucb":
        acq = qUpperConfidenceBound(model, beta=2.0, sampler=sampler)
    else:
        acq = qLogExpectedImprovement(model, best_f=Y.max(), sampler=sampler)
    q = 1 if method == "ucb" else 2
    bounds = X.new_tensor([[0, 0, 0], [1, 1, 1]] if mixed else [[0, 0], [1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={2: (0.0, 1.0)}) if mixed else None
    candidate, value = optimize_acqf_at_time(
        acq,
        bounds,
        decision_time=0.6,
        target_time=0.8,
        q=q,
        optimizer="sobol",
        variable_space=space,
        raw_samples=32,
        seed=14,
    )
    assert candidate.shape == (q, X.shape[-1])
    torch.testing.assert_close(candidate[:, 0], X.new_full((q,), 0.8))
    assert torch.isfinite(value).all()
    assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()
    if mixed:
        assert (candidate[:, 2] == candidate[:, 2].round()).all()


def test_fixed_time_context_and_past_rejection():
    X = torch.rand(8, 3, dtype=torch.double)
    model = SingleTaskGP(X, X[:, :1]).eval()
    acq = UpperConfidenceBound(model, beta=2)
    bounds = X.new_tensor([[0, 0, 0], [1, 1, 1]])
    candidate, _ = optimize_acqf_at_time(
        acq,
        bounds,
        time_dim=-1,
        decision_time=0.4,
        target_time=0.8,
        context_indices=(0,),
        context=X.new_tensor([0.3]),
        optimizer="sobol",
        raw_samples=16,
    )
    torch.testing.assert_close(candidate[:, [0, 2]], X.new_tensor([[0.3, 0.8]]))
    with pytest.raises(ValueError, match="Target time"):
        optimize_acqf_at_time(acq, bounds, decision_time=0.8, target_time=0.4)


def test_history_resolved_before_window_and_restart():
    t = torch.tensor([3.0, 0.0, 1.0, 2.0, 4.0], dtype=torch.double)
    available = t.new_tensor([5, 0, 1, 2, 4])
    result = select_dynamic_history(
        t,
        decision_time=3,
        available_times=available,
        restart_time=1,
        max_count=2,
        half_life=1,
    )
    assert result.indices.tolist() == [2, 3]
    torch.testing.assert_close(result.weights, t.new_tensor([0.25, 0.5]))
    with pytest.raises(ValueError, match="No available"):
        select_dynamic_history(t, decision_time=3, available_times=available, max_age=0)


def test_dynamic_regret_direction_and_oracle():
    y = torch.tensor([1.0, 2.0, 1.0], dtype=torch.double)
    oracle = y.new_tensor([2, 2, 4])
    result = dynamic_regret(y, oracle)
    torch.testing.assert_close(result.instantaneous, y.new_tensor([1, 0, 3]))
    torch.testing.assert_close(result.cumulative, y.new_tensor([1, 1, 4]))
    torch.testing.assert_close(
        dynamic_regret(-y, -oracle, maximize=False).cumulative, result.cumulative
    )
    with pytest.raises(ValueError, match="Oracle"):
        dynamic_regret(oracle, y)
