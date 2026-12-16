import pytest
import torch
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel

from robotorchan.acquisition.dynamic import dynamic_reference_value, make_dynamic_acquisition
from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.dynamic_loop import run_dynamic_bo
from robotorchan.optim.dynamic_sampling import select_dynamic_thompson_candidates
from robotorchan.optim.trust_region.turbo import TuRBOState


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("policy", ["full", "window", "discount", "restart"])
def test_dynamic_model_retention(mixed, policy):
    t = torch.linspace(0, 1, 12, dtype=torch.double)
    X = torch.stack((t, (4 * t).sin().abs()), -1)
    if mixed:
        X = torch.cat((X, (torch.arange(len(X)) % 2).to(t)[:, None]), -1)
    Y = (X[:, :1] - X[:, 1:2]).square()
    available = t.clone()
    available[5] = 1.0
    Y[5] = torch.nan
    Y[9:] = torch.nan
    options = {
        "full": {},
        "window": {"max_count": 4},
        "discount": {"half_life": 0.2},
        "restart": {"restart_time": 0.3},
    }[policy]
    model = make_dynamic_gp(
        X,
        Y,
        decision_time=0.75,
        available_times=available,
        train_Yvar=torch.full_like(Y, 0.01),
        cat_dims=[2] if mixed else None,
        **options,
    )
    assert torch.isfinite(model.raw_train_Y).all()
    expected = torch.tensor([0, 1, 2, 3, 4, 6, 7, 8])
    if policy == "window":
        expected = expected[-4:]
    if policy == "restart":
        expected = expected[t[expected] >= 0.3]
    torch.testing.assert_close(model.raw_train_X, X[expected])
    if policy == "discount":
        noise = 0.01 * torch.exp2((0.75 - t[expected]) / 0.2)
        torch.testing.assert_close(model.raw_train_Yvar[:, 0], noise)
    model.fit(optimizer_kwargs={"options": {"maxiter": 2}})
    model.eval()
    assert torch.isfinite(model.posterior(X[-2:]).mean).all()


@pytest.mark.parametrize("method", ["ucb", "ei"])
@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("maximize", [False, True])
def test_dynamic_acquisition(method, q, maximize):
    torch.manual_seed(14)
    t = torch.linspace(0, 0.6, 10, dtype=torch.double)
    X = torch.stack((t, torch.rand_like(t)), -1)
    Y = (X[:, :1] - X[:, 1:2]).square()
    model = make_dynamic_gp(X, Y, decision_time=0.6).eval()
    reference = torch.stack((torch.full_like(t, 0.8), t), -1)
    options = {"reference_X": reference} if method == "ei" else {}
    mean = model.posterior(reference).mean
    torch.testing.assert_close(
        dynamic_reference_value(model, reference, maximize=maximize),
        (mean.max() if maximize else mean.min()).detach(),
    )
    acq = make_dynamic_acquisition(
        model,
        method=method,
        q=q,
        maximize=maximize,
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=14),
        **options,
    )
    candidate, value = optimize_acqf_at_time(
        acq,
        X.new_tensor([[0, 0], [1, 1]]),
        decision_time=0.6,
        target_time=0.8,
        q=q,
        optimizer="sobol",
        raw_samples=16,
        seed=14,
    )
    assert candidate.shape == (q, 2)
    torch.testing.assert_close(candidate[:, 0], X.new_full((q,), 0.8))
    assert torch.isfinite(value).all()


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
def test_dynamic_thompson_pool(mixed, maximize):
    torch.manual_seed(14)
    t = torch.linspace(0, 0.6, 12, dtype=torch.double)
    X = torch.stack((t, torch.rand_like(t)), -1)
    if mixed:
        X = torch.cat((X, (torch.arange(len(X)) % 2).to(t)[:, None]), -1)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.6, cat_dims=[2] if mixed else None).eval()
    pool = X.clone()
    pool[:, 0] = 0.8
    pool[:, 1] = torch.linspace(0, 1, len(pool), dtype=X.dtype)
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1]), X.new_tensor([1.0]), 0.4),)
    )
    chosen = select_dynamic_thompson_candidates(
        model,
        pool,
        decision_time=0.6,
        target_time=0.8,
        q=2,
        maximize=maximize,
        constraints=constraints,
    )
    assert chosen.shape == (2, X.shape[-1])
    assert (chosen[:, 1] >= 0.4).all()
    assert len(chosen.unique(dim=0)) == 2
    assert (chosen[:, 0] == pool[0, 0]).all()
    if mixed:
        space = MixedVariableSpace(
            X.new_tensor([[0, 0, 0], [1, 1, 1]]), categorical_values={2: (0.0, 1.0)}
        )
        assert set(chosen[:, 2].tolist()).issubset(space.categorical_values[2])
    with pytest.raises(ValueError, match="requested target time"):
        select_dynamic_thompson_candidates(model, pool, decision_time=0.6, target_time=0.9)


@pytest.mark.parametrize("method", ["ucb", "ei", "ts"])
@pytest.mark.parametrize("mixed", [False, True])
def test_dynamic_loop_trust_region_delayed_restart(method, mixed):
    t = torch.linspace(0, 0.3, 8, dtype=torch.double)
    X = torch.stack((t, t, torch.full_like(t, 0.4)), -1)
    if mixed:
        X = torch.cat((X, (torch.arange(len(t)) % 2).to(t)[:, None]), -1)
    bounds = X.new_tensor([[0, 0, 0, 0], [1, 1, 1, 1]] if mixed else [[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={3: (0.0, 1.0)}) if mixed else None
    times = X.new_tensor([0.4, 0.5, 0.6, 0.7])
    result = run_dynamic_bo(
        X,
        X[:, 1:2],
        bounds,
        times,
        times,
        lambda x: x.new_full((len(x), 1), -100.0),
        available_times=X.new_tensor([0.6, 0.6, 0.8, 0.9]),
        context_indices=(2,),
        contexts=X.new_full((4, 1), 0.4),
        variable_space=space,
        q=2,
        method=method,
        trust_region=TuRBOState(
            dim=1, batch_size=2, length=0.2, length_min=0.15, failure_tolerance=1
        ),
        fit_steps=2,
        num_candidates=16,
        seed=14,
    )
    torch.testing.assert_close(result.trust_region_lengths, X.new_full((4,), 0.2))
    assert result.trust_region_restarts.tolist() == [0, 0, 1, 1]
    assert result.training_counts.tolist() == [8, 8, 12, 12]
    torch.testing.assert_close(result.candidates[:, :, 0], times[:, None].expand(-1, 2))
    torch.testing.assert_close(result.candidates[:, :, 2], X.new_full((4, 2), 0.4))
    distance = (result.candidates[:, :, 1] - result.trust_region_centers[:, None, 1]).abs()
    assert (distance <= 0.1 + 1e-8).all()
    if mixed:
        assert (result.candidates[:, :, 3] == result.candidates[:, :, 3].round()).all()


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("discount", [False, True])
def test_dynamic_gp_custom_covariance_matches_native_composition(mixed, discount):
    X = torch.tensor(
        [[0.8, 0.1], [0.2, 0.4], [0.5, 0.8], [0.5, 0.2], [0.0, 0.3]],
        dtype=torch.double,
    )
    if mixed:
        X = torch.cat((X, X.new_tensor([[0], [1], [0], [1], [0]])), dim=-1)
    Y = X[:, 1:2].clone()
    Y[0] = torch.nan
    available = X.new_tensor([0.9, 0.2, 0.7, 0.5, 0.0])
    variance = torch.full_like(Y, 0.02)
    rows = [1, 3] if discount else [4, 1, 3]
    half_life = 0.025 if discount else None
    expected_noise = variance[rows]
    if discount:
        expected_noise = expected_noise / torch.exp2(-(0.6 - X[rows, :1]) / half_life)

    def continuous_kernel(batch_shape, ard_num_dims, active_dims):
        return RBFKernel(
            batch_shape=batch_shape, ard_num_dims=ard_num_dims, active_dims=active_dims
        )

    if mixed:
        options = {"cat_dims": [2], "cont_kernel_factory": continuous_kernel}
        direct = MixedSingleTaskGP(
            X[rows], Y[rows], train_Yvar=expected_noise, outcome_transform=None, **options
        )
    else:
        covariance = ScaleKernel(RBFKernel(ard_num_dims=2)).to(X)
        options = {"covar_module": covariance}
        direct = SingleTaskGP(
            X[rows],
            Y[rows],
            train_Yvar=expected_noise,
            covar_module=ScaleKernel(RBFKernel(ard_num_dims=2)).to(X),
            outcome_transform=None,
        )
    model = make_dynamic_gp(
        X,
        Y,
        decision_time=0.6,
        available_times=available,
        train_Yvar=variance,
        half_life=half_life,
        outcome_transform=None,
        **options,
    )
    assert type(model) is type(direct)
    torch.testing.assert_close(model.raw_train_X, X[rows])
    torch.testing.assert_close(model.raw_train_Yvar, expected_noise)
    if not mixed:
        assert model.covar_module is covariance
    model.eval()
    direct.eval()
    query = X[[1, 3]]
    torch.testing.assert_close(model.posterior(query).mean, direct.posterior(query).mean)
    torch.testing.assert_close(
        model.posterior(query).mvn.covariance_matrix,
        direct.posterior(query).mvn.covariance_matrix,
    )


def test_dynamic_gp_rejects_incompatible_covariance_options():
    X = torch.tensor([[0.0, 0.0], [0.3, 1.0]], dtype=torch.double)
    with pytest.raises(ValueError, match="cont_kernel_factory"):
        make_dynamic_gp(X, X[:, :1], decision_time=0.4, cat_dims=[1], covar_module=RBFKernel())
    with pytest.raises(ValueError, match="requires categorical dimensions"):
        make_dynamic_gp(
            X,
            X[:, :1],
            decision_time=0.4,
            cont_kernel_factory=lambda *args: RBFKernel(),
        )


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("discount", [False, True])
def test_mixed_dynamic_gp_uses_time_lengthscale_without_custom_kernel(spatial, discount):
    X = torch.tensor([[0.0, 0], [0.2, 1], [0.5, 0]], dtype=torch.double)
    if spatial:
        X = torch.cat((X, X.new_tensor([[0.1], [0.5], [0.1]])), dim=-1)
    Y = X[:, :1]
    options = {"half_life": 0.5, "train_Yvar": torch.full_like(Y, 0.02)} if discount else {}
    models = []
    for lengthscale in (0.1, 1.0):
        model = make_dynamic_gp(
            X, Y, decision_time=0.5, cat_dims=[1], time_lengthscale=lengthscale, **options
        )
        assert isinstance(model, MixedSingleTaskGP)
        temporal = [
            kernel
            for kernel in model.covar_module.modules()
            if isinstance(kernel, MaternKernel) and kernel.nu == 0.5
        ]
        assert len(temporal) == 2
        for kernel in temporal:
            torch.testing.assert_close(
                kernel.lengthscale, torch.full_like(kernel.lengthscale, lengthscale)
            )
        models.append(model.eval())
    query = X[[0, 2]]
    short, long = [model.covar_module(query).to_dense() for model in models]
    torch.testing.assert_close(short.diagonal(), long.diagonal())
    assert short[0, 1] < long[0, 1]
    assert torch.isfinite(models[0].posterior(query).mean).all()
