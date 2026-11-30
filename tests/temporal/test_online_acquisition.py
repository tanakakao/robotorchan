import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.monte_carlo import qUpperConfidenceBound
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.optim import optimize_acqf, optimize_acqf_mixed
from botorch.sampling.list_sampler import ListSampler
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning,
)

from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.online import condition_temporal_gp, continue_temporal_svgp
from robotorchan.models.temporal.online_multioutput import (
    make_multioutput_streaming_gp,
    update_multioutput_streaming_gp,
)
from robotorchan.models.temporal.scalable import (
    make_temporal_multioutput_svgp,
    make_temporal_svgp,
)
from robotorchan.models.temporal.state_space import StateSpaceMaternGP
from robotorchan.models.temporal.streaming import StreamingVariationalGP
from robotorchan.models.temporal.weighted import make_temporal_weighted_gp
from robotorchan.models.temporal.weighted_variational import fit_temporal_weighted_svgp


@pytest.mark.parametrize("mixed", [False, True])
def test_updated_streaming_bo_and_al(mixed):
    torch.manual_seed(42)
    x = torch.linspace(0, 0.7, 12, dtype=torch.double).unsqueeze(-1)
    if mixed:
        x = torch.cat((x, (torch.arange(len(x)) % 2).to(x).unsqueeze(-1)), dim=-1)
    y = (5 * x[:, :1]).sin()
    base = make_temporal_svgp(
        x[:8],
        y[:8],
        num_inducing=4,
        cat_dims=[1] if mixed else None,
        learn_inducing_points=False,
    )
    base.fit(epochs=3)
    model = StreamingVariationalGP(base)
    model.append_observations(x[8:], y[8:], forgetting=0.95)
    sampler = SobolQMCNormalSampler(torch.Size([16]))
    bounds = x.new_tensor([[0.75, 0.0], [1.0, 1.0]] if mixed else [[0.75], [1.0]])
    for acq in (qUpperConfidenceBound(model, beta=0.2, sampler=sampler), qPosteriorVariance(model)):
        options = dict(q=2, num_restarts=2, raw_samples=8, options={"maxiter": 5})
        if mixed:
            candidate, value = optimize_acqf_mixed(
                acq, bounds, fixed_features_list=[{1: 0.0}, {1: 1.0}], **options
            )
            assert torch.equal(candidate[:, 1], candidate[:, 1].round())
        else:
            candidate, value = optimize_acqf(acq, bounds, **options)
        assert candidate.shape == (2, x.shape[-1])
        assert torch.isfinite(value).all()
        assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()


def test_multioutput_streaming_candidate_proposal():
    torch.manual_seed(42)
    x = torch.linspace(0, 0.7, 12, dtype=torch.double).unsqueeze(-1)
    y = torch.cat(((5 * x).sin(), (5 * x).cos()), dim=-1)
    base = make_temporal_multioutput_svgp(x[:8], y[:8], num_inducing=4)
    for member in base.models:
        member.fit(epochs=3)
    initial = make_multioutput_streaming_gp(base)
    model = update_multioutput_streaming_gp(initial, x[8:], y[8:])
    posterior = model.posterior(x[-2:])
    assert posterior.mean.shape == (2, 2)
    assert posterior.rsample(torch.Size([4])).shape == (4, 2, 2)
    ref = y.min(dim=0).values - 0.1
    partition = FastNondominatedPartitioning(ref_point=ref, Y=y)
    multi = qLogExpectedHypervolumeImprovement(
        model=model,
        ref_point=ref.tolist(),
        partitioning=partition,
    )
    constrained = qLogExpectedImprovement(
        model,
        best_f=y[y[:, 1] <= 0.5, 0].max(),
        objective=GenericMCObjective(lambda samples, X=None: samples[..., 0]),
        constraints=[lambda samples: samples[..., 1] - 0.5],
        sampler=ListSampler(
            SobolQMCNormalSampler(torch.Size([16]), seed=42),
            SobolQMCNormalSampler(torch.Size([16]), seed=43),
        ),
    )
    bounds = x.new_tensor([[0.75], [1.0]])
    for acq in (multi, constrained):
        candidate, value = optimize_acqf(
            acq, bounds, q=2, num_restarts=2, raw_samples=8, options={"maxiter": 5}
        )
        assert candidate.shape == (2, 1)
        assert torch.isfinite(value).all()
        assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()


def test_multioutput_partial_observation_update():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    y = torch.cat((x.sin(), x.cos()), dim=-1)
    base = make_temporal_multioutput_svgp(x[:5], y[:5], num_inducing=3)
    for member in base.models:
        member.fit(epochs=2)
    initial = make_multioutput_streaming_gp(base)
    partial = y[5:].clone()
    partial[:, 1] = torch.nan
    partial[0, 0] = torch.nan
    updated = update_multioutput_streaming_gp(initial, x[5:], partial, forgetting=0.8)
    eye = torch.eye(3, dtype=x.dtype)
    torch.testing.assert_close(
        updated.models[1].precision, eye + 0.8 * (initial.models[1].precision - eye)
    )
    torch.testing.assert_close(updated.models[1].natural_mean, 0.8 * initial.models[1].natural_mean)
    assert not torch.equal(updated.models[0].precision, initial.models[0].precision)
    assert torch.isfinite(updated.posterior(x[-2:]).mean).all()


@pytest.mark.parametrize("kind", ["exact", "replay", "weighted", "weighted_svgp", "state_space"])
def test_online_family_candidate_proposal(kind):
    torch.manual_seed(42)
    x = torch.linspace(0, 0.7, 12, dtype=torch.double).unsqueeze(-1)
    y = (5 * x).sin()
    if kind == "exact":
        model = SingleTaskGP(x[:8], y[:8], outcome_transform=None).eval()
        model = condition_temporal_gp(model, x[8:], y[8:])
    elif kind == "weighted":
        model = make_temporal_weighted_gp(
            x, y, torch.full_like(y, 0.02), as_of=0.7, half_life=0.2
        )
    elif kind == "state_space":
        model = StateSpaceMaternGP(x[:8], y[:8]).eval()
        model.requires_grad_(False)
        model.append_observations(x[8:], y[8:])
    else:
        base = make_temporal_svgp(x[:8], y[:8], num_inducing=4)
        base.fit(epochs=2)
        if kind == "replay":
            model = continue_temporal_svgp(base, x, y, epochs=2)
        else:
            model = fit_temporal_weighted_svgp(
                base, x, y, as_of=0.7, half_life=0.2, epochs=2
            )
    model.eval()
    model.requires_grad_(False)
    bounds = x.new_tensor([[0.75], [1.0]])
    for acq in (qUpperConfidenceBound(model, beta=0.2), qPosteriorVariance(model)):
        candidate, value = optimize_acqf(
            acq, bounds, q=2, num_restarts=2, raw_samples=8, options={"maxiter": 5}
        )
        assert candidate.shape == (2, 1)
        assert torch.isfinite(value).all()
        assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()
