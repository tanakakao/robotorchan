import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.monte_carlo import qUpperConfidenceBound
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf, optimize_acqf_mixed
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning,
)
from gpytorch.kernels import RBFKernel
from linear_operator.operators import KroneckerProductLinearOperator, ToeplitzLinearOperator

from robotorchan.models.standard.single_task import MixedSingleTaskGP
from robotorchan.models.temporal import (
    StateSpaceMaternGP,
    make_temporal_local_gp,
    make_temporal_multioutput_svgp,
    make_temporal_ski_gp,
    make_temporal_svgp,
    temporal_inducing_indices,
    temporal_local_indices,
)
from robotorchan.temporal.kalman import kalman_filter


def test_ski_joint_posterior():
    x = torch.linspace(0, 1, 16, dtype=torch.double).unsqueeze(-1)
    model = make_temporal_ski_gp(x, x.sin(), grid_size=32, grid_bounds=(-0.2, 1.2))
    model.eval()
    query = torch.tensor([[0.4], [0.7]], dtype=x.dtype, requires_grad=True)
    posterior = model.posterior(query)
    assert posterior.mean.shape == (2, 1)
    assert torch.isfinite(posterior.variance).all()
    assert posterior.rsample(torch.Size([3])).shape == (3, 2, 1)
    posterior.mean.sum().backward()
    assert torch.isfinite(query.grad).all()


def test_local_cutoff():
    x = torch.tensor([[4.0], [1.0], [3.0], [2.0]])
    assert temporal_local_indices(x, center=4, size=2, cutoff=3).tolist() == [2, 3]
    with pytest.raises(ValueError):
        temporal_local_indices(x, center=4, size=2, cutoff=0)


def test_temporal_inducing_rows():
    x = torch.tensor([[4.0, 0.0], [1.0, 1.0], [3.0, 0.0], [2.0, 1.0]])
    assert temporal_inducing_indices(x, num_inducing=2).tolist() == [1, 0]
    with pytest.raises(ValueError):
        temporal_inducing_indices(x, num_inducing=5)


def test_temporal_svgp_minibatch_and_acquisition():
    torch.manual_seed(42)
    x = torch.linspace(0, 1, 24, dtype=torch.double).unsqueeze(-1)
    model = make_temporal_svgp(x, x.sin(), num_inducing=6)
    model.fit(epochs=3, batch_size=8)
    query = torch.tensor([[[0.4], [0.7]]], dtype=x.dtype, requires_grad=True)
    posterior = model.posterior(query)
    assert posterior.mean.shape == (1, 2, 1)
    assert torch.isfinite(posterior.variance).all()
    acquisition = qUpperConfidenceBound(model, beta=0.2)
    value = acquisition(query)
    assert torch.isfinite(value).all()
    value.sum().backward()
    assert torch.isfinite(query.grad).all()


def test_regular_grid_toeplitz_matches_dense():
    x = torch.linspace(0, 1, 16, dtype=torch.double).unsqueeze(-1)
    kernel = RBFKernel().double()
    first_column = kernel(x, x[:1]).to_dense().squeeze(-1)
    structured = ToeplitzLinearOperator(first_column)
    rhs = torch.arange(16, dtype=x.dtype).unsqueeze(-1)
    torch.testing.assert_close(structured.to_dense(), kernel(x).to_dense())
    torch.testing.assert_close(structured.matmul(rhs), kernel(x).to_dense() @ rhs)


def test_kronecker_grid_matmul_matches_dense():
    t = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    s = torch.linspace(0, 1, 3, dtype=torch.double).unsqueeze(-1)
    kt = RBFKernel().double()(t).to_dense()
    ks = RBFKernel().double()(s).to_dense()
    structured = KroneckerProductLinearOperator(kt, ks)
    rhs = torch.arange(24, dtype=t.dtype).unsqueeze(-1)
    torch.testing.assert_close(structured.matmul(rhs), torch.kron(kt, ks) @ rhs)


def test_mixed_temporal_svgp():
    torch.manual_seed(42)
    t = torch.linspace(0, 1, 12, dtype=torch.double)
    x = torch.stack((t, torch.arange(12, dtype=t.dtype) % 2), dim=-1)
    y = (t.sin() + x[:, 1]).unsqueeze(-1)
    with pytest.raises(ValueError, match="fixed"):
        make_temporal_svgp(x, y, num_inducing=4, cat_dims=[1], learn_inducing_points=True)
    model = make_temporal_svgp(x, y, num_inducing=4, cat_dims=[1])
    inducing = model.model.variational_strategy.inducing_points
    assert not inducing.requires_grad
    initial = inducing.detach().clone()
    model.fit(epochs=2, batch_size=6)
    torch.testing.assert_close(inducing, initial)
    posterior = model.posterior(x[:2])
    assert posterior.mean.shape == (2, 1)
    assert torch.isfinite(posterior.variance).all()


def test_temporal_multioutput_svgp():
    torch.manual_seed(42)
    x = torch.linspace(0, 1, 12, dtype=torch.double).unsqueeze(-1)
    y = torch.cat((x.sin(), x.cos()), dim=-1)
    model = make_temporal_multioutput_svgp(x, y, num_inducing=4)
    for member in model.models:
        member.fit(epochs=2, batch_size=6)
    posterior = model.posterior(x[:3])
    assert posterior.mean.shape == (3, 2)
    assert torch.isfinite(posterior.variance).all()
    assert posterior.rsample(torch.Size([4])).shape == (4, 3, 2)


def test_temporal_local_gp_aligned_data():
    x = torch.linspace(0, 1, 12, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    noise = torch.full_like(y, 0.01)
    model = make_temporal_local_gp(x, y, center=0.8, size=4, cutoff=0.8, train_Yvar=noise)
    indices = temporal_local_indices(x, center=0.8, size=4, cutoff=0.8)
    torch.testing.assert_close(model.raw_train_X, x[indices])
    torch.testing.assert_close(model.raw_train_Y, y[indices])
    model.eval()
    query = x[-2:].unsqueeze(0).clone().requires_grad_()
    value = qUpperConfidenceBound(model, beta=0.2)(query)
    assert torch.isfinite(value).all()
    value.sum().backward()
    assert torch.isfinite(query.grad).all()


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_terminal_filter_matches_full_history(nu):
    x = torch.linspace(0, 1, 12, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    y[4] = float("nan")
    model = StateSpaceMaternGP(x, y, nu=nu)
    full = model.filter()
    terminal = kalman_filter(
        model.state_space(),
        x[:, 0],
        y[:, 0] - model.mean_constant,
        model.noise_variance,
        retain_history=False,
    )
    assert terminal.filtered_mean.shape[0] == 1
    torch.testing.assert_close(terminal.filtered_mean, full.filtered_mean[-1:])
    torch.testing.assert_close(terminal.filtered_covariance, full.filtered_covariance[-1:])
    torch.testing.assert_close(terminal.log_likelihood, full.log_likelihood)
    query = torch.tensor([[[1.1], [1.2]]], dtype=x.dtype, requires_grad=True)
    posterior = model.posterior(query)
    assert posterior.mean.shape == (1, 2, 1)
    posterior.mean.sum().backward()
    assert torch.isfinite(query.grad).all()


def test_prepared_future_prediction_and_invalidation():
    x = torch.linspace(0, 1, 12, dtype=torch.double).unsqueeze(-1)
    model = StateSpaceMaternGP(x, x.sin())
    model.eval()
    query = torch.tensor([[[1.1], [1.2]]], dtype=x.dtype, requires_grad=True)
    with pytest.raises(RuntimeError, match="frozen"):
        model.prepare_future_prediction()
    model.requires_grad_(False)
    reference = model.posterior(query)
    model.prepare_future_prediction()
    cached = model.posterior(query)
    torch.testing.assert_close(cached.mean, reference.mean)
    torch.testing.assert_close(cached.mvn.covariance_matrix, reference.mvn.covariance_matrix)
    cached.mean.sum().backward()
    assert torch.isfinite(query.grad).all()
    with torch.no_grad():
        model.mean_constant.add_(0.5)
    changed = model.posterior(query)
    model.clear_future_prediction()
    torch.testing.assert_close(changed.mean, model.posterior(query).mean)
    model.prepare_future_prediction()
    model.train()
    model.requires_grad_(True)
    model.eval()
    with pytest.raises(RuntimeError, match="frozen"):
        model.prepare_future_prediction()


class JointTemporalEntropy(AcquisitionFunction):
    """Test-only Gaussian joint entropy objective (up to additive constants)."""

    X_pending = None

    def forward(self, X):
        if self.X_pending is not None:
            pending = self.X_pending.expand(*X.shape[:-2], *self.X_pending.shape[-2:])
            X = torch.cat((X, pending), dim=-2)
        covariance = self.model.posterior(X).mvn.covariance_matrix
        eye = torch.eye(X.shape[-2], dtype=X.dtype, device=X.device)
        return 0.5 * torch.linalg.slogdet(covariance + 1e-6 * eye).logabsdet


@pytest.mark.parametrize("kind", ["ski", "svgp", "local", "state_space"])
@pytest.mark.parametrize("task", ["bo", "al"])
def test_scalable_temporal_candidate_proposal(kind, task):
    torch.manual_seed(42)
    x = torch.linspace(0, 0.7, 12, dtype=torch.double).unsqueeze(-1)
    y = (5 * x).sin()
    if kind == "ski":
        model = make_temporal_ski_gp(x, y, grid_size=32, grid_bounds=(-0.2, 1.2))
    elif kind == "svgp":
        model = make_temporal_svgp(x, y, num_inducing=5)
        model.fit(epochs=3, batch_size=6)
    elif kind == "local":
        model = make_temporal_local_gp(x, y, center=0.7, size=8, cutoff=0.7)
    else:
        model = StateSpaceMaternGP(x, y)
    model.eval()
    model.requires_grad_(False)
    if kind == "state_space":
        model.prepare_future_prediction()
    bounds = x.new_tensor([[0.75], [1.0]])
    if task == "bo":
        acquisition = qUpperConfidenceBound(
            model, beta=0.2, sampler=SobolQMCNormalSampler(torch.Size([32]))
        )
    else:
        # Gaussian entropy of a joint latent batch, without fantasy conditioning.
        acquisition = JointTemporalEntropy(model)
    candidates, value = optimize_acqf(
        acquisition, bounds, q=2, num_restarts=2, raw_samples=8, options={"maxiter": 5}
    )
    assert candidates.shape == (2, 1)
    assert ((candidates >= bounds[0]) & (candidates <= bounds[1])).all()
    assert torch.isfinite(value).all()


@pytest.mark.parametrize("task", ["bo", "al"])
def test_mixed_temporal_svgp_candidate_proposal(task):
    torch.manual_seed(42)
    t = torch.linspace(0, 0.7, 16, dtype=torch.double)
    x = torch.stack((t, torch.arange(16, dtype=t.dtype) % 2), dim=-1)
    y = ((5 * t).sin() + 0.2 * x[:, 1]).unsqueeze(-1)
    model = make_temporal_svgp(x, y, num_inducing=6, cat_dims=[1], learn_inducing_points=False)
    model.fit(epochs=3, batch_size=8)
    model.requires_grad_(False)
    if task == "bo":
        acquisition = qUpperConfidenceBound(
            model, beta=0.2, sampler=SobolQMCNormalSampler(torch.Size([32]))
        )
    else:
        acquisition = JointTemporalEntropy(model)
    bounds = x.new_tensor([[0.75, 0.0], [1.0, 1.0]])
    candidates, value = optimize_acqf_mixed(
        acquisition,
        bounds,
        q=2,
        num_restarts=2,
        raw_samples=8,
        fixed_features_list=[{1: 0.0}, {1: 1.0}],
        options={"maxiter": 5},
    )
    assert candidates.shape == (2, 2)
    assert ((candidates >= bounds[0]) & (candidates <= bounds[1])).all()
    assert torch.equal(candidates[:, 1], candidates[:, 1].round())
    assert torch.isfinite(value).all()


def test_multioutput_temporal_svgp_hypervolume_candidate():
    torch.manual_seed(42)
    x = torch.linspace(0, 0.7, 12, dtype=torch.double).unsqueeze(-1)
    y = torch.cat(((5 * x).sin(), (5 * x).cos()), dim=-1)
    model = make_temporal_multioutput_svgp(x, y, num_inducing=5)
    for member in model.models:
        member.fit(epochs=3, batch_size=6)
    model.requires_grad_(False)
    ref = y.min(dim=0).values - 0.1
    partitioning = FastNondominatedPartitioning(ref_point=ref, Y=y)
    acquisition = qLogExpectedHypervolumeImprovement(
        model=model,
        ref_point=ref.tolist(),
        partitioning=partitioning,
    )
    bounds = x.new_tensor([[0.75], [1.0]])
    candidates, value = optimize_acqf(
        acquisition, bounds, q=2, num_restarts=2, raw_samples=8, options={"maxiter": 5}
    )
    assert candidates.shape == (2, 1)
    assert ((candidates >= bounds[0]) & (candidates <= bounds[1])).all()
    assert torch.isfinite(value).all()


def test_temporal_multioutput_svgp_mixed_defaults_to_fixed_rows():
    x = torch.tensor([[0.0, 0], [0.2, 1], [0.4, 0], [0.6, 1]], dtype=torch.double)
    y = x.clone()
    model = make_temporal_multioutput_svgp(x, y, num_inducing=3, cat_dims=[1])
    for member in model.models:
        inducing = member.model.variational_strategy.inducing_points
        assert not inducing.requires_grad
        torch.testing.assert_close(inducing, x[temporal_inducing_indices(x, num_inducing=3)])
    assert model.posterior(x[:2]).mean.shape == (2, 2)


def test_temporal_local_gp_mixed_matches_direct_native_model():
    x = torch.tensor([[0.0, 0], [0.2, 1], [0.4, 0], [0.6, 1]], dtype=torch.double)
    y = x[:, :1] + x[:, 1:]
    variance = torch.full_like(y, 0.02)
    model = make_temporal_local_gp(
        x, y, center=0.5, size=2, cutoff=0.5, cat_dims=[1], train_Yvar=variance
    )
    direct = MixedSingleTaskGP(x[1:3], y[1:3], cat_dims=[1], train_Yvar=variance[1:3])
    assert isinstance(model, MixedSingleTaskGP)
    torch.testing.assert_close(model.raw_train_X, x[1:3])
    torch.testing.assert_close(model.raw_train_Yvar, variance[1:3])
    model.eval()
    direct.eval()
    torch.testing.assert_close(model.posterior(x[:2]).mean, direct.posterior(x[:2]).mean)
