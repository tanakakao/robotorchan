"""Multi-regime and elapsed-window contracts with mixed q-batch integration."""

import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.models.standard.single_task import MixedSingleTaskGP
from robotorchan.temporal import MultiRegimeKernel, elapsed_mean_shift, make_temporal_kernel


@pytest.mark.parametrize("hard", [False, True])
def test_multi_regime_covariance(hard):
    x = torch.tensor([[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]], dtype=torch.double)
    kernel = MultiRegimeKernel(
        [make_temporal_kernel(kind) for kind in ("rbf", "matern", "periodic")],
        boundaries=[0.3, 0.7],
        width=0.05,
        hard=hard,
    ).double()
    weights = kernel.regime_weights(x)
    assert weights.shape == (6, 3)
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(x[:, 0]))
    cov = kernel(x).to_dense()
    torch.testing.assert_close(cov, cov.T)
    assert torch.linalg.eigvalsh(cov).min() >= -1e-8
    torch.testing.assert_close(kernel(x, diag=True), cov.diagonal())
    torch.testing.assert_close(kernel(x[:2], x[2:]).to_dense(), cov[:2, 2:])
    if hard:
        assert cov[0, 4] == 0
        torch.testing.assert_close(
            kernel.regime_weights(x.new_tensor([[0.3], [0.7]])),
            x.new_tensor([[0, 1, 0], [0, 0, 1]]),
        )


def test_elapsed_shift_availability_and_prefix():
    t = torch.tensor([0.0, 0.125, 0.25, 1.125, 1.25, 1.875, 2.125], dtype=torch.double)
    y = t.new_tensor([[0.0], [0.1], [0.0], [3.0], [3.1], [3.0], [3.1]])
    available = t.clone()
    available[4] = 2.0
    score = elapsed_mean_shift(t, y, duration=1.0, available_times=available)
    prefix = elapsed_mean_shift(t[:6], y[:6], duration=1.0, available_times=available[:6])
    torch.testing.assert_close(score[:6], prefix, equal_nan=True)
    # At 1.25 the delayed row is excluded, leaving only one recent observation.
    assert torch.isnan(score[4]).all()
    immediate = elapsed_mean_shift(t, y, duration=1.0)
    assert immediate[4].item() > 10
    # At 1.875 two recent observations are available even without the delayed row.
    assert score[5].item() > 10
    with pytest.raises(ValueError, match="strictly increasing"):
        elapsed_mean_shift(t.flip(0), y, duration=1.0)


def test_mixed_multi_regime_q_batch():
    torch.manual_seed(72)
    t = torch.linspace(0, 1, 10, dtype=torch.double)
    u = torch.rand_like(t)
    cat = torch.arange(len(t), dtype=t.dtype) % 2
    x = torch.stack((cat, t, u), dim=-1)
    y = (torch.sin(6 * t) + u + 0.2 * cat).unsqueeze(-1)

    def factory(batch_shape, ard_num_dims, active_dims):
        assert ard_num_dims == 2
        assert tuple(active_dims) == (1, 2)
        children = [
            make_temporal_kernel(kind, time_dim=1, batch_shape=batch_shape)
            * make_temporal_kernel("rbf", time_dim=2, batch_shape=batch_shape)
            for kind in ("rbf", "matern", "exponential")
        ]
        return MultiRegimeKernel(children, boundaries=[0.3, 0.7], time_dim=1)

    model = MixedSingleTaskGP(x, y, cat_dims=[0], cont_kernel_factory=factory)
    model.fit(optimizer_kwargs={"options": {"maxiter": 20}})
    acq = qLogExpectedImprovement(
        model, best_f=y.max(), sampler=SobolQMCNormalSampler(torch.Size([32]), seed=72)
    )
    bounds = x.new_tensor([[0, 1.0, 0], [1, 1.2, 1]])
    candidate, score = optimize_acqf(
        acq,
        bounds,
        q=2,
        num_restarts=2,
        raw_samples=16,
        fixed_features={0: 1.0, 1: 1.1},
        options={"maxiter": 20},
    )
    assert candidate.shape == (2, 3)
    torch.testing.assert_close(candidate[:, 1], x.new_full((2,), 1.1))
    torch.testing.assert_close(candidate[:, 0], x.new_ones(2))
    assert torch.isfinite(score).all()
    assert torch.isfinite(model.posterior(candidate).mean).all()
