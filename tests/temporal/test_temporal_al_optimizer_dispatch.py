import pytest
import torch

from robotorchan.acquisition.temporal.information import TemporalConditionalVarianceReduction
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.dynamic import optimize_acqf_at_time


@pytest.mark.parametrize(
    "optimizer,options",
    [
        ("botorch", {"num_restarts": 2, "options": {"maxiter": 5}}),
        ("torch_adam", {"num_restarts": 2, "options": {"maxiter": 5}}),
        ("torch_adamw", {"num_restarts": 2, "options": {"maxiter": 5}}),
        ("torch_sgd", {"num_restarts": 2, "options": {"maxiter": 5}}),
        ("ga", {"optimizer_options": {"population_size": 12, "generations": 2}}),
        ("pso", {"optimizer_options": {"swarm_size": 12, "iterations": 2}}),
        (
            "hybrid",
            {
                "optimizer_options": {
                    "global_optimizer": "pso",
                    "global_options": {"swarm_size": 12, "iterations": 2},
                    "local_options": {"maxiter": 5},
                }
            },
        ),
    ],
)
@pytest.mark.parametrize("q", [1, 2])
def test_temporal_al_optimizer_dispatch(optimizer, options, q):
    torch.manual_seed(42)
    X = torch.tensor([[0.0, 0.1], [0.2, 0.5], [0.4, 0.9]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.8, 0.2], [0.9, 0.7]])
    acquisition = TemporalConditionalVarianceReduction(
        model, reference, observation_variance=0.01, X_pending=X.new_tensor([[0.5, 0.2]])
    )
    candidate, value = optimize_acqf_at_time(
        acquisition,
        X.new_tensor([[0, 0], [1, 1]]),
        decision_time=0.4,
        target_time=0.6,
        q=q,
        optimizer=optimizer,
        raw_samples=16,
        **options,
    )
    assert candidate.shape == (q, 2)
    torch.testing.assert_close(candidate[:, 0], X.new_full((q,), 0.6))
    assert ((candidate[:, 1] >= 0) & (candidate[:, 1] <= 1)).all()
    assert torch.isfinite(value).all()
    with torch.no_grad():
        torch.testing.assert_close(value.reshape(()), acquisition(candidate).reshape(()))


def test_continuous_cmaes_rejects_fixed_time():
    X = torch.tensor([[0.0, 0.1], [0.2, 0.5], [0.4, 0.9]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    acquisition = TemporalConditionalVarianceReduction(model, X, observation_variance=0.01)
    with pytest.raises(NotImplementedError, match="fixed_features"):
        optimize_acqf_at_time(
            acquisition,
            X.new_tensor([[0, 0], [1, 1]]),
            decision_time=0.4,
            target_time=0.6,
            optimizer="cmaes",
        )
