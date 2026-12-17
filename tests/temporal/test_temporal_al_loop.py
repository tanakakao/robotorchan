import pytest
import torch

from robotorchan.acquisition.temporal.classification import make_temporal_classification_acquisition
from robotorchan.acquisition.temporal.information import (
    TemporalConditionalVarianceReduction,
    TemporalIntegratedVarianceReduction,
)
from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_active import run_temporal_al


@pytest.mark.parametrize("family", ["regression", "binary", "multiclass", "ordinal"])
@pytest.mark.parametrize("q", [1, 2])
def test_delayed_temporal_al(family, q):
    t = torch.linspace(0, 0.3, 8, dtype=torch.double)
    X = torch.stack((t, torch.linspace(0, 1, len(t), dtype=t.dtype)), -1)

    def evaluate(z):
        if family == "regression":
            return z[:, 1:2].sin()
        classes = 2 if family == "binary" else 3
        labels = (z[:, 1:2] * classes).long().clamp_max(classes - 1)
        return labels.to(z) if family == "binary" else labels

    Y = evaluate(X)
    seen = []
    pending_counts = []

    def fit_model(x, y, clock):
        seen.append(len(x))
        assert (x[:, 0] <= clock).all()
        if family == "regression":
            return make_dynamic_gp(x, y, decision_time=clock)
        cls = {
            "binary": BinarySingleTaskGPClassifier,
            "multiclass": MulticlassSingleTaskGPClassifier,
            "ordinal": OrdinalSingleTaskGPClassifier,
        }[family]
        kwargs = {} if family == "binary" else {"num_classes": 3}
        model = cls(x, y, inducing_points=x[::2].clone(), **kwargs)
        model.fit(epochs=2)
        return model

    def acquisition(model, clock, target, pending):
        pending_counts.append(len(pending))
        if family == "regression":
            reference = X[-3:].clone()
            reference[:, 0] = 0.9
            return TemporalIntegratedVarianceReduction(model, reference, observation_variance=0.01)
        return make_temporal_classification_acquisition(model, method="entropy", q=q)

    result = run_temporal_al(
        X,
        Y,
        X.new_tensor([[0, 0], [1, 1]]),
        decision_times=X.new_tensor([0.4, 0.5, 0.8]),
        target_times=X.new_tensor([0.45, 0.55, 0.85]),
        available_times=X.new_tensor([0.7, 0.75, 0.95]),
        initial_available_times=t,
        fit_model=fit_model,
        make_acquisition=acquisition,
        evaluate=evaluate,
        q=q,
        num_candidates=8,
    )
    assert seen == [8, 8, 8 + 2 * q]
    assert pending_counts == [0, q, 0]
    assert result.training_counts.tolist() == seen
    assert result.candidates.shape == (3, q, 2)
    assert result.outcomes.dtype == Y.dtype
    assert torch.isfinite(result.acquisition_values).all()
    expected_times = result.target_times[:, None].expand(-1, q)
    torch.testing.assert_close(result.candidates[..., 0], expected_times)


def test_mixed_constrained_window():
    X = torch.tensor(
        [[0.0, 0.2, 0], [0.1, 0.4, 1], [0.2, 0.6, 0], [0.3, 0.8, 1]],
        dtype=torch.double,
    )
    bounds = X.new_tensor([[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={2: [0, 1]})
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1]), X.new_tensor([1]), 0.4),)
    )

    def fit_model(x, y, clock):
        return make_dynamic_gp(x, y, decision_time=clock, cat_dims=[2])

    def acquisition(model, clock, target, pending):
        return TemporalIntegratedVarianceReduction(model, X, observation_variance=0.01)

    def retain(x, y, arrivals, clock):
        assert (arrivals <= clock).all()
        return x[:, 0] >= clock - 0.5

    result = run_temporal_al(
        X,
        X[:, 1:2],
        bounds,
        decision_times=X.new_tensor([0.4, 0.6]),
        target_times=X.new_tensor([0.45, 0.65]),
        available_times=X.new_tensor([0.5, 0.7]),
        initial_available_times=X[:, 0],
        fit_model=fit_model,
        make_acquisition=acquisition,
        evaluate=lambda z: z[:, 1:2],
        q=2,
        window_size=3,
        select_training=retain,
        optimizer="sobol",
        optimizer_kwargs={"raw_samples": 32},
        variable_space=space,
        constraints=constraints,
        num_candidates=32,
    )
    assert result.training_counts.tolist() == [3, 3]
    assert result.retained_indices[0].tolist() == [1, 2, 3]
    assert result.retained_indices[1].tolist() == [3, 4, 5]
    assert (result.candidates[..., 1] >= 0.4 - 1e-6).all()
    assert ((result.candidates[..., 2] == 0) | (result.candidates[..., 2] == 1)).all()


@pytest.mark.parametrize("q", [1, 2])
def test_pending_variance_reduction(q):
    X = torch.tensor([[0.0, 0.1], [0.2, 0.5], [0.4, 0.9]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.8, 0.2], [0.9, 0.7]])
    pending = X.new_tensor([[0.6, 0.2]])
    candidate = X.new_tensor([[0.6, 0.2], [0.6, 0.7]])[:q].unsqueeze(0)
    base = TemporalIntegratedVarianceReduction(model, reference, observation_variance=0.01)
    conditional = TemporalConditionalVarianceReduction(
        model, reference, observation_variance=0.01, X_pending=pending
    )
    joint = torch.cat((pending.unsqueeze(0), candidate), dim=-2)
    expected = base(joint) - base(pending.unsqueeze(0))
    torch.testing.assert_close(conditional(candidate), expected)
    assert (conditional(candidate) <= base(candidate) + 1e-10).all()
    conditional.set_X_pending(None)
    torch.testing.assert_close(conditional(candidate), base(candidate))
