import pytest
import torch

from robotorchan.acquisition.temporal_classification import TemporalClassificationInformationGain
from robotorchan.models.classification.binary.standard.single_task import (
    MixedBinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MixedMulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    MixedOrdinalSingleTaskGPClassifier,
)
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_active import run_temporal_al


@pytest.mark.parametrize(
    "cls,classes",
    [
        (MixedBinarySingleTaskGPClassifier, 2),
        (MixedMulticlassSingleTaskGPClassifier, 3),
        (MixedOrdinalSingleTaskGPClassifier, 3),
    ],
)
@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("optimizer", ["random", "sobol"])
def test_mixed_classification_temporal_loop(cls, classes, q, optimizer):
    torch.manual_seed(17)
    t = torch.linspace(0, 0.2, 6, dtype=torch.double)
    X = torch.stack((t, t * 4, torch.arange(6).to(t) % 2, t + 0.1), -1)
    bounds = X.new_tensor([[0, 0, 0, 0], [1, 1, 1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={2: [0, 1]})
    constraints = CandidateConstraints(
        nonlinear_inequality_constraints=((lambda z: z[1] - 0.2, True),)
    )
    reference = X[-2:].clone()
    reference[:, 0] = 0.9
    seen = []

    def evaluate(z):
        labels = (z[:, 1:2] * classes).long().clamp_max(classes - 1)
        return labels.to(z) if classes == 2 else labels

    def fit_model(x, y, clock):
        kwargs = {} if classes == 2 else {"num_classes": classes}
        model = cls(x, y, cat_dims=[2], inducing_points=x[::2].clone(), **kwargs)
        model.fit(epochs=2)
        return model

    def acquisition(model, clock, target, pending):
        seen.append(len(pending))
        return TemporalClassificationInformationGain(
            model, reference, num_samples=8, X_pending=pending
        )

    result = run_temporal_al(
        X,
        evaluate(X),
        bounds,
        decision_times=X.new_tensor([0.3, 0.5]),
        target_times=X.new_tensor([0.4, 0.6]),
        available_times=X.new_tensor([0.7, 0.8]),
        initial_available_times=t,
        fit_model=fit_model,
        make_acquisition=acquisition,
        evaluate=evaluate,
        context_indices=(3,),
        contexts=X.new_tensor([[0.25], [0.75]]),
        variable_space=space,
        constraints=constraints,
        optimizer=optimizer,
        q=q,
        num_candidates=16,
    )
    assert seen == [0, q]
    assert result.training_counts.tolist() == [6, 6]
    expected_times = result.target_times[:, None].expand(-1, q)
    torch.testing.assert_close(result.candidates[..., 0], expected_times)
    expected_context = X.new_tensor([[0.25], [0.75]]).expand(-1, q)
    torch.testing.assert_close(result.candidates[..., 3], expected_context)
    assert (result.candidates[..., 1] >= 0.2 - 1e-6).all()
    assert ((result.candidates[..., 2] == 0) | (result.candidates[..., 2] == 1)).all()
    assert torch.isfinite(result.acquisition_values).all()
    assert (result.acquisition_values >= 0).all()
