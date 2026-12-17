"""Nonanticipative forecast context integration for temporal active learning."""

import pytest
import torch
from botorch.models import SingleTaskGP

from robotorchan.acquisition.temporal.classification import (
    TemporalClassificationInformationGain,
    make_temporal_classification_acquisition,
)
from robotorchan.acquisition.temporal.cost import TemporalCostAwareAcquisition
from robotorchan.acquisition.temporal.information import TemporalConditionalVarianceReduction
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


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("finite", [False, True])
def test_forecast_al_hides_future_pending_context(q, finite):
    x = torch.tensor([[0.0, 0.1, 0.0], [0.1, 0.8, 1.0], [0.2, 0.5, 0.0]], dtype=torch.double)
    y = x[:, 1:2] + x[:, 2:3]
    bounds = x.new_tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    space = MixedVariableSpace(bounds, categorical_values={2: (0.0, 1.0)})
    reference = x.new_tensor([[0.9, 0.2, 0.0], [0.9, 0.8, 1.0]])
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1, 2]), x.new_tensor([1.0, -0.2]), 0.0),),
    )

    def run(realized):
        seen = []

        def make_acquisition(model, now, target, pending):
            seen.append(pending.clone())
            utility = TemporalConditionalVarianceReduction(
                model, reference, observation_variance=0.05, X_pending=pending
            )
            return TemporalCostAwareAcquisition(utility, cost=lambda z: 1 + z[..., 2])

        result = run_temporal_al(
            x,
            y,
            bounds,
            decision_times=x.new_tensor([0.3, 0.4, 0.65]),
            target_times=x.new_tensor([0.5, 0.6, 0.7]),
            available_times=x.new_tensor([0.8, 0.85, 0.9]),
            initial_available_times=x[:, 0],
            fit_model=lambda a, b, now: SingleTaskGP(a, b),
            make_acquisition=make_acquisition,
            evaluate=lambda z: z[:, 1:2] + z[:, 2:3],
            context_indices=(2,),
            contexts=x.new_tensor([[realized], [1.0], [0.0]]),
            forecast_scenarios=x.new_tensor([[[0.0], [1.0]]] * 3),
            forecast_weights=x.new_tensor([[0.3, 0.7]] * 3),
            variable_space=space,
            constraints=constraints,
            q=q,
            discrete_designs=x.new_tensor([[0.0], [0.25], [0.5], [0.75], [1.0]])
            if finite
            else None,
            num_candidates=32,
            seed=13,
        )
        return result, seen

    low, low_pending = run(0.0)
    high, high_pending = run(1.0)
    torch.testing.assert_close(low.candidates[:2, :, :2], high.candidates[:2, :, :2])
    torch.testing.assert_close(low.acquisition_values[:2], high.acquisition_values[:2])
    torch.testing.assert_close(low.training_counts, torch.tensor([3, 3, 3]))
    assert [len(p) for p in low_pending] == [0, 0, 2 * q]
    assert torch.all(low_pending[2][:q, 2] == 0.0)
    assert torch.all(high_pending[2][:q, 2] == 1.0)
    assert torch.all(low.candidates[..., 1] >= 0.2 - 1e-6)
    with pytest.raises(ValueError, match="categorical values"):
        run(0.5)


@pytest.mark.parametrize(
    "classifier,classes",
    [
        (BinarySingleTaskGPClassifier, 2),
        (MulticlassSingleTaskGPClassifier, 3),
        (OrdinalSingleTaskGPClassifier, 3),
    ],
)
@pytest.mark.parametrize("method", ["entropy", "epig"])
@pytest.mark.parametrize("search", ["continuous", "finite", "mixed"])
def test_forecast_classification_al(classifier, classes, method, search):
    x = torch.tensor(
        [
            [0.0, 0.1, 0.0],
            [0.05, 0.5, 1.0],
            [0.1, 0.9, 0.0],
            [0.15, 0.2, 1.0],
            [0.2, 0.6, 0.0],
            [0.25, 0.8, 1.0],
        ],
        dtype=torch.double,
    )
    bounds = x.new_tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    space = MixedVariableSpace(bounds, categorical_values={2: (0.0, 1.0)})
    reference = x.new_tensor([[0.9, 0.2, 0.0], [0.9, 0.8, 1.0]])

    if search == "mixed":
        extra = x.new_tensor([[0, 0], [1, 1], [2, 0], [0, 1], [1, 0], [2, 1]])
        x = torch.cat((x, extra), dim=1)
        bounds = torch.cat((bounds, x.new_tensor([[0, 0], [2, 1]])), dim=1)
        space = MixedVariableSpace(
            bounds, integer_dims=(3,), categorical_values={2: (0, 1), 4: (0, 1)}
        )
        reference = torch.cat((reference, x.new_tensor([[0, 0], [2, 1]])), dim=1)

    def evaluate(z):
        score = 0.8 * z[:, 1:2] + 0.2 * z[:, 2:3]
        labels = (score * classes).long().clamp(0, classes - 1)
        return labels.to(z) if classes == 2 else labels

    y = evaluate(x)
    seen = []

    def fit_model(a, b, now):
        kwargs = {} if classes == 2 else {"num_classes": classes}
        model = classifier(a, b, inducing_points=a[::2].clone(), **kwargs)
        model.fit(epochs=2)
        return model

    def make_acquisition(model, now, target, pending):
        seen.append(pending.clone())
        if method == "epig":
            return TemporalClassificationInformationGain(
                model, reference, num_samples=16, X_pending=pending
            )
        return make_temporal_classification_acquisition(model, method=method, q=2)

    def run(realized):
        seen.clear()
        torch.manual_seed(41)
        result = run_temporal_al(
            x,
            y,
            bounds,
            decision_times=x.new_tensor([0.3, 0.4, 0.65]),
            target_times=x.new_tensor([0.5, 0.7, 0.75]),
            available_times=x.new_tensor([0.8, 0.85, 0.9]),
            initial_available_times=x[:, 0],
            fit_model=fit_model,
            make_acquisition=make_acquisition,
            evaluate=evaluate,
            context_indices=(2,),
            contexts=x.new_tensor([[realized], [1.0], [0.0]]),
            forecast_scenarios=x.new_tensor([[[0.0], [1.0]]] * 3),
            forecast_weights=x.new_tensor([[0.3, 0.7]] * 3),
            variable_space=space,
            q=2,
            discrete_designs=x.new_tensor([[0.0], [0.5], [1.0]]) if search == "finite" else None,
            num_candidates=8,
            seed=17,
        )
        return result, tuple(seen)

    low, pending_low = run(0.0)
    high, pending_high = run(1.0)
    torch.testing.assert_close(low.candidates[:2, :, :2], high.candidates[:2, :, :2])
    torch.testing.assert_close(low.acquisition_values[:2], high.acquisition_values[:2])
    torch.testing.assert_close(low.training_counts, torch.tensor([6, 6, 6]))
    # At the third decision only the first batch has been evaluated.
    # Three-class EPIG therefore enumerates 3 ** (2 + 2) = 81 states.
    assert [len(p) for p in pending_low] == [0, 0, 2]
    assert [len(p) for p in pending_high] == [0, 0, 2]
    assert torch.all(pending_low[2][:2, 2] == 0.0)
    assert torch.all(pending_high[2][:2, 2] == 1.0)
    assert low.outcomes.dtype == y.dtype
    assert low.outcomes.shape == (3, 2, 1)
    assert torch.isfinite(low.acquisition_values).all()
    assert torch.all(low.outcomes >= 0)
    assert torch.all(low.outcomes < classes)
    if search == "mixed":
        torch.testing.assert_close(low.candidates[:2, :, 3:], high.candidates[:2, :, 3:])
        assert torch.all(low.candidates[..., 3] == low.candidates[..., 3].round())
        assert torch.all((low.candidates[..., 4] == 0) | (low.candidates[..., 4] == 1))


@pytest.mark.parametrize("q", [1, 2])
def test_mixed_regression_al_delayed_forecast(q):
    x = torch.tensor(
        [
            [0.0, 0.1, 0, 0, 0],
            [0.1, 0.8, 1, 1, 1],
            [0.2, 0.5, 2, 0, 0],
        ],
        dtype=torch.double,
    )
    bounds = x.new_tensor([[0, 0, 0, 0, 0], [1, 1, 2, 1, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(2,), categorical_values={3: (0, 1)})
    reference = x.clone()
    reference[:, 0] = 0.95
    seen = []

    def evaluate(z):
        return z[:, 1:2] + 0.2 * z[:, 2:3] + z[:, 3:4] * z[:, 4:5]

    def fit_model(a, b, now):
        return make_dynamic_gp(a, b, decision_time=now, cat_dims=[3])

    def make_acquisition(model, now, target, pending):
        seen.append(pending.clone())
        utility = TemporalConditionalVarianceReduction(
            model, reference, observation_variance=0.05, X_pending=pending
        )
        return TemporalCostAwareAcquisition(utility, cost=lambda z: 1 + z[..., 2])

    def run(realized):
        seen.clear()
        torch.manual_seed(17)
        result = run_temporal_al(
            x,
            evaluate(x),
            bounds,
            decision_times=x.new_tensor([0.3, 0.4, 0.65, 0.9]),
            target_times=x.new_tensor([0.5, 0.6, 0.7, 0.95]),
            available_times=x.new_tensor([0.8, 0.85, 0.95, 1.0]),
            initial_available_times=x[:, 0],
            fit_model=fit_model,
            make_acquisition=make_acquisition,
            evaluate=evaluate,
            context_indices=(4,),
            contexts=x.new_tensor([[realized], [1], [0], [1]]),
            forecast_scenarios=x.new_tensor([[[0], [1]]] * 4),
            variable_space=space,
            constraints=CandidateConstraints(
                inequality_constraints=((torch.tensor([1, 4]), x.new_tensor([1, -0.2]), 0.0),)
            ),
            window_size=4,
            q=q,
            num_candidates=32,
            seed=17,
        )
        return result, tuple(seen)

    low, pending = run(0)
    high, _ = run(1)
    torch.testing.assert_close(low.candidates[:2, :, :4], high.candidates[:2, :, :4])
    torch.testing.assert_close(low.acquisition_values[:2], high.acquisition_values[:2])
    torch.testing.assert_close(low.training_counts, torch.tensor([3, 3, 3, 4]))
    assert [len(p) for p in pending] == [0, 0, 2 * q, q]
    assert torch.all(low.retained_indices[-1][-1:] >= len(x))
    assert torch.all(low.candidates[..., 2] == low.candidates[..., 2].round())
    assert torch.all((low.candidates[..., 3] == 0) | (low.candidates[..., 3] == 1))
    assert torch.all(low.candidates[..., 1] >= 0.2 - 1e-6)
    assert torch.isfinite(low.acquisition_values).all()
