import pytest
import torch

from robotorchan.models.classification import (
    BinarySingleTaskDeepGPClassifier,
    KroneckerMultiTaskBinaryGPClassifier,
    KroneckerMultiTaskMulticlassGPClassifier,
    KroneckerMultiTaskOrdinalGPClassifier,
    LabelNoiseBinarySingleTaskGPClassifier,
    LabelNoiseMulticlassGPClassifier,
    LabelNoiseOrdinalGPClassifier,
    MulticlassClassificationEnsemble,
    MulticlassSingleTaskDeepGPClassifier,
    MultiTaskBinaryGPClassifier,
    MultiTaskMulticlassGPClassifier,
    MultiTaskOrdinalGPClassifier,
    OrdinalSingleTaskDeepGPClassifier,
    PCABinarySingleTaskGPClassifier,
    PCAMulticlassGPClassifier,
    PCAOrdinalGPClassifier,
    PLSBinarySingleTaskGPClassifier,
    PLSMulticlassGPClassifier,
    PLSOrdinalGPClassifier,
    RandomForestBinaryClassifier,
    RandomForestMulticlassClassifier,
    RandomForestOrdinalClassifier,
    SaasBinarySingleTaskGPClassifier,
    SaasMulticlassGPClassifier,
    SaasOrdinalGPClassifier,
)
from robotorchan.temporal import classification_forecast, multitask_classification_forecast


@pytest.mark.parametrize("kind", ["binary", "multiclass", "ordinal"])
@pytest.mark.parametrize("family", ["deep", "pca", "pls", "saas", "noise", "forest"])
def test_temporal_classifier_family(kind, family):
    torch.manual_seed(13)
    t = torch.linspace(0, 1, 15, dtype=torch.double)
    x = torch.stack((t, t.sin(), (5 * t).cos(), t.square()), dim=-1)
    c = 2 if kind == "binary" else 3
    y = torch.arange(len(t)) % c
    families = {
        "deep": (
            BinarySingleTaskDeepGPClassifier,
            MulticlassSingleTaskDeepGPClassifier,
            OrdinalSingleTaskDeepGPClassifier,
        ),
        "pca": (PCABinarySingleTaskGPClassifier, PCAMulticlassGPClassifier, PCAOrdinalGPClassifier),
        "pls": (PLSBinarySingleTaskGPClassifier, PLSMulticlassGPClassifier, PLSOrdinalGPClassifier),
        "saas": (
            SaasBinarySingleTaskGPClassifier,
            SaasMulticlassGPClassifier,
            SaasOrdinalGPClassifier,
        ),
        "noise": (
            LabelNoiseBinarySingleTaskGPClassifier,
            LabelNoiseMulticlassGPClassifier,
            LabelNoiseOrdinalGPClassifier,
        ),
        "forest": (
            RandomForestBinaryClassifier,
            RandomForestMulticlassClassifier,
            RandomForestOrdinalClassifier,
        ),
    }
    cls = families[family][["binary", "multiclass", "ordinal"].index(kind)]
    kwargs = {"num_classes": c} if c > 2 else {}
    if family == "deep":
        kwargs.update(hidden_dims=(2,), num_inducing=4, posterior_samples=8)
    elif family in ("pca", "pls"):
        kwargs.update(n_components=2 if family == "pca" else 1)
    elif family == "noise":
        kwargs.update(flip_probability=0.1)
    elif family == "forest":
        kwargs.update(n_estimators=5, random_state=13)
    model = cls(x[:12], y[:12], **kwargs)
    if family == "forest":
        model.fit()
    else:
        model.fit(epochs=2)
    model.eval()
    with torch.no_grad():
        p = classification_forecast(model, x[12:])
        assert p.probabilities.shape == (3, c)
        torch.testing.assert_close(p.probabilities.sum(-1), t.new_ones(3))
        if family != "forest":
            r = classification_forecast(model, x[12:], num_samples=16, sample_labels=True)
            assert r.probability_samples.shape == (16, 3, c)
            assert r.label_samples.shape == (16, 3)
            torch.testing.assert_close(r.probabilities.sum(-1), t.new_ones(3))
        else:
            assert p.epistemic_variance is None
            with pytest.raises(NotImplementedError):
                classification_forecast(model, x[12:], num_samples=16)


@pytest.mark.parametrize("kind", ["binary", "multiclass", "ordinal"])
@pytest.mark.parametrize("block", [False, True])
def test_time_task_grid(kind, block):
    torch.manual_seed(13)
    t = torch.linspace(0, 1, 9, dtype=torch.double)[:, None]
    c = 2 if kind == "binary" else 3
    y = torch.stack((torch.arange(9) % c, (torch.arange(9) + 1) % c), dim=-1)
    cls = {
        "binary": (MultiTaskBinaryGPClassifier, KroneckerMultiTaskBinaryGPClassifier),
        "multiclass": (
            MultiTaskMulticlassGPClassifier,
            KroneckerMultiTaskMulticlassGPClassifier,
        ),
        "ordinal": (MultiTaskOrdinalGPClassifier, KroneckerMultiTaskOrdinalGPClassifier),
    }[kind][int(block)]
    kwargs = {"num_classes": c} if c > 2 else {}
    if block:
        model = cls(t, y, **kwargs)
        task_ids = None
    else:
        task_ids = t.new_tensor([0, 1])
        long_x = torch.cat((t[:, None, :].expand(-1, 2, -1), task_ids.expand(9, -1)[..., None]), -1)
        model = cls(long_x.reshape(-1, 2), y.flatten(), task_feature=1, **kwargs)
    model.fit(epochs=2)
    model.eval()
    with torch.no_grad():
        marginal = multitask_classification_forecast(model, t[-3:], task_ids=task_ids)
        assert marginal.probabilities.shape == (3, 2, c)
        if block and kind == "binary":
            with pytest.raises(ValueError, match="long-format"):
                multitask_classification_forecast(model, t[-3:], num_samples=16)
        else:
            result = multitask_classification_forecast(
                model, t[-3:], task_ids=task_ids, num_samples=16, sample_labels=True
            )
            assert result.probability_samples.shape == (16, 3, 2, c)
            assert result.event_probability((1,)).shape == (2,)
            torch.testing.assert_close(result.probabilities.sum(-1), t.new_ones(3, 2))


def test_temporal_ensemble_probability_paths():
    t = torch.linspace(0, 1, 15, dtype=torch.double)[:, None]
    y = torch.arange(15) % 3
    models = [
        RandomForestMulticlassClassifier(
            t[:12], y[:12], num_classes=3, n_estimators=5, random_state=i
        )
        for i in (1, 2)
    ]
    for model in models:
        model.fit()
    ensemble = MulticlassClassificationEnsemble(*models)
    result = classification_forecast(ensemble, t[12:], num_samples=32, sample_labels=True)
    members = torch.stack([model.predict_proba(t[12:]) for model in models])
    matches = (result.probability_samples[:, None] == members[None]).all(-1).all(-1)
    assert matches.any(-1).all()
