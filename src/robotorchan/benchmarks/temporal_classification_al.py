"""Future classification active learning benchmark with paired observation budgets."""

import torch

from robotorchan.acquisition.temporal_classification import (
    TemporalClassificationInformationGain,
    make_temporal_classification_acquisition,
)
from robotorchan.benchmarks.temporal_al import RandomUtility
from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.optim.temporal_active import run_temporal_al

METHODS = ("random", "entropy", "bald", "epig", "pending")


def run_temporal_classification_al_benchmark(
    *,
    family="binary",
    seed=0,
    rounds=3,
    q=1,
    delay=0.1,
    num_candidates=8,
    epochs=5,
    num_samples=16,
    methods=METHODS,
):
    """Compare future label prediction under moving class boundaries."""
    families = {
        "binary": BinarySingleTaskGPClassifier,
        "multiclass": MulticlassSingleTaskGPClassifier,
        "ordinal": OrdinalSingleTaskGPClassifier,
    }
    if (
        family not in families
        or rounds < 2
        or q < 1
        or not 0 <= delay <= 0.5
        or num_candidates < 2
        or epochs < 1
        or num_samples < 2
        or not methods
        or len(set(methods)) != len(methods)
        or any(method not in METHODS for method in methods)
    ):
        raise ValueError("Invalid temporal classification AL benchmark settings")
    classes = 2 if family == "binary" else 3
    t = torch.linspace(0, 0.25, 9, dtype=torch.double)
    X = torch.stack((t, torch.linspace(0, 1, len(t), dtype=t.dtype)), -1)
    times = torch.linspace(0.35, 0.75, rounds, dtype=t.dtype)
    arrivals = times + delay
    bounds = X.new_tensor([[0, 0], [1.5, 1]])
    future = torch.cartesian_prod(
        X.new_tensor([1.3, 1.4]), torch.linspace(0, 1, 21, dtype=t.dtype)
    )

    def truth(z):
        score = z[:, 1] - 0.2 * z[:, 0]
        labels = (score * classes).floor().long().clamp(0, classes - 1)[:, None]
        return labels.to(z) if family == "binary" else labels

    Y = truth(X)
    rows = []
    for name in methods:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)

            def fit_model(x, y, clock):
                kwargs = {} if family == "binary" else {"num_classes": classes}
                model = families[family](x, y, inducing_points=x[::2].clone(), **kwargs)
                model.fit(epochs=epochs)
                return model.eval()

            def acquisition(model, clock, target, pending, name=name):
                if name == "random":
                    return RandomUtility(model)
                if name in ("entropy", "bald"):
                    return make_temporal_classification_acquisition(
                        model, method=name, q=q, num_samples=num_samples
                    )
                return TemporalClassificationInformationGain(
                    model,
                    future,
                    num_samples=num_samples,
                    X_pending=pending if name == "pending" else None,
                )

            result = run_temporal_al(
                X,
                Y,
                bounds,
                decision_times=times,
                target_times=times,
                available_times=arrivals,
                initial_available_times=t,
                fit_model=fit_model,
                make_acquisition=acquisition,
                evaluate=truth,
                q=q,
                num_candidates=num_candidates,
                seed=seed,
            )
            all_X = torch.cat((X, result.candidates.flatten(0, 1)))
            all_Y = torch.cat((Y, result.outcomes.flatten(0, 1)))
            model = fit_model(all_X, all_Y, float(arrivals[-1]))
            with torch.no_grad():
                probs = model.sample_class_probabilities(
                    future, sample_shape=torch.Size([num_samples])
                ).mean(0)
                labels = truth(future).reshape(-1).long()
                one_hot = torch.nn.functional.one_hot(labels, classes).to(probs)
                predicted = probs.argmax(-1)
                accuracy = (predicted == labels).double().mean()
                nll = -probs.gather(-1, labels[:, None]).clamp_min(1e-12).log().mean()
                brier = (probs - one_hot).square().sum(-1).mean()
                rps = (probs.cumsum(-1) - one_hot.cumsum(-1))[..., :-1].square().sum(-1)
        rows.append(
            {
                "family": family,
                "method": name,
                "seed": seed,
                "rounds": rounds,
                "q": q,
                "delay": delay,
                "epochs": epochs,
                "num_candidates": num_candidates,
                "num_samples": num_samples,
                "observations": rounds * q,
                "accuracy": float(accuracy),
                "nll": float(nll),
                "brier": float(brier),
                "ordinal_mae": (
                    float((predicted - labels).abs().double().mean())
                    if family == "ordinal"
                    else None
                ),
                "ranked_probability_score": float(rps.mean()) if family == "ordinal" else None,
            }
        )
    return rows
