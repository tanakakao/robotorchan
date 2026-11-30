"""Compare standalone predictive models on shared, fixed train/test splits."""

from math import isfinite
from time import perf_counter

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP as BoTorchGP
from gpytorch.mlls import ExactMarginalLogLikelihood
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from torch.nn.functional import one_hot

from robotorchan.models import SingleTaskGP
from robotorchan.models.classification.binary import BinarySingleTaskGPClassifier
from robotorchan.models.classification.calibration.metrics import (
    brier_score,
    classification_nll,
    expected_calibration_error,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)


def make_data(task, seed, n_train, n_test, dimension, noise, *, design=None):
    design_n, design_d = design or (n_train, dimension)
    rng = torch.Generator().manual_seed(seed)
    x = torch.rand(design_n + 2 * n_test, design_d, generator=rng, dtype=torch.double)
    x[-n_test:, 0] += 1.0
    a, b = x[:, 0], x[:, 1]
    signal = torch.sin(2 * torch.pi * a) + 0.6 * torch.cos(2 * torch.pi * b) + 0.3 * a
    if task == "regression":
        latent = signal
    elif task == "multiclass":
        latent = torch.stack((signal, -signal, 2.0 * b - 0.3), dim=-1)
    else:
        latent = signal
    noisy = latent + noise * torch.randn(latent.shape, generator=rng, dtype=x.dtype)
    if task == "regression":
        targets = noisy.unsqueeze(-1)
    elif task == "multiclass":
        targets = noisy.argmax(dim=-1)
    elif task == "ordinal":
        targets = torch.bucketize(noisy, noisy.new_tensor([-0.5, 0.5]))
    else:
        targets = (noisy >= 0).long()
    x = x[:, :dimension].contiguous()
    return (
        x[:n_train],
        targets[:n_train],
        {
            "in_domain": (x[design_n : design_n + n_test], targets[design_n : design_n + n_test]),
            "shifted": (x[-n_test:], targets[-n_test:]),
        },
    )


def regression_metrics(y, mean, variance):
    error = y - mean
    scores = {"rmse": error.square().mean().sqrt().item(), "mae": error.abs().mean().item()}
    if variance is not None:
        variance = variance.clamp_min(1e-12)
        scores.update(
            nlpd=(0.5 * (torch.log(2 * torch.pi * variance) + error.square() / variance))
            .mean()
            .item(),
            coverage_95=(error.abs() <= 1.96 * variance.sqrt()).double().mean().item(),
            mean_interval_width=(3.92 * variance.sqrt()).mean().item(),
        )
    return scores


def classification_metrics(task, y, probabilities):
    predicted = probabilities.argmax(dim=-1)
    scores = {
        "accuracy": (predicted == y).double().mean().item(),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "log_loss": classification_nll(probabilities, y).item(),
        "brier": brier_score(probabilities, y).item(),
        "ece": expected_calibration_error(probabilities, y).item(),
    }
    if task == "binary":
        scores["brier"] /= 2
        if y.unique().numel() == 2:
            scores["auroc"] = float(roc_auc_score(y, probabilities[:, 1]))
            scores["auprc"] = float(average_precision_score(y, probabilities[:, 1]))
    if task == "ordinal":
        observed_cdf = one_hot(y, num_classes=3).cumsum(dim=-1)[:, :-1]
        forecast_cdf = probabilities.cumsum(dim=-1)[:, :-1]
        scores.update(
            ordinal_mae=(predicted - y).abs().double().mean().item(),
            ranked_probability_score=(observed_cdf - forecast_cdf).square().mean().item(),
        )
        if torch.cat((y, predicted)).unique().numel() > 1:
            scores["quadratic_weighted_kappa"] = float(
                cohen_kappa_score(y, predicted, labels=[0, 1, 2], weights="quadratic")
            )
    return scores


def fit_classification_gp(task, x, y, epochs):
    cls = {
        "binary": BinarySingleTaskGPClassifier,
        "multiclass": MulticlassSingleTaskGPClassifier,
        "ordinal": OrdinalSingleTaskGPClassifier,
    }[task]
    n_classes = 2 if task == "binary" else 3
    kwargs = {} if task == "binary" else {"num_classes": n_classes}
    model = cls(x, y, inducing_points=min(24, len(x)), **kwargs)
    model.fit(epochs=epochs)
    return model


def fit_model(task, method, x, y, seed, epochs):
    if task == "regression":
        if method == "sklearn_rf":
            model = RandomForestRegressor(n_estimators=64, n_jobs=1, random_state=seed).fit(
                x.numpy(), y.squeeze(-1).numpy()
            )
            return lambda z: (torch.from_numpy(model.predict(z.numpy())).unsqueeze(-1), None)
        if method in {"sklearn_gp", "sklearn_gp_ard"}:
            length_scale = 0.4 if method == "sklearn_gp" else [0.4] * x.shape[-1]
            kernel = ConstantKernel() * Matern(length_scale=length_scale, nu=2.5)
            model = GaussianProcessRegressor(
                kernel=kernel + WhiteKernel(noise_level=0.05),
                normalize_y=True,
                random_state=seed,
            ).fit(x.numpy(), y.numpy())

            def predict_gaussian_process(z):
                mean, std = model.predict(z.numpy(), return_std=True)
                return torch.from_numpy(mean).reshape(-1, 1), torch.from_numpy(
                    std.reshape(-1, 1)
                ).square()

            return predict_gaussian_process
        model = (SingleTaskGP if method == "robotorchan_gp" else BoTorchGP)(x, y)
        if method == "robotorchan_gp":
            model.fit()
        else:
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        model.eval()

        def predict(z):
            posterior = model.posterior(z, observation_noise=True)
            return posterior.mean, posterior.variance

        return predict

    n_classes = 2 if task == "binary" else 3
    if method == "robotorchan_gp":
        return fit_classification_gp(task, x, y, epochs).predict_proba
    if method == "sklearn_gp":
        model = GaussianProcessClassifier(
            kernel=ConstantKernel() * Matern(length_scale=0.4, nu=2.5),
            random_state=seed,
            multi_class="one_vs_rest",
            n_jobs=1,
        )
    elif method == "sklearn_logistic":
        model = LogisticRegression(max_iter=300)
    else:
        model = RandomForestClassifier(n_estimators=64, n_jobs=1, random_state=seed)
    model.fit(x.numpy(), y.numpy())

    def predict(z):
        probabilities = z.new_zeros(len(z), n_classes)
        probabilities[:, model.classes_] = torch.from_numpy(model.predict_proba(z.numpy()))
        return probabilities

    return predict


def model_methods(task):
    return (
        "robotorchan_gp",
        "sklearn_rf",
        "botorch_gp" if task == "regression" else "sklearn_logistic",
    )


def evaluate_model(task, method, seed, epochs, data, rss=None):
    x, y, splits = data
    base = {"suite": "surrogate", "task": task, "method": method, "seed": seed}
    torch.manual_seed(seed)
    if rss is not None:
        base["pre_fit_peak_rss_mib"] = rss()
    try:
        start = perf_counter()
        predict = fit_model(task, method, x, y, seed, epochs)
        base["fit_seconds"] = perf_counter() - start
    except (ValueError, RuntimeError, FloatingPointError) as error:
        for split in splits:
            yield {**base, "split": split, "status": "fit_error", "error": str(error)}
        return
    if rss is not None:
        base["fit_peak_rss_mib"] = rss()
    for split, (test_x, test_y) in splits.items():
        row = {**base, "split": split}
        try:
            with torch.no_grad():
                start = perf_counter()
                prediction = predict(test_x)
                elapsed = perf_counter() - start
            if task == "regression":
                scores = regression_metrics(test_y, *prediction)
            else:
                scores = classification_metrics(task, test_y, prediction)
            if not all(isfinite(value) for value in scores.values()):
                raise FloatingPointError("A predictive metric is non-finite.")
            yield {**row, "status": "ok", "inference_seconds": elapsed, **scores}
        except (ValueError, RuntimeError, FloatingPointError) as error:
            yield {**row, "status": "prediction_error", "error": str(error)}


def run(task, seed, n_train, n_test, dimension, noise, epochs):
    data = make_data(task, seed, n_train, n_test, dimension, noise)
    design = {"n_train": n_train, "n_test": n_test, "dimension": dimension, "noise": noise}
    for method in model_methods(task):
        for row in evaluate_model(task, method, seed, epochs, data):
            yield {**design, **row}
