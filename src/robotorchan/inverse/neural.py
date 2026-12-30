"""Single-round simulation-based inference with optional sbi trainers."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor
from torch.distributions import Distribution, constraints

from robotorchan.inverse.likelihood_free import _check_run, _summaries
from robotorchan.inverse.posterior import _check_event, _draw_prior
from robotorchan.inverse.problem import InverseProblem, _check_tensor

if TYPE_CHECKING:
    from sbi.inference.posteriors.base_posterior import NeuralPosterior


@dataclass(frozen=True, eq=False)
class SBIResult:
    """Native conditioned posterior and diagnostics for one prior simulation round.

    outside_training_range flags observed summary coordinates outside the
    simulated marginal ranges. An all-false mask cannot certify joint support.
    converged records sbi's validation stopping rule, not statistical accuracy.
    """

    posterior: "NeuralPosterior"
    method: str
    observed: Tensor
    outside_training_range: Tensor
    evaluations: int
    seed: int
    epochs_trained: int
    converged: bool
    best_validation_loss: float


def _check_bounds(problem: InverseProblem, prior: Distribution) -> None:
    if problem.bounds is None:
        return
    support = prior.support
    while isinstance(support, constraints.independent):
        support = support.base_constraint
    lower, upper = problem.bounds
    if not isinstance(support, constraints.interval) or not (
        (support.lower_bound >= lower).all() and (support.upper_bound <= upper).all()
    ):
        raise ValueError("Use a prior with interval support inside the problem bounds.")


def fit_inverse_sbi(
    problem: InverseProblem,
    prior: Distribution,
    *,
    method: Literal["SNPE", "SNLE", "SNRE"],
    num_simulations: int,
    seed: int,
    max_num_epochs: int = 100,
    summary: Callable[[Tensor], Tensor] | None = None,
) -> SBIResult:
    """Fit an amortized posterior, likelihood or ratio estimator with sbi.

    The simulator generates complete observations independently per row.
    The optional summary follows the rejection ABC contract. Use CPU float32,
    a joint physical prior covering the intended inference domain and one
    prior-predictive batch. No proposal corrections or sequential rounds.
    Check diagnostics before using the returned native posterior.
    """
    _check_run(problem, seed)
    _check_event("prior", prior, problem.parameter_dim)
    _check_bounds(problem, prior)
    if problem.observed.dtype != torch.float32:
        raise ValueError("sbi requires CPU float32 observations and simulations.")
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("sbi network initialization requires a float32 default dtype.")
    if method not in ("SNPE", "SNLE", "SNRE"):
        raise ValueError("Expected SNPE, SNLE or SNRE.")
    if type(num_simulations) is not int or num_simulations < 20:
        raise ValueError("Use at least 20 simulations for the training and validation split.")
    if type(max_num_epochs) is not int or max_num_epochs < 1:
        raise ValueError("Expected a positive integer max_num_epochs.")

    try:
        from sbi.inference import NLE, NPE, NRE
        from sbi.utils import process_prior
        from sbi.utils.tracking import TensorBoardTracker
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise ImportError("Install robotorchan[inverse-sbi] for neural inference.") from exc

    trainer = {"SNPE": NPE, "SNLE": NLE, "SNRE": NRE}[method]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        with torch.no_grad():
            theta, valid = _draw_prior(problem, prior, num_simulations)
            if valid is not None and not valid.all():
                raise ValueError("Prior samples outside problem bounds.")
            scores = prior.log_prob(theta)
            _check_tensor("prior log density", scores, theta)
            if scores.shape != (num_simulations,) or not torch.isfinite(scores).all():
                raise ValueError("Expected one finite prior log density per simulation.")
            # process_prior disables argument validation on torch distributions.
            prepared, _, _ = process_prior(deepcopy(prior))
            observed, x = _summaries(problem.evaluate(theta), summary)
            low, high = x.amin(0), x.amax(0)
            if (low == high).any():
                raise ValueError("Remove constant simulator summary coordinates.")
            outside = (observed < low) | (observed > high)

        with TemporaryDirectory() as folder, SummaryWriter(folder) as writer:
            inference = trainer(
                prior=prepared, tracker=TensorBoardTracker(writer), show_progress_bars=False
            )
            estimator = inference.append_simulations(theta, x).train(max_num_epochs=max_num_epochs)
            stats = inference.summary
            loss = float(stats["best_validation_loss"][-1])
            if not isfinite(loss):
                raise RuntimeError("Nonfinite sbi validation loss.")
            posterior = inference.build_posterior(estimator).set_default_x(observed)
    return SBIResult(
        posterior=posterior,
        method=method,
        observed=observed,
        outside_training_range=outside,
        evaluations=num_simulations,
        seed=seed,
        epochs_trained=stats["epochs_trained"][-1],
        converged=stats["converged"][-1],
        best_validation_loss=loss,
    )
