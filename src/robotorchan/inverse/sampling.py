"""Optional gradient-based sampling and diagnostics for inverse problems."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import torch
from torch import Tensor

from robotorchan.inverse.posterior import InversePosterior
from robotorchan.inverse.problem import _check_tensor
from robotorchan.physics.calibration import CalibrationMCMCResult


@dataclass(frozen=True)
class PyroSamplingResult(CalibrationMCMCResult):
    """Retained inference-coordinate draws and per-chain Pyro metadata.

    Divergences are zero-based indices among retained transitions. Evaluations
    count potential calls including initialization and adaptation.
    """

    divergences: tuple[tuple[int, ...], ...]
    evaluations: tuple[int, ...]
    method: str
    warmup: int
    seed: int
    target_accept_prob: float
    trajectory_length: float | None


@dataclass(frozen=True)
class ChainDiagnostics:
    """Rank-normalized split R-hat and effective sample sizes per coordinate."""

    rhat: Tensor
    bulk_ess: Tensor
    tail_ess: Tensor


def inverse_chain_diagnostics(samples: Tensor) -> ChainDiagnostics:
    """Summarize [chains, draws, parameters] from any sampler using ArviZ Stats.

    Report infinite R-hat and unavailable (NaN) ESS for a coordinate with
    a constant chain. Tail ESS uses the lower and upper five percent quantiles.
    """
    if (
        samples.ndim != 3
        or samples.size(0) < 2
        or samples.size(1) < 4
        or samples.size(2) < 1
        or not samples.is_floating_point()
        or not torch.isfinite(samples).all()
    ):
        raise ValueError("Expected finite samples [chains >= 2, draws >= 4, parameters >= 1].")
    try:
        from arviz_stats.base import array_stats
    except ImportError as exc:
        raise ImportError("Install robotorchan[inverse-sampling] for ArviZ diagnostics.") from exc

    values = samples.detach().to(device="cpu", dtype=torch.double).movedim(-1, 0)
    valid = (values.amax(-1) > values.amin(-1)).all(-1)
    rhat = values.new_full((values.size(0),), torch.inf)
    bulk = torch.full_like(rhat, torch.nan)
    tail = torch.full_like(rhat, torch.nan)
    if valid.any():
        data = values[valid].numpy()
        rhat[valid] = torch.as_tensor(array_stats.rhat(data, method="rank"))
        bulk[valid] = torch.as_tensor(array_stats.ess(data, method="bulk"))
        tail[valid] = torch.as_tensor(array_stats.ess(data, method="tail", prob=0.05))
    return ChainDiagnostics(rhat.to(samples), bulk.to(samples), tail.to(samples))


def sample_inverse_pyro(
    posterior: InversePosterior,
    initial: Tensor,
    *,
    seed: int,
    method: Literal["hmc", "nuts"] = "nuts",
    num_samples: int = 1000,
    warmup: int = 500,
    target_accept_prob: float = 0.8,
    trajectory_length: float | None = None,
) -> PyroSamplingResult:
    """Run serial CPU chains against a deterministic, differentiable log target.

    Supply [chains, parameters] starts in unconstrained inference coordinates.
    If a transform is set, starts and draws are raw. InversePosterior owns
    the Jacobian. The potential and its gradients must be finite throughout
    the trajectory. trajectory_length overrides Pyro's HMC default only.
    Uses a scoped CPU torch RNG stream for all chains.
    """
    _check_tensor("initial", initial, posterior.problem.observed)
    if (
        initial.ndim != 2
        or not initial.size(0)
        or initial.size(1) != posterior.problem.parameter_dim
        or initial.device.type != "cpu"
        or initial.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(initial).all()
    ):
        raise ValueError("Expected finite CPU float32/float64 starts [chains, parameters].")
    if (
        method not in ("hmc", "nuts")
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or type(num_samples) is not int
        or num_samples < 4
        or type(warmup) is not int
        or warmup < 1
        or not 0 < target_accept_prob < 1
        or (
            trajectory_length is not None
            and (method != "hmc" or not isfinite(trajectory_length) or trajectory_length <= 0)
        )
    ):
        raise ValueError("Invalid Pyro sampling configuration.")
    try:
        from pyro.infer.mcmc import HMC, MCMC, NUTS
    except ImportError as exc:
        raise ImportError("Install robotorchan[inverse-sampling] for Pyro HMC/NUTS.") from exc

    draws, rates, divergences, evaluations = [], [], [], []
    calls = 0

    def potential(state: dict[str, Tensor]) -> Tensor:
        nonlocal calls
        calls += 1
        value = -posterior(state["theta"])
        if not torch.isfinite(value):
            raise ValueError("Nonfinite potential. Use a transform covering the prior support.")
        return value

    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.random.default_generator.manual_seed(seed)
        for start in initial:
            calls = 0
            if method == "nuts":
                kernel = NUTS(potential_fn=potential, target_accept_prob=target_accept_prob)
            else:
                kernel = HMC(
                    potential_fn=potential,
                    target_accept_prob=target_accept_prob,
                    trajectory_length=trajectory_length,
                )
            sampler = MCMC(
                kernel,
                num_samples=num_samples,
                warmup_steps=warmup,
                initial_params={"theta": start.detach().clone()},
                transforms={},
                disable_progbar=True,
                disable_validation=None,
            )
            sampler.run()
            info = sampler.diagnostics()
            draws.append(sampler.get_samples()["theta"])
            rates.append(info["acceptance rate"]["chain 0"])
            divergences.append(tuple(info["divergences"]["chain 0"]))
            evaluations.append(calls)
    return PyroSamplingResult(
        torch.stack(draws),
        initial.new_tensor(rates),
        tuple(divergences),
        tuple(evaluations),
        method,
        warmup,
        seed,
        target_accept_prob,
        trajectory_length,
    )
