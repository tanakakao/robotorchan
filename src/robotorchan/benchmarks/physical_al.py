"""Paired finite-design pilots for parameter estimation and model discrimination."""

import math
import time

import torch

from robotorchan.acquisition.active_learning.parameter_design import (
    qGaussianParameterInformationGain,
)
from robotorchan.acquisition.active_learning.particle_information import (
    qParticleInformationGain,
    update_gaussian_hypothesis_log_weights,
)

SCENARIOS = ("linear_parameter", "equation_structure")
METHODS = ("random", "variance", "information")


def run_physical_al_benchmark(
    *, scenario: str, seed: int, rounds: int = 6, num_candidates: int = 21
) -> list[dict]:
    """Share initial observations, truth and round-indexed noise across policies."""
    if scenario not in SCENARIOS or rounds < 1 or num_candidates < rounds + 2:
        raise ValueError("Invalid scenario, budget or candidate count.")
    rng = torch.Generator().manual_seed(seed)
    x = torch.linspace(-1, 1, num_candidates, dtype=torch.double)
    features = torch.stack((torch.ones_like(x), x), dim=-1)
    # Both hypotheses agree at x=0 but differ at other locations.
    hypotheses = torch.stack((x, x + x.square()))
    truth = torch.randn(2, dtype=x.dtype, generator=rng)
    true_model = int(torch.randint(2, (1,), generator=rng).item())
    noise_std = 0.25
    variance = noise_std**2
    noise = noise_std * torch.randn(rounds + 1, dtype=x.dtype, generator=rng)
    base = torch.randn(128, 1, dtype=x.dtype, generator=rng)
    initial = num_candidates // 2
    values = features @ truth if scenario == "linear_parameter" else hypotheses[true_model]
    records = []
    for method in METHODS:
        start = time.perf_counter()
        policy_rng = torch.Generator().manual_seed(seed + 10000)
        selected = [initial]
        observed = [values[initial] + noise[0]]
        precision = torch.eye(2, dtype=x.dtype)
        linear = x.new_zeros(2)
        log_weights = x.new_full((2,), -math.log(2))
        trajectory = []
        for step in range(rounds + 1):
            index = selected[-1]
            y = observed[-1]
            if scenario == "linear_parameter":
                feature = features[index]
                precision = precision + torch.outer(feature, feature) / variance
                linear = linear + feature * y / variance
                posterior = torch.linalg.inv(precision)
                mean = posterior @ linear
                error = (mean - truth).square().mean().sqrt()
                uncertainty = posterior.trace()
                prediction_error = (features @ mean - values).square().mean().sqrt()
            else:
                means = hypotheses[:, index : index + 1]
                cov = x.new_full((2, 1, 1), variance)
                log_weights = update_gaussian_hypothesis_log_weights(
                    log_weights, y.reshape(1), means, cov
                )
                weights = log_weights.exp()
                error = 1 - weights[true_model]
                uncertainty = -(weights * log_weights).sum()
                prediction_error = (weights @ hypotheses - values).square().mean().sqrt()
            trajectory.append(
                {
                    "observations": step + 1,
                    "target_error": error.item(),
                    "uncertainty": uncertainty.item(),
                    "prediction_rmse": prediction_error.item(),
                }
            )
            if step == rounds:
                break
            remaining = [j for j in range(num_candidates) if j not in selected]
            query = x[remaining].reshape(-1, 1, 1)
            if method == "random":
                choice = int(torch.randint(len(remaining), (1,), generator=policy_rng).item())
            else:
                if scenario == "linear_parameter":

                    def sensitivity(z):
                        return torch.cat((torch.ones_like(z), z), dim=-1)

                    def covariance(z):
                        return z.new_full((*z.shape[:-2], 1, 1), variance)

                    if method == "information":
                        acq = qGaussianParameterInformationGain(posterior, sensitivity, covariance)
                        score = acq(query)
                    else:
                        a = features[remaining]
                        score = ((a @ posterior) * a).sum(-1)
                elif method == "information":

                    def predict(z):
                        v = z[..., 0]
                        means = torch.stack((v, v + v.square()), dim=-2)
                        return means, z.new_full((*means.shape, 1), variance)

                    score = qParticleInformationGain(predict, base, weights=weights)(query)
                else:
                    predictions = hypotheses[:, remaining]
                    mean_prediction = weights @ predictions
                    score = (weights[:, None] * (predictions - mean_prediction).square()).sum(0)
                choice = int(score.argmax().item())
            index = remaining[choice]
            selected.append(index)
            observed.append(values[index] + noise[step + 1])
        records.append(
            {
                "scenario": scenario,
                "method": method,
                "seed": seed,
                "rounds": rounds,
                "num_candidates": num_candidates,
                "noise_std": noise_std,
                "initial_indices": [initial],
                "selected_indices": selected,
                "trajectory": trajectory,
                **{k: v for k, v in trajectory[-1].items() if k != "observations"},
                "seconds": time.perf_counter() - start,
            }
        )
    return records
