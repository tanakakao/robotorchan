"""Paired finite-design pilots for parameter estimation and model discrimination."""

import math
import time

import torch
from botorch.models import ModelListGP

from robotorchan.acquisition.active_learning.epig import qJointExpectedPredictiveInformationGain
from robotorchan.acquisition.active_learning.parameter_design import (
    qGaussianParameterInformationGain,
)
from robotorchan.acquisition.active_learning.particle_information import (
    qParticleInformationGain,
    update_gaussian_hypothesis_log_weights,
)
from robotorchan.acquisition.active_learning.straddle import qStraddle
from robotorchan.acquisition.decoupled import qDecoupledExpectedPredictiveInformationGain
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.physics.means import PhysicsMean

SCENARIOS = ("linear_parameter", "equation_structure", "physical_field", "constraint_boundary")
METHODS = ("random", "variance", "information")


def run_physical_al_benchmark(
    *, scenario: str, seed: int, rounds: int = 6, num_candidates: int = 21
) -> list[dict]:
    """Share initial observations, truth and round-indexed noise across policies."""
    if scenario not in SCENARIOS or rounds < 1 or num_candidates < rounds + 2:
        raise ValueError("Invalid scenario, budget or candidate count.")
    if scenario in ("physical_field", "constraint_boundary"):
        return _run_field_benchmark(scenario, seed, rounds, num_candidates)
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


def _run_field_benchmark(scenario, seed, rounds, num_candidates):
    """Fixed-kernel residual GP pilot with a shared noisy physical field."""
    rng = torch.Generator().manual_seed(seed)
    x = torch.linspace(0, 1, num_candidates, dtype=torch.double)[:, None]

    def law(z):
        if scenario == "constraint_boundary":
            return z[..., 0] - 0.6
        return z[..., 0].square()

    distance = x - x.mT
    covariance = 0.04 * torch.exp(-0.5 * (distance / 0.25).square())
    covariance = covariance + 1e-10 * torch.eye(num_candidates, dtype=x.dtype)
    discrepancy = torch.linalg.cholesky(covariance) @ torch.randn(
        num_candidates, dtype=x.dtype, generator=rng
    )
    truth = law(x) + discrepancy
    noise_std = 0.05
    noise = noise_std * torch.randn(rounds + 1, dtype=x.dtype, generator=rng)
    initial = num_candidates // 2
    records = []
    for method in METHODS:
        start = time.perf_counter()
        policy_rng = torch.Generator().manual_seed(seed + 10000)
        selected = [initial]
        observed = [truth[initial] + noise[0]]
        trajectory = []
        for step in range(rounds + 1):
            y = torch.stack(observed)[:, None]
            model = SingleTaskGP(
                x[selected],
                y,
                train_Yvar=torch.full_like(y, noise_std**2),
                mean_module=PhysicsMean(law),
                outcome_transform=None,
            ).eval()
            with torch.no_grad():
                posterior = model.posterior(x)
                mean = posterior.mean.squeeze(-1)
                variance = posterior.variance.squeeze(-1)
                rmse = (mean - truth).square().mean().sqrt()
                error = (
                    ((mean <= 0) != (truth <= 0)).double().mean()
                    if scenario == "constraint_boundary"
                    else rmse
                )
                trajectory.append(
                    {
                        "observations": step + 1,
                        "target_error": error.item(),
                        "uncertainty": variance.mean().item(),
                        "prediction_rmse": rmse.item(),
                    }
                )
                if step == rounds:
                    break
                remaining = [j for j in range(num_candidates) if j not in selected]
                query = x[remaining].unsqueeze(-2)
                if method == "random":
                    choice = int(torch.randint(len(remaining), (1,), generator=policy_rng).item())
                elif method == "variance":
                    choice = int(variance[remaining].argmax().item())
                else:
                    if scenario == "constraint_boundary":
                        acq = qStraddle(model, target=0.0)
                    else:
                        acq = qJointExpectedPredictiveInformationGain(
                            model, target_X=x, observation_noise=noise_std**2
                        )
                    choice = int(acq(query).argmax().item())
            index = remaining[choice]
            selected.append(index)
            observed.append(truth[index] + noise[step + 1])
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


def run_decoupled_physical_al_benchmark(
    *, seed: int, budget: int = 12, num_candidates: int = 21
) -> list[dict]:
    """Compare coupled and masked EPIG at equal total measurement cost.

    One initial observation of each output costs three units. Repeated
    locations are permitted for different outputs, but not the same output.
    The finite candidate pool and observation noise table are shared.
    """
    if budget < 6 or budget % 3 or num_candidates < budget:
        raise ValueError("Require a multiple-of-three budget and sufficient candidates.")
    rng = torch.Generator().manual_seed(seed)
    x = torch.linspace(0, 1, num_candidates, dtype=torch.double)[:, None]

    def temperature(z):
        return z[..., 0].square()

    def pressure(z):
        return 1 - z[..., 0]

    laws = (temperature, pressure)
    delta = x - x.mT
    kernel = 0.04 * torch.exp(-0.5 * (delta / 0.25).square())
    kernel = kernel + 1e-10 * torch.eye(num_candidates, dtype=x.dtype)
    discrepancy = torch.linalg.cholesky(kernel) @ torch.randn(
        num_candidates, 2, dtype=x.dtype, generator=rng
    )
    truth = torch.stack([law(x) for law in laws], dim=-1) + discrepancy
    noise = 0.05 * torch.randn(num_candidates, 2, dtype=x.dtype, generator=rng)
    costs = x.new_tensor([1.0, 2.0])
    masks = torch.tensor([[True, False], [False, True], [True, True]])
    initial = num_candidates // 2
    records = []
    for method in ("coupled", "decoupled"):
        start = time.perf_counter()
        measured = torch.zeros(num_candidates, 2, dtype=torch.bool)
        measured[initial] = True
        spent = 3
        history = [{"index": initial, "mask": [True, True], "cost": 3}]
        while True:
            children = []
            for j, law in enumerate(laws):
                selected = measured[:, j]
                y = (truth[selected, j] + noise[selected, j])[:, None]
                children.append(
                    SingleTaskGP(
                        x[selected],
                        y,
                        train_Yvar=torch.full_like(y, 0.05**2),
                        mean_module=PhysicsMean(law),
                        outcome_transform=None,
                    ).eval()
                )
            model = ModelListGP(*children).eval()
            with torch.no_grad():
                posterior = model.posterior(x)
                rmse = (posterior.mean - truth).square().mean().sqrt().item()
                uncertainty = posterior.variance.mean().item()
                if spent == budget:
                    break
                acq = qDecoupledExpectedPredictiveInformationGain(
                    model, x, masks[2:], x.new_full((2,), 0.05**2)
                )
                best = None
                allowed = masks[2:] if method == "coupled" else masks
                for mask in allowed:
                    cost = int((mask.to(x) * costs).sum().item())
                    if spent + cost > budget:
                        continue
                    valid = ~measured[:, mask].any(dim=-1)
                    indices = valid.nonzero().flatten()
                    if not len(indices):
                        continue
                    acq.X_evaluation_mask = mask.unsqueeze(0)
                    scores = acq(x[indices].unsqueeze(-2)) / cost
                    choice = int(scores.argmax().item())
                    score = scores[choice].item()
                    if best is None or score > best[0]:
                        best = score, int(indices[choice].item()), mask, cost
                if best is None:
                    raise RuntimeError("No affordable measurement action.")
            _, index, mask, cost = best
            measured[index, mask] = True
            spent += cost
            history.append({"index": index, "mask": mask.tolist(), "cost": cost})
        records.append(
            {
                "scenario": "decoupled_field",
                "method": method,
                "seed": seed,
                "budget": budget,
                "num_candidates": num_candidates,
                "initial_indices": [initial],
                "output_costs": costs.tolist(),
                "spent": spent,
                "history": history,
                "prediction_rmse": rmse,
                "uncertainty": uncertainty,
                "seconds": time.perf_counter() - start,
            }
        )
    return records
