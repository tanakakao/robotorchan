"""Equal-cost high-fidelity inverse inference on a biased simulator (JSON Lines)."""

import argparse
import json
from dataclasses import replace
from time import perf_counter

import torch
from torch.distributions import Independent, Normal, Uniform

from robotorchan.benchmarks import compare_paired_bootstrap, multifidelity_oscillatory
from robotorchan.inverse import (
    BoTorchForward,
    InversePosterior,
    InverseProblem,
    make_inverse_variance_reduction,
)
from robotorchan.models import SingleTaskMultiFidelityGP
from robotorchan.physics.integral import trapezoid_weights
from robotorchan.workflow import CostBudget

METHODS = ("high_sobol", "mixed_sobol", "random", "high_ivr", "cost_ivr")
BUDGETS = (10, 25, 50, 100)
VARIANCE = 1e-5


def moments(grid, log_likelihood):
    # Uniform density on the full physical support, including endpoint limits.
    p = (log_likelihood + trapezoid_weights(grid).log()).softmax(0)
    mean = p @ grid
    middle = len(grid) // 2
    mass = p[:middle].sum() + p[middle] / 2
    return torch.stack((mean, p @ (grid - mean).square(), mass))


def summarize(grid, scores):
    fine = moments(grid, scores)
    coarse = moments(grid[::2], scores[::2])
    return fine, (fine - coarse).abs()


def posterior(x, y, observed):
    model = SingleTaskMultiFidelityGP(
        x, y, torch.full_like(y, VARIANCE), data_fidelities=[1]
    ).eval()
    model.posterior(x[:1])  # Include prediction cache setup with model construction.
    forward = BoTorchForward(model, target_fidelities={1: 1.0})
    return InversePosterior(
        problem=InverseProblem(parameter_dim=1, observed=observed, forward=forward),
        prior=Independent(Uniform(x.new_zeros(1), x.new_ones(1)), 1),
        noise=Independent(Normal(x.new_zeros(1), 0.02), 1),
        marginalize_surrogate=True,
    )


def choose(method, target, available, prices, ref, step, rng):
    if method == "random":
        return torch.randint(len(available), (), generator=rng).item()
    if method == "mixed_sobol":
        high = step % 3 == 2
        return ((available[:, 1] == 1) == high).nonzero()[0, 0].item()
    if method == "high_sobol":
        return 0
    acquisition = make_inverse_variance_reduction(target, ref, simulator_variance=VARIANCE)
    # Each pool row is a separate one-point decision at its actual fidelity.
    score = acquisition.measurement_scores(available)[:, 0] / prices
    if not torch.isfinite(score).all():
        raise ValueError("Nonfinite IVR rate.")
    return score.argmax().item()


@torch.no_grad()
def run(seed, method, budget):
    problem = multifidelity_oscillatory()
    rng = torch.Generator().manual_seed(seed)
    sobol = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed).draw(256, dtype=torch.double)
    pool = torch.cartesian_prod(sobol[:, 0], sobol.new_tensor([1, 2 / 3]))
    prices = problem.evaluate_cost(pool)[:, 0]
    grid = torch.linspace(0, 1, 8193, dtype=pool.dtype)
    ref = ((torch.arange(65, dtype=pool.dtype) + 0.5) / 65)[:, None]
    observed = grid.new_tensor([0.06])
    truth = problem.evaluate_truth(torch.stack((grid, torch.ones_like(grid)), -1))
    direct = Normal(truth[:, 0], 0.02).log_prob(observed[0])
    reference, error = summarize(grid, direct)
    torch.testing.assert_close(reference, moments(grid[::2], direct[::2]), rtol=1e-6, atol=1e-8)
    used = torch.zeros(len(pool), dtype=torch.bool)
    used[:20:2] = True
    ledger = CostBudget(budget, spent=prices[used].sum().item())
    elapsed = dict(simulate=0.0, fit=0.0, acquire=0.0, infer=0.0)
    start = perf_counter()
    x = pool[used]
    y = problem.evaluate_observation(x)
    elapsed["simulate"] += perf_counter() - start
    target = None
    for limit in BUDGETS:
        if limit > budget:
            break
        while True:
            if target is None and (method.endswith("ivr") or ledger.spent == limit):
                start = perf_counter()
                target = posterior(x, y, observed)
                elapsed["fit"] += perf_counter() - start
            if ledger.spent == limit:
                break
            start = perf_counter()
            valid = ~used & (prices <= limit - ledger.spent)
            if method.startswith("high"):
                valid &= pool[:, 1] == 1
            index = choose(method, target, pool[valid], prices[valid], ref, len(x) - 10, rng)
            j = valid.nonzero()[index, 0].item()
            elapsed["acquire"] += perf_counter() - start
            start = perf_counter()
            new = pool[j : j + 1]
            ledger.record(prices[j].item())
            used[j] = True
            x = torch.cat((x, new))
            y = torch.cat((y, problem.evaluate_observation(new)))
            elapsed["simulate"] += perf_counter() - start
            target = None
        start = perf_counter()
        row = dict(
            seed=seed,
            method=method,
            budget=limit,
            spent=ledger.spent,
            unused=limit - ledger.spent,
            high=int((x[:, 1] == 1).sum()),
            calls=len(x),
            reference=reference.tolist(),
            direct_change=error.tolist(),
        )
        for name, model in (
            ("joint", target),
            ("plugin", replace(target, marginalize_surrogate=False)),
        ):
            nodes = grid
            while True:
                scores = torch.cat(
                    [model.log_likelihood(block[:, None]) for block in nodes.split(1024)]
                )
                estimate, change = summarize(nodes, scores)
                if (change <= 1e-8 + 1e-6 * estimate.abs()).all():
                    break
                if len(nodes) >= 32769:
                    raise ValueError(f"Unresolved quadrature for {seed} {method} {limit} {name}")
                nodes = torch.linspace(0, 1, 2 * len(nodes) - 1, dtype=grid.dtype)
            row[name + "_nodes"] = len(nodes)
            row[name] = estimate.tolist()
            row[name + "_error"] = (estimate - reference).abs().tolist()
            row[name + "_change"] = change.tolist()
        elapsed["infer"] += perf_counter() - start
        row["seconds"] = elapsed.copy()
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=25)
    args = parser.parse_args()
    records = {}
    for seed in args.seeds:
        for method in METHODS:
            for row in run(seed, method, args.budget):
                print(json.dumps(row), flush=True)
                records.setdefault((method, row["budget"]), {})[seed] = torch.tensor(
                    row["joint_error"], dtype=torch.double
                )
    if len(set(args.seeds)) > 1:
        for (method, limit), errors in records.items():
            if method == "cost_ivr":
                continue
            paired = compare_paired_bootstrap(
                records["cost_ivr", limit], errors, seed=4000, n_resamples=10000
            ).difference
            print(
                json.dumps(
                    dict(
                        cost_ivr_minus=method,
                        budget=limit,
                        mean=paired.mean.tolist(),
                        lower=paired.lower.tolist(),
                        upper=paired.upper.tolist(),
                    )
                )
            )
