"""Sequential physical design at equal cumulative cost (CPU float64, JSON Lines)."""

import argparse
import json
from time import perf_counter

import torch
from scipy.stats import binomtest
from torch.distributions import MultivariateNormal, Normal

from robotorchan.acquisition import ExperimentalDesignCost, qGaussianParameterInformationGain
from robotorchan.benchmarks import compare_paired_bootstrap
from robotorchan.inverse import GaussianInverseState
from robotorchan.workflow import CostBudget

BUDGETS = (10, 25, 50, 100)
POLICIES = ("random", "eig", "rate")


def sensitivity(x):
    return torch.cat((torch.ones_like(x), x), dim=-1)


def noise(x):
    return 0.25 * torch.eye(x.size(-2), dtype=x.dtype, device=x.device)


def cost(x):
    return (1 + (x[..., 0].abs() > 0.75).to(x)).sum(-1)


def reference(state, designs, readings, information):
    h = torch.cat(designs)
    identity = torch.eye(2, dtype=h.dtype)
    factor = torch.linalg.cholesky(identity + 4 * h.T @ h)
    mean = torch.cholesky_solve(4 * h.T @ torch.cat(readings)[:, None], factor).flatten()
    cov = torch.cholesky_solve(identity, factor)
    gain = factor.diagonal().log().sum()
    errors = []
    for actual, expected in (
        (state.posterior.mean, mean),
        (state.posterior.covariance_matrix, cov),
        (information, gain),
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
        errors.append((actual - expected).norm().item())
    return errors


def run(seed, policy, budget):
    rng = torch.Generator().manual_seed(seed)
    choices = torch.Generator().manual_seed(seed + 10000)
    theta = torch.randn(2, generator=rng, dtype=torch.double)
    errors = 0.5 * torch.randn(101, generator=rng, dtype=theta.dtype)
    test = theta.new_tensor([1.0, 0.9])
    held_out = test @ theta + errors[-1]
    grid = torch.linspace(-1, 1, 21, dtype=theta.dtype).reshape(-1, 1, 1)
    prior = MultivariateNormal(torch.zeros_like(theta), torch.eye(2, dtype=theta.dtype))
    state = GaussianInverseState(prior)
    ledger = CostBudget(budget)
    designs, readings = [], []
    information = theta.new_zeros(())
    seconds = dict(select=0.0, simulate=0.0, update=0.0)
    for limit in BUDGETS:
        if limit > budget:
            break
        while ledger.spent < limit:
            start = perf_counter()
            n = len(designs)
            eig = qGaussianParameterInformationGain(
                state.posterior.covariance_matrix, sensitivity, noise
            )
            rate = ExperimentalDesignCost(eig, cost)
            feasible = grid[rate.budget_constraint(limit - ledger.spent)(grid) >= 0]
            if n < 2:
                x = grid[(5, 15)[n]]
            elif policy == "random":
                x = feasible[torch.randint(len(feasible), (), generator=choices)]
            else:
                score = rate if policy == "rate" else eig
                x = feasible[score(feasible).argmax()]
            charge = rate.batch_cost(x).item()
            key = f"reading-{n}"
            ledger.reserve(key, charge)
            seconds["select"] += perf_counter() - start
            # Score every chosen experiment, including the common initial data.
            information = information + eig(x)
            start = perf_counter()
            h = sensitivity(x)
            y = h @ theta + errors[n]
            ledger.settle(key, charge)
            designs.append(h)
            readings.append(y)
            seconds["simulate"] += perf_counter() - start
            start = perf_counter()
            state = state.update(h, y, noise(x), observation_ids=[key])
            seconds["update"] += perf_counter() - start

        assert ledger.spent == limit and len(state.observation_ids) == len(designs)
        post = state.posterior
        delta = post.mean - theta
        predictive = Normal(test @ post.mean, (test @ post.covariance_matrix @ test + 0.25).sqrt())
        yield (
            dict(
                seed=seed,
                policy=policy,
                budget=limit,
                spent=ledger.spent,
                calls=len(designs),
                reference_errors=reference(state, designs, readings, information),
                nats=information.item(),
                error=delta.norm().item(),
                log_score=predictive.log_prob(held_out).item(),
                covered=(delta.abs() <= 1.6448536269514722 * post.stddev).tolist(),
                seconds=seconds.copy(),
            ),
            post,
            theta,
        )


def calibration():
    ranks = []
    for seed in range(3000, 3200):
        _, post, theta = next(run(seed, "rate", 10))
        z = torch.randn(
            99, generator=torch.Generator().manual_seed(seed + 10000), dtype=theta.dtype
        )
        slope = post.mean[1] + post.stddev[1] * z
        ranks.append(int((slope < theta[1]).sum()))
    count = sum(5 <= r < 95 for r in ranks)
    interval = binomtest(count, len(ranks)).proportion_ci(method="wilson")
    return dict(
        slope_ranks=torch.bincount(torch.tensor(ranks) // 10, minlength=10).tolist(),
        covered=count,
        datasets=len(ranks),
        wilson=list(interval),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()
    records = {}
    for seed in args.seeds:
        for policy in POLICIES:
            for row, _, _ in run(seed, policy, args.budget):
                print(json.dumps(row, allow_nan=False), flush=True)
                records.setdefault((policy, row["budget"]), {})[seed] = torch.tensor(
                    [row["nats"], row["error"], row["log_score"]], dtype=torch.double
                )
    if len(set(args.seeds)) > 1:
        for (policy, limit), values in records.items():
            if policy == "rate":
                continue
            diff = compare_paired_bootstrap(
                records["rate", limit], values, seed=4000, n_resamples=10000
            ).difference
            print(
                json.dumps(
                    dict(
                        rate_minus=policy,
                        budget=limit,
                        metrics=["nats", "error", "log_score"],
                        mean=diff.mean.tolist(),
                        lower=diff.lower.tolist(),
                        upper=diff.upper.tolist(),
                    )
                )
            )
    if args.calibration:
        print(json.dumps(calibration()))
