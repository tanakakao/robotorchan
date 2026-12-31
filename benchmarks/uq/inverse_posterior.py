"""Paired ABC pilot with an analytic posterior, independent rank checks and plots."""

import argparse
import json
import math
import resource
import subprocess
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch
from scipy.stats import binomtest
from torch.distributions import MultivariateNormal, Normal

from robotorchan.benchmarks import compare_paired_bootstrap, summarize_curves
from robotorchan.benchmarks.inverse import unbiased_mmd_squared
from robotorchan.inverse import (
    GaussianInverseState,
    InversePosterior,
    InverseProblem,
    LinearObservation,
    sample_inverse_smc,
    sample_rejection_abc,
)
from robotorchan.reproducibility import environment_provenance
from robotorchan.visualization import (
    plot_parameter_pair,
    plot_parameter_posterior,
    plot_posterior_predictive,
    plot_smc_ess,
)

I2 = torch.eye(2, dtype=torch.double)
H = I2.new_tensor([[1, -0.5], [1, 1]])
G = I2.new_tensor([[1, -0.25], [1, 0.75]])
HELD_OUT = I2.new_tensor([0.25, 0.75])
DRAWS = 2048
METHODS = {"full": 0.4, "wide": 1.2, "mean": 0.4}
METRICS = ("mean_error", "covariance_error", "mmd_squared", "log_predictive")


def normal(seed, *shape):
    return torch.randn(*shape, dtype=torch.double, generator=torch.Generator().manual_seed(seed))


def reference(prior, observed):
    direct = (
        GaussianInverseState(prior).update(H, observed, I2, observation_ids=["a", "b"]).posterior
    )
    factor = torch.linalg.cholesky(I2 + H.T @ H)
    torch.testing.assert_close(
        direct.mean, torch.cholesky_solve(H.T @ observed[:, None], factor)[:, 0]
    )
    torch.testing.assert_close(direct.covariance_matrix, torch.cholesky_solve(I2, factor))
    return direct


def simulate(theta):
    return theta @ H.T + torch.randn_like(theta)


def average(y):
    return y.mean(-1, keepdim=True)


def comparison(problem, prior, direct, seed):
    reference_draws = direct.mean + normal(seed + 1000, DRAWS, 2) @ direct.scale_tril.T
    distances = torch.pdist(normal(seed + 4000, DRAWS, 2) @ direct.scale_tril.T)
    bandwidth = float(torch.quantile(distances[distances > 0], 0.5))
    for name, radius in METHODS.items():
        simulation_seconds = 0.0

        def timed_simulate(theta):
            nonlocal simulation_seconds
            start = perf_counter()
            y = simulate(theta)
            simulation_seconds += perf_counter() - start
            return y

        start = perf_counter()
        result = sample_rejection_abc(
            replace(problem, forward=timed_simulate),
            prior,
            num_proposals=524288,
            tolerance=radius,
            seed=seed,
            summary=average if name == "mean" else None,
        )
        row = dict(
            method=name,
            seed=seed,
            radius=radius,
            evaluations=result.evaluations,
            accepted=len(result.samples),
            rate=result.acceptance_rate,
            bandwidth=bandwidth,
            simulation_seconds=simulation_seconds,
            inference_seconds=perf_counter() - start - simulation_seconds,
        )
        draws = result.samples[:DRAWS]
        if len(draws) < DRAWS:
            row["failure"] = "insufficient draws"
        else:
            logp = MultivariateNormal(draws @ G.T, I2).log_prob(HELD_OUT)
            row["metrics"] = dict(
                mean_error=float(torch.linalg.vector_norm(draws.mean(0) - direct.mean)),
                covariance_error=float(
                    torch.linalg.matrix_norm(torch.cov(draws.T) - direct.covariance_matrix)
                ),
                mmd_squared=float(
                    unbiased_mmd_squared(draws, reference_draws, bandwidth=bandwidth)
                ),
                log_predictive=float(torch.logsumexp(logp, 0)) - math.log(len(draws)),
            )
        yield row, draws


def calibration(problem, prior, seeds):
    for seed in seeds:
        z = normal(seed, 4)
        observed = H @ z[:2] + z[2:]
        result = sample_rejection_abc(
            replace(problem, observed=observed),
            prior,
            num_proposals=65536,
            seed=seed + 10000,
            tolerance=METHODS["full"],
        )
        rank = int((result.samples[:99, 1] < z[1]).sum()) if len(result.samples) >= 99 else None
        yield dict(
            seed=seed, rank=rank, accepted=len(result.samples), evaluations=result.evaluations
        )


def coverage(rows):
    ranks = torch.tensor([r["rank"] for r in rows if r["rank"] is not None], dtype=torch.long)
    covered = int(((ranks >= 5) & (ranks < 95)).sum())
    ci = binomtest(covered, len(ranks)).proportion_ci(method="wilson") if len(ranks) else None
    return dict(
        completed=len(ranks),
        shortfalls=[r["seed"] for r in rows if r["rank"] is None],
        histogram=torch.bincount(ranks // 10, minlength=10).tolist(),
        covered=covered,
        wilson95=list(ci) if ci else None,
    )


def summarize(rows):
    curves = {name: {} for name in METHODS}
    for row in rows:
        if "metrics" in row:
            curves[row["method"]][row["seed"]] = I2.new_tensor([row["metrics"][m] for m in METRICS])
    summaries = {}
    for method, values in curves.items():
        entry = summaries[method] = dict(completed=len(values))
        if not values:
            continue
        summary = summarize_curves(values)
        entry.update(
            mean=summary.mean.tolist(),
            mc_se=(summary.std / math.sqrt(len(values))).tolist() if len(values) > 1 else None,
        )
        if method == "full":
            continue
        common = values.keys() & curves["full"].keys()
        entry["paired"] = sorted(common)
        if len(common) > 1:
            diff = compare_paired_bootstrap(
                {s: values[s] for s in common},
                {s: curves["full"][s] for s in common},
                seed=4000,
                n_resamples=10000,
            ).difference
            entry["minus_full"] = dict(
                mean=diff.mean.tolist(), lower=diff.lower.tolist(), upper=diff.upper.tolist()
            )
    return summaries


def illustrate(path, problem, prior, direct, draws, seed):
    posterior = InversePosterior(
        problem=replace(problem, forward=LinearObservation(H)), prior=prior, noise=I2
    )
    smc = sample_inverse_smc(posterior, seed=seed + 6000, num_particles=512)
    replicated = draws @ H.T + normal(seed + 7000, len(draws), 2)
    fig, ((cdf, pair), (predictive, ess)) = plt.subplots(
        2, 2, figsize=(11, 8), layout="constrained"
    )
    try:
        plot_parameter_posterior(
            draws, parameter=1, ax=cdf, marker_size=2, title="ABC slope", xlabel="Slope"
        )
        grid = torch.linspace(*cdf.get_xlim(), 256, dtype=torch.double)
        cdf.plot(
            grid,
            Normal(direct.mean[1], direct.variance[1].sqrt()).cdf(grid),
            label="Exact Gaussian",
            ls="--",
            color="#b94b12",
        )
        cdf.legend()
        plot_parameter_pair(
            draws,
            ax=pair,
            title="ABC joint draws",
            xlabel="Intercept",
            ylabel="Slope",
            legend=False,
            series_kwargs={"Draws": {"s": 9, "alpha": 0.3, "linewidths": 0}},
        )
        plot_posterior_predictive(
            replicated,
            problem.observed,
            coordinates=H[:, 1],
            ax=predictive,
            xlabel="Design coordinate",
            title="ABC replicated observations",
            ylabel="Reading",
        )
        plot_smc_ess(
            smc,
            ax=ess,
            title="Independent SMC run",
            series_kwargs={"Resampled": {"color": "#b94b12"}},
        )
        ess.set_ylim(0, 525)
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)
    return dict(
        seed=smc.seed,
        evaluations=smc.evaluations,
        temperatures=smc.temperatures.tolist(),
        ess=smc.effective_sample_size.tolist(),
        resampled=smc.resampled.tolist(),
        acceptance=smc.acceptance_rates.tolist(),
        mass=float(smc.weights.sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    seeds = range(1000, 1020) if args.research else range(3)
    datasets = range(3000, 3200 if args.research else 3003)
    prior = MultivariateNormal(I2.new_zeros(2), I2)
    problem = InverseProblem(parameter_dim=2, observed=I2.new_tensor([0, 2]), forward=simulate)
    direct = reference(prior, problem.observed)
    predictive = MultivariateNormal(G @ direct.mean, I2 + G @ direct.covariance_matrix @ G.T)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    smc = None
    with (args.output / "raw.jsonl").open("w") as stream:
        for seed in seeds:
            for row, draws in comparison(problem, prior, direct, seed):
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=stream)
                if seed == seeds.start and row["method"] == "full" and len(draws) == DRAWS:
                    smc = illustrate(
                        args.output / "posterior.png", problem, prior, direct, draws, seed
                    )
    ranks = list(calibration(problem, prior, datasets))
    (args.output / "ranks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ranks))
    summary = dict(
        mode="research" if args.research else "smoke",
        design=H.tolist(),
        observed=problem.observed.tolist(),
        held_out_design=G.tolist(),
        held_out=HELD_OUT.tolist(),
        metrics=METRICS,
        draws=DRAWS,
        reference=dict(
            mean=direct.mean.tolist(),
            covariance=direct.covariance_matrix.tolist(),
            log_predictive=float(predictive.log_prob(HELD_OUT)),
        ),
        methods=summarize(rows),
        coverage=coverage(ranks),
        smc=smc,
    )
    provenance = environment_provenance()
    provenance.update(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        matplotlib=version("matplotlib"),
        device="cpu",
        dtype="float64",
        threads=torch.get_num_threads(),
        seconds=perf_counter() - started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )
    for name, data in (("summary", summary), ("provenance", provenance)):
        (args.output / f"{name}.json").write_text(
            json.dumps(data, allow_nan=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
