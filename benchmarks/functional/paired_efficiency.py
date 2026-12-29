"""Paired synthetic BO/AL efficiency study. Run with OPENBLAS_NUM_THREADS=1."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import qmc


def record(seed, method, goal, trace, choices):
    hit = next((cost for cost, error in trace if error <= goal), None)
    return dict(seed=seed, method=method, threshold=goal, first_hit=hit, trace=trace,
                choices=choices)


def bo(seed, grid, weights, budget, goal):
    x = qmc.Sobol(2, scramble=True, seed=seed).random_base2(6)

    def response(settings):
        center, amplitude = settings.T[:, :, None]
        return (0.5 + amplitude) * np.exp(-((grid - center) / 0.13) ** 2)

    curves = response(x)
    target = response(np.array([[0.52, 0.63]]))[0]
    losses = (curves - target) ** 2 @ weights
    kernel = np.exp(-cdist(x, x, 'sqeuclidean') / (2 * 0.25 ** 2))
    for method in ("scalar_ei", "fpca_ei"):
        seen = list(range(8))
        pool = list(range(8, len(x)))
        trace = [[0, losses[seen].min()]]
        for step in range(budget):
            if method == "scalar_ei":
                outputs = losses[seen, None]
            else:
                center = curves[seen].mean(axis=0)
                weighted = (curves[seen] - center) * np.sqrt(weights)
                basis = np.linalg.svd(weighted, full_matrices=False)[2][:5]
                outputs = weighted @ basis.T
            mean = outputs.mean(axis=0)
            cross = kernel[np.ix_(pool, seen)]
            chol = cho_factor(kernel[np.ix_(seen, seen)] + 1e-6 * np.eye(len(seen)))
            mu = mean + cross @ cho_solve(chol, outputs - mean)
            var = 1 - (cross * cho_solve(chol, cross.T).T).sum(axis=1)
            sd = np.sqrt(np.maximum(var, 0))[:, None] * outputs.std(axis=0)
            rng = np.random.default_rng([seed, step])
            z = rng.normal(size=(256, 1, 5))
            draws = mu + sd * z[:, :, :outputs.shape[1]]
            if method == "scalar_ei":
                sampled_loss = draws[:, :, 0]
            else:
                decoded = center + (draws @ basis) / np.sqrt(weights)
                sampled_loss = (decoded - target) ** 2 @ weights
            ei = np.maximum(trace[-1][1] - sampled_loss, 0).mean(axis=0)
            seen.append(pool.pop(int(ei.argmax())))
            trace.append([step + 1, losses[seen].min()])
        yield record(seed, method, goal, trace, seen[8:])


def al(seed, grid, weights, budget, goal):
    rng = np.random.default_rng(seed)
    x = qmc.Sobol(1, scramble=True, seed=seed).random_base2(7).ravel()
    features = np.stack([np.ones_like(x), x, x**2, np.sin(4*x), np.cos(7*x)], axis=1)
    modes = np.stack([np.ones_like(grid), np.sin(np.pi*grid), np.cos(2*np.pi*grid)], axis=1)
    phi = np.einsum('ia,jb->ijab', features, modes).reshape(len(x), len(grid), -1)
    truth = phi @ rng.normal(size=phi.shape[-1])
    noise = 0.02 + 0.06*grid
    observed = truth + noise*rng.normal(size=truth.shape)
    # The scientific target is the area of the response at held-out settings.
    area_features = np.einsum('ija,j->ia', phi[64:], weights)
    metric = area_features.T @ area_features / len(area_features)
    area_truth = truth[64:] @ weights
    masks = [np.arange(len(grid))] + [np.arange(k, len(grid), 4) for k in range(4)]
    costs = [min(1.0, len(mask)/len(grid) + 0.05) for mask in masks]
    for method in ("random_partial", "area_ivr"):
        precision = np.eye(phi.shape[-1])
        rhs = np.zeros(phi.shape[-1])

        def observe(i, mask):
            design = phi[i, mask] / noise[mask, None]
            precision[:] += design.T @ design
            rhs[:] += design.T @ (observed[i, mask] / noise[mask])

        for i in range(8):
            observe(i, masks[0])
        spent = 0.0
        trace = []
        choices = []
        used = np.zeros((64, len(grid)), dtype=bool)
        while True:
            cov = cho_solve(cho_factor(precision), np.eye(len(rhs)))
            mse = np.mean((area_features @ (cov @ rhs) - area_truth)**2)
            trace.append([spent, mse])
            actions = []
            scores = []
            for k, mask in enumerate(masks):
                if spent + costs[k] > budget + 1e-9:
                    continue
                ids = np.flatnonzero(~used[8:, mask].any(axis=1)) + 8
                actions.extend((int(i), k) for i in ids)
                if method == "area_ivr" and len(ids):
                    f = phi[ids][:, mask]
                    cross = f @ cov
                    ft = f.swapaxes(1, 2)
                    gain = np.linalg.solve(cross @ ft + np.diag(noise[mask]**2), cross)
                    scores.extend(((gain @ metric)*cross).sum(axis=(1, 2))/costs[k])
            if not actions:
                break
            index = rng.integers(len(actions)) if method == "random_partial" else np.argmax(scores)
            i, k = actions[index]
            observe(i, masks[k])
            used[i, masks[k]] = True
            choices.append([i, k])
            spent += costs[k]
        yield record(seed, method, goal, trace, choices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--loss-target", type=float, default=0.005)
    parser.add_argument("--area-mse-target", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    goals = (args.loss_target, args.area_mse_target)
    if args.seeds < 1 or not 1 <= args.budget <= 56 or not all(np.isfinite(goals)):
        parser.error("Use positive seeds, budget 1..56 and finite thresholds.")
    grid = np.linspace(0, 1, 33)
    weights = np.ones(len(grid)) / (len(grid) - 1)
    weights[[0, -1]] /= 2
    rows = []
    for seed in range(args.seeds):
        rows.extend(bo(seed, grid, weights, args.budget, goals[0]))
        rows.extend(al(seed, grid, weights, args.budget, goals[1]))
    args.output.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
