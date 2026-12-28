"""Paired synthetic curve experiments. Run from the repository root."""

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    make_function_to_function_gp,
    make_functional_input_gp,
    make_functional_output_gp,
)
from robotorchan.models import SingleTaskGP
from robotorchan.physics.integral import trapezoid_weights
from robotorchan.reproducibility import environment_provenance

N = 12
POOL = 64


def design(seed, d, size=N + POOL):
    return torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(size, dtype=torch.double)


def moments(model, query):
    model.fit(optimizer_kwargs={"options": {"maxiter": 18}})
    with torch.no_grad():
        posterior = model.posterior(query)
        return posterior.mean, posterior.variance.clamp_min(1e-12)


def error(y, mean, t, var=None):
    delta = (mean - y).square()
    result = dict(
        rmse=torch.trapezoid(delta, t).mean().sqrt().item(), bias=(mean - y).mean().item()
    )
    if var is not None:
        result["coverage"] = (delta <= 1.96**2 * var).double().mean().item()
    return result


def analytic(seed, method, t, budget):
    a, b, c = design(seed, 3).split(1, -1)

    def profile(g):
        return a + b * g + c * torch.sin(torch.pi * g)

    fine = torch.linspace(0, 1, 4097, dtype=t.dtype)
    u = profile(fine)
    y = torch.trapezoid(
        u.square()
        + 0.1 * (b + c * torch.pi * torch.cos(torch.pi * fine)) ** 2
        + torch.exp(-50 * (u - 1) ** 2),
        fine,
    )[:, None]

    def predict(grid):
        x = profile(grid)
        if method == "flat":
            model = SingleTaskGP(x[:N], y[:N])
        elif method == "basis":
            basis = FunctionalBasis.fit_fpca(grid, x[:N], 3)
            x = basis.transform(x)
            model = make_functional_input_gp(x[:N], y[:N], gram=basis.gram)
        else:
            model = make_functional_input_gp(FunctionalData(grid, x[:N]), y[:N])
        return moments(model, x[N:])

    mean, var = predict(t)
    delta = (y[N:] - mean).square()
    return dict(
        rmse=delta.mean().sqrt().item(),
        coverage=(delta <= 1.96**2 * var).double().mean().item(),
        nll=(0.5 * ((2 * torch.pi * var).log() + delta / var)).mean().item(),
        grid_drift=(mean - predict(t[::2])[0]).square().mean().sqrt().item(),
    )


def thermal(seed, method, t, budget):
    x = design(seed, 3)
    basis = FunctionalBasis.piecewise_linear(t, t[[0, len(t) // 2, -1]])
    u = basis.inverse_transform(x)
    y = torch.zeros_like(u)
    decay = math.exp(-5 / (len(t) - 1))
    for j in range(1, len(t)):
        y[:, j] = decay * y[:, j - 1] + (1 - decay) * u[:, j]
    if method == "linear":
        return error(y[N:], x[N:] @ torch.linalg.lstsq(x[:N], y[:N]).solution, t)
    if method == "coordinate":
        # Separable coordinate GP, exact conditioning on the Cartesian training grid.
        k = rbf(x, x[:N])
        h = rbf(t[:, None], t[:, None], 0.15)
        eig, v = torch.linalg.eigh(h)
        systems = eig[:, None, None] * k[:N] + 1e-5 * torch.eye(N, dtype=t.dtype)
        weights = torch.linalg.solve(systems, (y[:N] @ v).T.unsqueeze(-1)).squeeze(-1)
        return error(y[N:], (k[N:] @ weights.T * eig) @ v.T, t)
    gp = make_function_to_function_gp(
        FunctionalData(t, u[:N]),
        FunctionalData(t, y[:N]),
        input_basis=basis,
        output_basis=FunctionalBasis.fit_fpca(t, y[:N], 3),
    )
    mean, var = moments(gp, u[N:])
    return error(y[N:], mean, t, var)


def vibration(seed, method, t, budget):
    x = design(seed, 1)

    def peak(center):
        return 1 / (1 + ((t - center) / 0.075) ** 2)

    reference = peak(0.3 + 0.25 * x)
    y = peak(0.3 + 0.25 * x + 0.04 * torch.sin(5 * x)) + 0.2 * peak(0.8 - x * 0.1)
    mean, var = reference[N:], None
    if method != "physics":
        train = (y - reference if method == "residual" else y)[:N]
        gp = make_functional_output_gp(
            x[:N], FunctionalData(t, train), basis=FunctionalBasis.fit_fpca(t, train, 6)
        )
        mean, var = moments(gp, x[N:])
        if method == "residual":
            mean = mean + reference[N:]
    out = error(y[N:], mean, t, var)
    band = (t >= 0.25) & (t <= 0.65)
    return dict(
        out,
        peak_hz=100 * (t[mean.argmax(1)] - t[y[N:].argmax(1)]).abs().mean().item(),
        band_ise=torch.trapezoid((mean - y[N:])[:, band].square(), t[band]).mean().item(),
    )


def rbf(x, z, length=0.35):
    return torch.exp(-0.5 * torch.cdist(x, z).square() / length**2)


def gp(x, y, z):
    # Independent outputs with shared fixed covariance and constant empirical mean.
    k = rbf(x, x) + 1e-5 * torch.eye(len(x), dtype=x.dtype)
    cross = rbf(x, z)
    w = torch.linalg.solve(k, cross)
    mean = y.mean(0)
    return mean + w.T @ (y - mean), (1 - (w * cross).sum(0)).clamp_min(0)[:, None].sqrt() * y.std(0)


def spectrum(x, t):
    a, b = x.split(1, -1)
    return torch.exp(-((t - 0.2 - 0.35 * a) / (0.09 + 0.05 * b)).square()) + 0.6 * torch.exp(
        -((t - 0.75 - 0.1 * b) / 0.09).square()
    )


def objective_data(seed, t, case):
    x = design(seed, 3 if case == "firing" else 2)
    if case == "firing":
        # Kelvin, 30 min segments. Negative utility is minimized.
        basis = FunctionalBasis.piecewise_linear(t, t[[0, len(t) // 2, -1]])
        temp = 800 + 400 * basis.inverse_transform(x)
        rate = torch.exp(-7000 / temp)
        energy = torch.trapezoid((temp - 800) / 400, t)
        feasible = (
            (temp.amax(1) <= 1180) & (400 * x.diff(dim=1).abs().amax(1) <= 300) & (energy <= 0.75)
        )
        return x, temp, -torch.trapezoid(rate, t) * 1000, energy, feasible
    curves = spectrum(x, t)
    target = spectrum(t.new_tensor([[0.52, 0.63]]), t)
    loss = torch.trapezoid((curves - target).square(), t)
    return x, curves, loss, x.square().mean(1), (curves - target).abs().amax(1) <= 0.85


def optimize(seed, method, t, budget, case):
    x, y, loss, energy, ok = objective_data(seed, t, case)
    multi = case == "pareto"
    firing = case == "firing"
    if case == "inverse":
        ok = torch.ones_like(ok)
    inputs = (y - 800) * trapezoid_weights(t).sqrt() / 400 if method == "profile" else x
    seen = list(range(N))
    remaining = list(range(N, len(x)))
    hv = Hypervolume(t.new_tensor([-1.0, -1.0]))

    def volume(values):
        return hv.compute(-values[is_non_dominated(-values)])

    def incumbent():
        valid = [i for i in seen if ok[i]]
        if not valid:
            return 0.0 if multi else 1.0
        if multi:
            return volume(torch.stack((loss[valid], energy[valid]), 1))
        return loss[valid].min().item()

    trace = [incumbent()]
    for step in range(budget):
        pool = [i for i in remaining if not firing or ok[i]]
        if not pool:
            raise ValueError("Exhausted feasible pool")
        if method == "sobol":
            choice = pool[0]
        else:
            train = loss[seen, None]
            if method in ("independent", "fpca"):
                train = y[seen]
                if method == "fpca":
                    basis = FunctionalBasis.fit_fpca(t, train, 5)
                    train = basis.transform(train)
            mu, sd = gp(inputs[seen], train, inputs[pool])
            if method in ("independent", "fpca"):
                draws = torch.randn(
                    (64, 1, train.size(1)),
                    generator=torch.Generator().manual_seed(seed * 100 + step),
                    dtype=t.dtype,
                )
                samples = mu + draws * sd
                if method == "fpca":
                    samples = basis.inverse_transform(samples)
                scores = torch.trapezoid(
                    (samples - spectrum(t.new_tensor([[0.52, 0.63]]), t)).square(), t
                )
                criterion = -(trace[-1] - scores).relu().mean(0)
            else:
                criterion = (mu - 1.5 * sd).flatten()
            if multi:
                margin = (y[seen] - spectrum(t.new_tensor([[0.52, 0.63]]), t)).abs().amax(
                    1, keepdim=True
                ) - 0.85
                pred, unc = gp(x[seen], margin, x[pool])
                penalty = (pred - unc).flatten().relu() * 2
                if method == "hypervolume":
                    front = torch.stack((loss[seen], energy[seen]), 1)[ok[seen]]
                    gains = [
                        volume(torch.cat((front, torch.stack((v.clamp_min(0), energy[i]))[None])))
                        for v, i in zip(criterion, pool, strict=True)
                    ]
                    criterion = -t.new_tensor(gains)
                else:
                    criterion = criterion + 0.1 * energy[pool]
                criterion = criterion + penalty
            choice = pool[criterion.argmin().item()]
        remaining.remove(choice)
        seen.append(choice)
        trace.append(incumbent())
    return dict(
        trace=trace,
        indices=seen,
        cost=float(budget),
        violations=(~ok[seen]).double().mean().item(),
        **{"hypervolume" if multi else "best": trace[-1]},
    )


def learning(seed, method, t, budget):
    # Finite-feature GP. Rank-one updates make partial measurement costs explicit.
    x = design(seed, 1, N + POOL * 2)
    modes = torch.stack(
        [torch.ones_like(t), torch.sin(torch.pi * t), torch.cos(2 * torch.pi * t)], 1
    )
    features = torch.cat([torch.ones_like(x), x, x**2, torch.sin(4 * x), torch.cos(7 * x)], 1)
    phi = torch.einsum("ia,jb->ijab", features, modes).flatten(2)
    gen = torch.Generator().manual_seed(seed)
    truth = phi @ torch.randn(phi.size(-1), generator=gen, dtype=t.dtype)
    noise = 0.02 + 0.06 * t
    obs = truth + noise * torch.randn(truth.shape, generator=gen, dtype=t.dtype)
    cov = torch.eye(phi.size(-1), dtype=t.dtype)
    mean = t.new_zeros(phi.size(-1))

    def update(i, mask):
        nonlocal mean, cov
        f = phi[i, mask]
        cross = f @ cov
        gain = torch.linalg.solve(cross @ f.T + torch.diag(noise[mask].square()), cross)
        mean = mean + gain.T @ (obs[i, mask] - f @ mean)
        cov = cov - cross.T @ gain
        cov = (cov + cov.T) / 2

    full = torch.ones_like(t, dtype=torch.bool)
    for i in range(N):
        update(i, full)
    ref = phi[-POOL:]
    candidates = phi[N : N + POOL]
    weights = torch.ones_like(t)
    weights[[0, -1]] = 0.5
    weights /= len(t) - 1
    metric = torch.einsum("ija,ijb,j->ab", ref, ref, weights) / POOL
    before = (metric * cov).sum()
    masks = [full]
    if method == "partial":
        masks.extend([torch.arange(len(t)) % 4 == j for j in range(4)])
    used = torch.zeros(POOL, len(t), dtype=torch.bool)
    spent = 0.0
    actions = []
    while spent < budget - 1e-9:
        best = None
        for j, mask in enumerate(masks):
            cost = min(1.0, mask.sum().item() / len(t) + 0.05)
            if spent + cost > budget + 1e-9:
                continue
            f = candidates[:, mask]
            cross = f @ cov
            if method == "random":
                score = torch.rand(POOL, generator=gen)
            elif method == "local":
                score = (cross * f).sum(-1) @ weights
            else:
                gain = torch.linalg.solve(cross @ f.mT + torch.diag(noise[mask] ** 2), cross)
                score = ((gain @ metric) * cross).sum((1, 2)) / cost
            score[used[:, mask].any(1)] = -torch.inf
            i = int(score.argmax())
            if score[i].isfinite() and (best is None or score[i] > best[0]):
                best = (score[i], i, j, cost)
        if best is None:
            break
        _, i, j, cost = best
        update(N + i, masks[j])
        used[i, masks[j]] = True
        actions.append([i, j])
        spent += cost
    var = ((ref @ cov) * ref).sum(-1)
    delta = (ref @ mean - truth[-POOL:]).square()
    return dict(
        imse=(delta @ weights).mean().item(),
        variance_drop=(before - (metric * cov).sum()).item(),
        coverage=(delta <= 1.96**2 * var).double().mean().item(),
        cost=spent,
        actions=actions,
    )


def fidelity(seed, method, t, budget):
    x = design(seed, 2, N + POOL + budget * 4)
    y = spectrum(x, t)
    target = spectrum(t.new_tensor([[0.52, 0.63]]), t)
    high = N + (budget if method == "fine" else budget // 2)
    test = x[-POOL:]
    pred, _ = gp(x[:high], y[:high], test)
    if method != "fine":
        count = (N + budget - high) * 4
        low = x[high : high + count]

        def coarse(z):
            g = t[::4]
            return FunctionalData(g, spectrum(z, g) + 0.08 * z[:, :1] * g).interpolate(t)[..., 0]

        if method == "interpolate":
            pred, _ = gp(torch.cat((x[:high], low)), torch.cat((y[:high], coarse(low))), test)
        else:
            # Calibrate the cheap emulator on the same high-fidelity settings.
            cheap, _ = gp(low, coarse(low), torch.cat((x[:high], test)))
            correction, _ = gp(x[:high], y[:high] - cheap[:high], test)
            pred = cheap[high:] + correction
    actual = torch.trapezoid((y[-POOL:] - target).square(), t)
    choice = torch.trapezoid((pred - target).square(), t).argmin()
    return dict(
        **error(y[-POOL:], pred, t),
        cost=float(budget),
        regret=(actual[choice] - actual.min()).item(),
    )


CASES = {
    "analytic": (analytic, "flat basis kernel"),
    "thermal": (thermal, "linear coefficient coordinate"),
    "vibration": (vibration, "physics residual basis"),
    "inverse": (optimize, "scalar independent fpca"),
    "firing": (optimize, "sobol controls profile"),
    "pareto": (optimize, "scalarization hypervolume"),
    "learning": (learning, "random local global partial"),
    "fidelity": (fidelity, "fine interpolate joint"),
}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case"], row["method"], row["nodes"]].append(row)
    output = []
    for (case, method, nodes), group in groups.items():
        good = [r for r in group if "failure" not in r]
        metrics = {}
        if good:
            for key, value in good[0].items():
                if isinstance(value, float):
                    values = [r[key] for r in good]
                    metrics[key] = [
                        statistics.mean(values),
                        statistics.median(values),
                        statistics.stdev(values) if len(values) > 1 else None,
                    ]
        output.append(
            dict(
                case=case,
                method=method,
                nodes=nodes,
                success=len(good),
                failures=len(group) - len(good),
                metrics=metrics,
            )
        )
    return output


def run(seeds, grids, budget, cases):
    rows = []
    for m in grids:
        t = torch.linspace(0, 1, m, dtype=torch.double)
        for case in cases:
            fn, methods = CASES[case]
            for seed in range(seeds):
                for method in methods.split():
                    torch.manual_seed(seed)
                    row = dict(case=case, method=method, nodes=m, seed=seed)
                    start = time.perf_counter()
                    try:
                        result = fn(seed, method, t, budget, *([case] if fn is optimize else []))
                        json.dumps(result, allow_nan=False)
                        row.update(result)
                    except Exception as exc:
                        row["failure"] = repr(exc)
                        print(row, file=sys.stderr)
                    row["seconds"] = time.perf_counter() - start
                    rows.append(row)
            print(m, case, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--grids", nargs="+", type=int, default=[33, 65, 129])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.seeds < 1
        or not 1 <= args.budget <= 20
        or any(m < 9 or (m - 1) % 4 for m in args.grids)
    ):
        parser.error("Use positive seeds, budget 1..20 and 4k+1 nodes with k>=2")
    torch.set_num_threads(1)
    records = run(args.seeds, args.grids, args.budget, args.cases)
    peak = None
    if sys.platform == "linux":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    args.output.write_text(
        json.dumps(
            dict(
                environment=environment_provenance(),
                budget=args.budget,
                peak_mib=peak,
                records=records,
                summary=summarize(records),
            ),
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    if any("failure" in r for r in records):
        sys.exit(1)
