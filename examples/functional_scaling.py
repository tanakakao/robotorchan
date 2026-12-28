"""Measure one CPU configuration per process for comparable peak RSS."""

import argparse
import json
import sys
from time import perf_counter

import torch
from gpytorch.constraints import GreaterThan

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    check_curve_covariance_size,
    iter_curve_marginals,
    make_functional_output_gp,
)
from robotorchan.models import KroneckerMultiTaskGP


def run(method, n, m, c, rank, q, limit, positive_noise=False):
    torch.manual_seed(17)
    grid = torch.linspace(0, 1, m, dtype=torch.double)
    x = torch.linspace(0, 1, n, dtype=grid.dtype)[:, None]
    test = torch.linspace(0.015, 0.985, 16, dtype=grid.dtype)[:, None]
    if method == "exact":
        check_curve_covariance_size((n, m), grid.dtype, limit)
    fit_s = predict_s = error = 0.0
    for channel in range(c):

        def signal(z, channel=channel):
            k = torch.arange(1, 10, dtype=z.dtype)
            return (torch.sin(z * k + channel * 0.1) / k.square()) @ torch.cos(
                torch.pi * k[:, None] * grid
            )

        y = signal(x)
        truth = signal(test)
        start = perf_counter()
        basis = None
        kwargs = {}
        if method in ("exact", "variational"):
            inducing = None
            if method == "variational":
                # Avoid a full training covariance during inducing point allocation.
                inducing = (
                    torch.quasirandom.SobolEngine(2, scramble=True, seed=17).draw(32).double()
                )
            model = make_functional_output_gp(x, FunctionalData(grid, y), inducing_points=inducing)
            kwargs = dict(grid=grid, node_chunk_size=32, max_covariance_bytes=limit)
        else:
            basis = FunctionalBasis.fit_fpca(grid, y, rank)
            if method == "structured":
                model = KroneckerMultiTaskGP(x, basis.transform(y), posterior_mode="exact")
                kwargs = dict(basis=basis)
            else:
                model = make_functional_output_gp(x, FunctionalData(grid, y), basis=basis)
        if method == "variational":
            if positive_noise:
                # Preserve the physical initialization when changing the parameterization.
                noise = model.likelihood.noise.detach().clone()
                model.likelihood.noise_covar.register_constraint("raw_noise", GreaterThan(1e-4))
                model.likelihood.noise = noise
            model.fit(epochs=10, batch_size=256)
        else:
            model.fit(optimizer_kwargs={"options": {"maxiter": 15}})
        fit_s += perf_counter() - start
        start = perf_counter()
        blocks = list(iter_curve_marginals(model, test, chunk_size=q, **kwargs))
        mean = torch.cat([a for a, _ in blocks])
        predict_s += perf_counter() - start
        error += torch.trapezoid((mean - truth).square(), grid).mean().item()
        del model
    peak = None
    if sys.platform.startswith("linux"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return dict(
        method=method,
        n=n,
        m=m,
        c=c,
        rank=rank,
        q=q,
        fit_s=fit_s,
        predict_s=predict_s,
        peak_mib=peak,
        rmse=(error / c) ** 0.5,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("exact", "variational", "basis", "structured"))
    parser.add_argument(
        "--positive-noise", action="store_true", help="Use softplus for variational noise"
    )
    for name, default in (
        ("n", 32),
        ("m", 33),
        ("c", 1),
        ("rank", 2),
        ("q", 4),
        ("limit", 256 * 1024**2),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if min(args.n, args.m, args.c, args.rank, args.q, args.limit) < 1 or args.m < 2:
        parser.error("Choose positive dimensions with at least two nodes.")
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(args))))
