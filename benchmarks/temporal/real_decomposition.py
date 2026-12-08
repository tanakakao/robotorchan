"""Decompose observed household power into additive latent GP components."""

import argparse
import csv
import json
from pathlib import Path

import torch
from household_power import load_archive

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.decomposition import additive_component_posterior
from robotorchan.temporal.kernels import make_temporal_kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, power = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / "power_components.csv").open("w", newline="") as stream,
        (args.output / "power_decomposition.jsonl").open("w") as summary,
    ):
        writer = csv.writer(stream)
        writer.writerow(
            [
                "start_hour",
                "method",
                "hour",
                "split",
                "observed",
                "baseline",
                "trend",
                "seasonal",
                "residual",
                "total",
                "trend_sd",
                "seasonal_sd",
                "residual_sd",
            ]
        )
        for start in (24 * 30, 24 * 180, 24 * 365):
            y = power[start : start + 216]
            x = torch.arange(len(y), dtype=y.dtype)[:, None] / 24
            valid = torch.isfinite(y[:168])
            for method in ("periodic", "locally_periodic"):
                kernel = (
                    make_temporal_kernel("linear")
                    + make_temporal_kernel(method, period_length=1.0)
                    + make_temporal_kernel("matern", lengthscale=0.2)
                )
                model = SingleTaskGP(x[:168][valid], y[:168][valid, None], covar_module=kernel)
                model.fit(optimizer_kwargs={"options": {"maxiter": 8}})
                model.eval()
                with torch.no_grad():
                    p = additive_component_posterior(model, x)
                    native = model.posterior(x)
                    torch.testing.assert_close(p.total_mean, native.mean.squeeze(-1))
                    sd = p.variance.clamp_min(0).sqrt()
                    heldout = torch.isfinite(y[168:])
                    error = p.total_mean[168:][heldout] - y[168:][heldout]
                    rmse = float(error.square().mean().sqrt()) if len(error) else None
                    for i in range(len(y)):
                        writer.writerow(
                            [
                                start,
                                method,
                                i,
                                "train" if i < 168 else "test",
                                float(y[i]) if torch.isfinite(y[i]) else "",
                                float(p.baseline[i]),
                                *p.mean[:, i].tolist(),
                                float(p.total_mean[i]),
                                *sd[:, i].tolist(),
                            ]
                        )
                    summary.write(
                        json.dumps(
                            {
                                "start_hour": start,
                                "method": method,
                                "count": len(error),
                                "rmse": rmse,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )


if __name__ == "__main__":
    main()
