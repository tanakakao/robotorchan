"""Compare qLogEI sampling evaluation modes in separate CPU processes."""

import argparse
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.benchmarks.profiling import _peak_rss_bytes
from robotorchan.models import SingleTaskGP
from robotorchan.optim import optimize_acqf


def measure(batch_limit: int | None) -> dict:
    torch.set_num_threads(1)
    seed = 17
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_x = torch.rand(128, 4, generator=generator, dtype=torch.double)
    train_y = -(train_x - 0.65).square().sum(dim=-1, keepdim=True)
    bounds = torch.stack((train_x.new_zeros(4), train_x.new_ones(4)))
    start = perf_counter()
    model = SingleTaskGP(train_x, train_y)
    model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    model.eval()
    fit_seconds = perf_counter() - start
    acquisition = qLogExpectedImprovement(
        model=model,
        best_f=train_y.max(),
        sampler=SobolQMCNormalSampler(torch.Size([64]), seed=seed),
    )
    with torch.no_grad():
        acquisition(train_x[:4].unsqueeze(0))
    rss_before = _peak_rss_bytes()
    times = []
    for _ in range(3):
        start = perf_counter()
        candidate, value = optimize_acqf(
            acquisition,
            bounds,
            q=4,
            optimizer="sobol",
            raw_samples=4096,
            optimizer_options={"batch_limit": batch_limit},
            seed=seed,
        )
        times.append(perf_counter() - start)
    rss_after = _peak_rss_bytes()
    assert candidate.shape == (4, 4)
    assert torch.isfinite(candidate).all() and torch.isfinite(value).all()
    assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()
    return {
        "batch_limit": batch_limit,
        "fit_seconds": fit_seconds,
        "proposal_seconds": times,
        "median_proposal_seconds": statistics.median(times),
        "peak_rss_before_proposal_bytes": rss_before,
        "peak_rss_after_proposal_bytes": rss_after,
        "candidate_storage_bytes": candidate.untyped_storage().nbytes(),
        "score_storage_bytes": value.untyped_storage().nbytes(),
        "candidate": candidate.tolist(),
        "score": value.item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("full", "chunked"))
    args = parser.parse_args()
    if args.worker:
        limit = None if args.worker == "full" else 128
        print(json.dumps(measure(limit), allow_nan=False))
        return
    rows = []
    for mode in ("full", "chunked"):
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", mode]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        rows.append(json.loads(result.stdout))
    full, chunked = rows
    full_candidate = torch.tensor(full["candidate"], dtype=torch.double)
    chunked_candidate = torch.tensor(chunked["candidate"], dtype=torch.double)
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "torch_version": torch.__version__,
                "dtype": "float64",
                "device": "cpu",
                "threads": 1,
                "seed": 17,
                "n_train": 128,
                "d": 4,
                "q": 4,
                "raw_samples": 4096,
                "mc_samples": 64,
                "fit_maxiter": 3,
                "proposal_repeats": 3,
                "rss_scope": "whole process high-water mark; includes imports and model fit",
                "rows": rows,
                "max_candidate_difference": (full_candidate - chunked_candidate).abs().max().item(),
                "absolute_score_difference": abs(full["score"] - chunked["score"]),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
