"""Repeated Gaussian tail experiments with known exact probabilities."""

import json

import torch
from torch.distributions import Normal

from robotorchan.uq import threshold_probability


def run():
    zero = torch.tensor(0.0, dtype=torch.double)
    target = Normal(zero, zero + 1)
    rows = []
    for threshold in (2.0, 4.0):
        truth = float(torch.special.ndtr(zero - threshold))
        for shift in (None, 0.0, 2.0, 4.0, 6.0):
            proposal = None if shift is None else Normal(zero + shift, zero + 1)
            for seed in range(32):
                result = threshold_probability(
                    lambda x: x[:, 0],
                    target,
                    threshold,
                    4096,
                    seed=seed,
                    proposal=proposal,
                )
                lower, upper = map(float, result.confidence_interval)
                rows.append(
                    {
                        "threshold": threshold,
                        "proposal_shift": shift,
                        "seed": seed,
                        "truth": truth,
                        "estimate": float(result.probability),
                        "standard_error": float(result.standard_error),
                        "covered": lower <= truth <= upper,
                        "interval_width": upper - lower,
                        "ess": float(result.effective_sample_size),
                    }
                )
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
