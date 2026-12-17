"""Compare posterior safety screening under time-varying constraints."""

import argparse
import json
import time

import torch

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.safety.temporal import optimize_temporal_safe_acqf
from robotorchan.semantics.constraints import ContinuousConstraint

METHODS = ("ucb", "screen_beta1", "screen_beta4")


def run(seed, scenario, method):
    """Charge every decision opportunity, including abstention on search failure."""
    rng = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 0.25, 8, dtype=torch.double)
    X = torch.stack((t, 0.5 * torch.rand(len(t), generator=rng, dtype=t.dtype)), -1)
    times = torch.linspace(0.35, 0.85, 6, dtype=t.dtype)
    bounds = X.new_tensor([[0, 0], [1, 1]])

    def boundary(clock):
        if scenario == "drift":
            return 0.75 - 0.4 * clock
        return torch.where(clock < 0.55, torch.full_like(clock, 0.65), torch.full_like(clock, 0.3))

    def truth(z):
        clock, x = z.unbind(-1)
        return torch.stack((1 - (x - 0.85).square(), x - boundary(clock)), -1)

    Y = truth(X)
    arrivals = t.clone()
    records = []
    started = time.perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for i, clock in enumerate(times):
            ready = arrivals <= clock
            models = []
            for j in range(2):
                y = Y[ready, j : j + 1]
                model = make_dynamic_gp(
                    X[ready], y, decision_time=float(clock), train_Yvar=torch.full_like(y, 0.001)
                )
                model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
                models.append(model.eval())
            acq = make_dynamic_acquisition(models[0])
            options = dict(
                decision_time=float(clock), target_time=float(clock), raw_samples=32, seed=seed + i
            )
            try:
                if method == "ucb":
                    candidate, _ = optimize_acqf_at_time(acq, bounds, optimizer="sobol", **options)
                else:
                    candidate, _ = optimize_temporal_safe_acqf(
                        acq,
                        models[1],
                        bounds,
                        [ContinuousConstraint(output=0, threshold=0.0)],
                        beta=1.0 if method == "screen_beta1" else 4.0,
                        **options,
                    )
            except ValueError as exc:
                if method == "ucb" or "no feasible" not in str(exc).lower():
                    raise
                records.append({"x": None, "violation": None, "utility": 0.0})
                continue
            candidate = candidate.detach()
            outcome = truth(candidate)
            X = torch.cat((X, candidate))
            Y = torch.cat((Y, outcome))
            arrivals = torch.cat((arrivals, (clock + 0.1).reshape(1)))
            violation = max(0.0, float(outcome[0, 1]))
            records.append(
                {
                    "x": float(candidate[0, 1]),
                    "violation": violation,
                    "utility": float(outcome[0, 0]) if violation == 0 else 0.0,
                }
            )
    launched = [r for r in records if r["x"] is not None]
    violations = sum(r["violation"] > 0 for r in launched)
    return {
        "seed": seed,
        "scenario": scenario,
        "method": method,
        "opportunities": len(times),
        "launched": len(launched),
        "abstentions": len(times) - len(launched),
        "violations": violations,
        "violation_rate": violations / len(launched) if launched else None,
        "total_violation": sum(r["violation"] for r in launched),
        "mean_feasible_utility": sum(r["utility"] for r in records) / len(times),
        "elapsed_seconds": time.perf_counter() - started,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="10,11,12")
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for scenario in ("drift", "jump"):
            for method in METHODS:
                print(json.dumps(run(seed, scenario, method), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
