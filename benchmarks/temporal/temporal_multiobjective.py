"""Paired constrained dynamic multiobjective BO on a moving feasible region."""

import argparse
import json
import time

import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

from robotorchan.acquisition.temporal_multiobjective import make_temporal_logehvi
from robotorchan.benchmarks.temporal_al import RandomUtility
from robotorchan.models.temporal.multiobjective import make_dynamic_model_list
from robotorchan.optim.temporal_active import run_temporal_al

METHODS = ("random", "unconstrained", "constrained")


def run(seed, delay, method, rounds=4):
    """Evaluate same-time true feasible hypervolume and constraint violation."""
    rng = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 0.25, 8, dtype=torch.double)
    X = torch.stack((t, torch.rand(len(t), generator=rng, dtype=t.dtype)), -1)
    grid = torch.linspace(0, 1, 101, dtype=t.dtype)
    ref = X.new_tensor([-0.1, -0.1])
    hv = Hypervolume(ref)
    times = torch.linspace(0.35, 0.85, rounds, dtype=t.dtype)

    def truth(z):
        clock, u = z.unbind(-1)
        return torch.stack(
            (1 - (u - clock).square(), 1 - (u - 0.85).square(), u - (0.8 - 0.5 * clock)),
            -1,
        )

    def fit_model(x, y, clock):
        model = make_dynamic_model_list(
            x, y, decision_time=clock, train_Yvar=torch.full_like(y, 0.001)
        )
        for member in model.models:
            member.fit(optimizer_kwargs={"options": {"maxiter": 3}})
        return model.eval()

    def acquisition(model, clock, target, pending):
        if method == "random":
            return RandomUtility(model)
        reference = torch.stack((grid.new_full(grid.shape, target), grid), -1)
        return make_temporal_logehvi(
            model,
            reference[::10],
            ref,
            target_time=target,
            objective_indices=[0, 1],
            constraint_indices=[2] if method == "constrained" else [],
            mc_samples=16,
            seed=seed,
        )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        started = time.perf_counter()
        result = run_temporal_al(
            X,
            truth(X),
            X.new_tensor([[0, 0], [1, 1]]),
            decision_times=times,
            target_times=times,
            available_times=times + delay,
            initial_available_times=t,
            fit_model=fit_model,
            make_acquisition=acquisition,
            evaluate=truth,
            num_candidates=16,
            seed=seed,
        )
        elapsed = time.perf_counter() - started

    gaps = []
    feasible_hv = []
    for i, clock in enumerate(times):
        # Compare a single selected design to the best feasible single design
        # at the same time, not to the hypervolume of an entire Pareto front.
        candidates = truth(torch.stack((torch.full_like(grid, clock), grid), -1))
        volumes = (candidates[:, :2] - ref).clamp_min(0).prod(-1)
        oracle = volumes[candidates[:, 2] <= 0].max().item()
        outcome = result.outcomes[i]
        volume = hv.compute(outcome[outcome[:, 2] <= 0, :2])
        feasible_hv.append(volume)
        # The finite oracle grid can undershoot a continuous optimum.
        gaps.append(max(0.0, oracle - volume))
    violation = result.outcomes[..., 2].clamp_min(0)
    return {
        "seed": seed,
        "delay": delay,
        "method": method,
        "rounds": rounds,
        "mean_feasible_hv": sum(feasible_hv) / rounds,
        "mean_grid_hv_gap": sum(gaps) / rounds,
        "violation_rate": float((violation > 0).double().mean()),
        "total_violation": float(violation.sum()),
        "elapsed_seconds": elapsed,
        "feasible_hv_curve": feasible_hv,
        "grid_hv_gap_curve": gaps,
        "selected_x": result.candidates[:, 0, 1].tolist(),
        "training_counts": result.training_counts.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="10,11,12")
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for delay in (0.0, 0.2):
            for method in METHODS:
                print(json.dumps(run(seed, delay, method), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
