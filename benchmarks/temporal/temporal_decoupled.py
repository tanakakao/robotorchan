"""Cost-matched future prediction with delayed, partially observed fidelities."""

import argparse
import json

import torch

from robotorchan.acquisition.decoupled import qDecoupledExpectedPredictiveInformationGain
from robotorchan.acquisition.temporal_decoupled import TemporalDecoupledInformationGain
from robotorchan.models.temporal.decoupled import make_temporal_decoupled_model
from robotorchan.optim.temporal_decoupled import optimize_temporal_decoupled
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory
from robotorchan.workflow.cost_budget import CostBudget

METHODS = ("coupled_high", "cost_aware", "deadline_aware")


def run(seed, deadline, method):
    """Select one affordable batch, then refit on observations arriving by deadline."""
    rng = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 0.4, 8, dtype=torch.double)
    x = torch.rand(len(t), generator=rng, dtype=t.dtype)
    fidelity = t.new_tensor([0.5, 1.0] * 4)
    X = torch.stack((t, x, fidelity), -1)
    costs = X.new_tensor([[1, 2], [2, 4]])
    delays = X.new_tensor([0.05, 0.2])

    def truth(z):
        clock, design, level = z.unbind(-1)
        return torch.stack(
            (
                torch.sin(5 * design - 2 * clock) + (1 - level) * design,
                torch.cos(4 * design + clock) - (1 - level) * design,
            ),
            -1,
        )

    def arrival(z):
        return z[..., 0, None] + delays

    Y = truth(X)
    mask = torch.ones_like(Y, dtype=torch.bool)
    history = TemporalEvaluationHistory(
        X=X,
        Y=Y,
        mask=mask,
        start_times=t,
        end_times=t,
        arrival_times=t[:, None].expand_as(Y),
        costs=costs[(fidelity == 1).long()],
    )
    grid = torch.linspace(0, 1, 11, dtype=t.dtype)
    target = torch.stack((torch.full_like(grid, 0.9), grid, torch.ones_like(grid)), -1)

    def fit(archive, clock):
        model = make_temporal_decoupled_model(archive, decision_time=clock, fidelity_dims=(2,))
        for member in model.models:
            member.fit(optimizer_kwargs={"options": {"maxiter": 3}})
        return model.eval()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = fit(history, 0.5)
        masks = torch.tensor([[True, False], [False, True], [True, True]])
        base = qDecoupledExpectedPredictiveInformationGain(
            model, target, masks[:1], X.new_tensor([0.01, 0.01])
        )
        acq = base
        if method == "deadline_aware":
            acq = TemporalDecoupledInformationGain(
                base, history, decision_time=0.5, deadline=deadline, arrival=arrival
            )
        budget = CostBudget(6.0)
        candidate, paid, _, cost = optimize_temporal_decoupled(
            acq,
            X.new_tensor([[0, 0, 0.5], [1, 1, 1]]),
            masks[-1:] if method == "coupled_high" else masks,
            decision_time=0.5,
            evaluation_time=0.6,
            fidelity_dim=2,
            fidelity_levels=X.new_tensor([1.0] if method == "coupled_high" else [0.5, 1.0]),
            output_costs=costs[1:] if method == "coupled_high" else costs,
            budget=budget,
            optimizer="sobol",
            raw_samples=8,
            optimizer_options={"num_samples": 8},
            seed=seed,
        )
        budget.reserve("selected", cost.item())
        budget.settle("selected", cost.item())
        values = truth(candidate).masked_fill(~paid, torch.nan)
        timely = paid & (arrival(candidate) <= deadline)
        updated = TemporalEvaluationHistory(
            X=torch.cat((X, candidate)),
            Y=torch.cat((Y, values)),
            mask=torch.cat((mask, paid)),
            start_times=torch.cat((t, candidate[:, 0])),
            end_times=torch.cat((t, candidate[:, 0])),
            arrival_times=torch.cat((history.arrival_times, arrival(candidate))),
            costs=torch.cat((history.costs, paid.to(X) * costs[(candidate[:, 2] == 1).long()])),
        )
        terminal = fit(updated, deadline)
        with torch.no_grad():
            before = model.posterior(target)
            after = terminal.posterior(target)
            error = after.mean - truth(target)
            rmse = error.square().mean().sqrt()
    return {
        "seed": seed,
        "deadline": deadline,
        "method": method,
        "budget": 6.0,
        "cost": budget.spent,
        "paid_outputs": int(paid.sum()),
        "timely_outputs": int(timely.sum()),
        "fidelity": float(candidate[0, 2]),
        "rmse": float(rmse),
        "initial_rmse": float((before.mean - truth(target)).square().mean().sqrt()),
        "mean_variance": float(after.variance.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="10,11,12")
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for deadline in (0.7, 0.85):
            for method in METHODS:
                print(json.dumps(run(seed, deadline, method), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
