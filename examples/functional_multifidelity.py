"""Equal-budget curve experiments with distinct fidelity and observation masks."""

import torch

from robotorchan.acquisition.active_learning.functional import (
    CurveKnowledgeGradient,
    qFunctionalVariance,
)
from robotorchan.functional import FunctionalData, coordinate_posterior, make_functional_output_gp


def signal(designs, t):
    x, f = designs.split(1, -1)
    return (
        x * torch.sin(torch.pi * t)
        + 0.25 * torch.cos(2 * torch.pi * t) * x.square()
        + (1 - f) * 0.15 * t
    )


def run(policy):
    t = torch.linspace(0, 1, 9, dtype=torch.double)
    x = torch.linspace(0, 1, 9, dtype=t.dtype)[:, None]
    high = torch.cat((x, torch.ones_like(x)), -1)
    target = signal(t.new_tensor([[0.57, 1.0]]), t)[0]
    full = torch.ones_like(t, dtype=torch.bool)
    coarse = torch.arange(len(t)) % 2 == 0
    partial = torch.arange(len(t)) % 4 == 0
    actions = [(1.0, full, 4), (1.0, partial, 2), (0.25, coarse, 1)]
    history = [(0, 0), (8, 0)]
    budget = 12

    def fit():
        blocks = []
        designs = []
        for i, a in history:
            f, mask, _ = actions[a]
            design = t.new_tensor([[x[i, 0].item(), f]])
            nodes = t[mask]
            block = FunctionalData(nodes, signal(design, nodes))
            if policy == "interpolation" and a == 2:
                # Deliberately naive comparator: count interpolated points as observations.
                block = FunctionalData(t, block.interpolate(t))
            blocks.append(
                FunctionalData(
                    block.grid, block.values, noise_variance=torch.full_like(block.values, 1e-3)
                )
            )
            designs.append(design)
        model = make_functional_output_gp(torch.cat(designs), blocks, data_fidelity=1)
        model.fit(optimizer_kwargs={"options": {"maxiter": 20}})
        return model

    spent = sum(actions[a][2] for _, a in history)
    while spent < budget:
        model = fit()
        choices = []
        for a, (f, mask, cost) in enumerate(actions):
            if cost > budget - spent or (policy == "high" and a != 0):
                continue
            available = [
                i
                for i in range(1, 8)
                if (i, a) not in history and (a == 2 or all(j != i or b == 2 for j, b in history))
            ]
            if not available:
                continue
            candidates = high[available].clone()
            candidates[:, 1] = f
            if policy == "al":
                acq = qFunctionalVariance(
                    model,
                    t,
                    coordinates=True,
                    reference_points=high,
                    X_evaluation_mask=mask[None],
                    noise_variance=1e-3,
                    cost=cost,
                )
            else:
                acq = CurveKnowledgeGradient(
                    model, high, t, target, mask=mask[None], noise_variance=1e-3, cost=cost, seed=17
                )
            with torch.no_grad():
                scores = acq(candidates[:, None])
            best = int(scores.argmax())
            choices.append((scores[best].item(), available[best], a))
        _, i, a = max(choices)
        history.append((i, a))
        spent += actions[a][2]

    model = fit()
    with torch.no_grad():
        p = coordinate_posterior(model, high, t)
        loss = torch.trapezoid((p.mean - target).square() + p.variance, t)
        truth = torch.trapezoid((signal(high, t) - target).square(), t)
        held_out = (high[:-1] + high[1:]) / 2
        error = coordinate_posterior(model, held_out, t).mean - signal(held_out, t)
        return {
            "cost": spent,
            "history": history,
            "rmse": torch.trapezoid(error.square(), t).mean().sqrt().item(),
            "regret": (truth[loss.argmin()] - truth.min()).item(),
        }


if __name__ == "__main__":
    for policy in ("high", "interpolation", "bo", "al"):
        print(policy, run(policy))
