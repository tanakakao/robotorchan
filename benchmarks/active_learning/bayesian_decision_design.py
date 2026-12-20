"""Exact finite decision-design pilot with common terminal utility and costs."""

import json

import torch
from torch.distributions import Categorical, Independent

from robotorchan.acquisition import (
    RobustExperimentalDesign,
    qExpectedValueOfSampleInformation,
    qGoalOrientedInformationGain,
    qTwoStageExpectedValueOfSampleInformation,
)


def run():
    # Four states: branch and within-branch bit; terminal actions guess the state.
    particles = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    designs = particles.new_tensor([[[0.0]], [[1.0]], [[2.0]]])
    branch, bit = particles.mT
    observations = torch.stack((branch, (1 - branch) * bit, branch * bit)).long()
    utilities = torch.eye(4, dtype=particles.dtype)
    base = particles.new_full((1, 4, 1), 0.5)
    costs = particles.new_full((3,), 0.1)

    def likelihood(X, theta):
        branch, bit = theta[:, :1], theta[:, 1:]
        code = X[..., 0].unsqueeze(-2)
        prob = torch.where(
            code == 0, branch, torch.where(code == 1, (1 - branch) * bit, branch * bit)
        )
        return Independent(Categorical(logits=torch.stack(((1 - prob).log(), prob.log()), -1)), 1)

    def sampler(dist, noise):
        return (noise < dist.base_dist.probs[..., 1]).long()

    priors = particles.new_tensor([[0.25, 0.25, 0.25, 0.25], [0.1, 0.1, 0.4, 0.4]])
    nominal = priors[0]

    def evsi(weights):
        return qExpectedValueOfSampleInformation(
            likelihood, sampler, particles, base, weights=weights, utilities=utilities
        )

    def adaptive(weights):
        return qTwoStageExpectedValueOfSampleInformation(
            likelihood,
            sampler,
            particles,
            base,
            designs,
            base,
            weights=weights,
            utilities=utilities,
            followup_costs=costs,
        )

    goal = qGoalOrientedInformationGain(
        likelihood, sampler, particles, base, groups=particles[:, 0].long()
    )
    robust = RobustExperimentalDesign([adaptive(weights) for weights in priors])
    choices = {
        "goal_oriented": int(goal(designs).argmax()),
        "greedy_evsi": int(evsi(nominal)(designs).argmax()),
        "two_stage": int(adaptive(nominal)(designs).argmax()),
        "robust_two_stage": int(robust(designs).argmax()),
    }

    # All policies use the same nominal-prior optimal continuation rule.
    def continuation(first, outcome):
        mass = nominal * (observations[first] == outcome)
        values = [mass.max()]
        for second in range(3):
            value = sum((mass * (observations[second] == y)).max() for y in (0, 1))
            value -= costs[second] * mass.sum()
            values.append(value)
        return int(torch.stack(values).argmax()) - 1

    def evaluate(first, weights):
        value = weights.new_zeros(())
        spent = weights.new_zeros(())
        for y in (0, 1):
            mask = observations[first] == y
            mass = weights * mask
            second = continuation(first, y)
            if second < 0:
                action = int((nominal * mask).argmax())
                value += mass[action]
            else:
                spent += costs[second] * mass.sum()
                for z in (0, 1):
                    joint = mask & (observations[second] == z)
                    action = int((nominal * joint).argmax())
                    value += (weights * joint)[action]
        return torch.stack((value, spent, value - spent))

    reference = torch.stack([evaluate(first, nominal)[2] for first in range(3)])
    torch.testing.assert_close(adaptive(nominal)(designs), reference - nominal.max())
    for scenario, weights in enumerate(priors):
        for method, first in choices.items():
            value, spent, net = evaluate(first, weights).tolist()
            yield {
                "scenario": scenario,
                "method": method,
                "first_design": first,
                "terminal_accuracy": value,
                "followup_cost": spent,
                "net_utility": net,
            }
        random_values = torch.stack([evaluate(first, weights) for first in range(3)])
        value, spent, net = random_values.mean(0).tolist()
        yield {
            "scenario": scenario,
            "method": "uniform_random_first",
            "first_design": None,
            "terminal_accuracy": value,
            "followup_cost": spent,
            "net_utility": net,
        }


if __name__ == "__main__":
    for row in run():
        print(json.dumps(row, allow_nan=False))
