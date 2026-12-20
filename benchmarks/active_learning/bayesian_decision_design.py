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


def run_discriminating():
    """Compare distinct first-design choices against exact finite enumeration."""
    particles = torch.arange(5, dtype=torch.double).unsqueeze(-1)
    observations = torch.tensor(
        [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 1, 0, 0], [1, 1, 1, 0, 0]]
    )
    designs = torch.arange(4, dtype=torch.double).reshape(-1, 1, 1)
    nominal = particles.new_tensor([0.35, 0.25, 0.2, 0.15, 0.05])
    shifted = particles.new_tensor([1, 1, 2, 2, 1]) / 7
    base = particles.new_full((1, 5, 1), 0.5)
    utilities = torch.eye(5, dtype=particles.dtype)
    costs = particles.new_full((4,), 0.07)

    def likelihood(X, theta):
        codes = X[..., 0].long()
        probs = observations[codes.unsqueeze(-2), theta[:, 0].long().unsqueeze(-1)].to(X)
        logits = torch.stack(((1 - probs).log(), probs.log()), dim=-1)
        return Independent(Categorical(logits=logits), 1)

    def sampler(dist, noise):
        return (noise < dist.base_dist.probs[..., 1]).long()

    def greedy(weights):
        return qExpectedValueOfSampleInformation(
            likelihood, sampler, particles, base, weights=weights, utilities=utilities
        )

    adaptive = qTwoStageExpectedValueOfSampleInformation(
        likelihood,
        sampler,
        particles,
        base,
        designs,
        base,
        weights=nominal,
        utilities=utilities,
        followup_costs=costs,
    )
    robust = RobustExperimentalDesign([greedy(nominal), greedy(shifted)])

    def exact_one(weights):
        return torch.stack(
            [sum((weights * (row == y)).max() for y in (0, 1)) for row in observations]
        )

    def exact_two():
        scores = []
        for row in observations:
            value = nominal.new_zeros(())
            for y in (0, 1):
                mass = nominal * (row == y)
                stop = mass.max()
                followup = exact_one(mass) - costs * mass.sum()
                value += torch.maximum(stop, followup.max())
            scores.append(value)
        return torch.stack(scores)

    one = exact_one(nominal)
    two = exact_two()
    torch.testing.assert_close(greedy(nominal)(designs), one - nominal.max())
    torch.testing.assert_close(adaptive(designs), two - nominal.max())
    shifted_one = exact_one(shifted)
    robust_reference = torch.minimum(one - nominal.max(), shifted_one - shifted.max())
    torch.testing.assert_close(robust(designs), robust_reference)
    greedy_index = int(greedy(nominal)(designs).argmax())
    adaptive_index = int(adaptive(designs).argmax())
    robust_index = int(robust(designs).argmax())
    assert greedy_index == 0 and adaptive_index == 1 and robust_index == 2

    for method, index in (("greedy_evsi", greedy_index), ("two_stage", adaptive_index)):
        yield {
            "problem": "lookahead",
            "method": method,
            "first_design": index,
            "one_stage_accuracy": one[index].item(),
            "two_stage_net_utility": two[index].item(),
        }

    # For robustness, use a fixed nominal-prior terminal rule under both true priors.
    def fixed_rule_accuracy(index, weights):
        result = weights.new_zeros(())
        for y in (0, 1):
            mask = observations[index] == y
            action = int((nominal * mask).argmax())
            result += (weights * mask)[action]
        return result.item()

    for method, index in (("greedy_evsi", greedy_index), ("robust_evsi", robust_index)):
        accuracies = [fixed_rule_accuracy(index, weights) for weights in (nominal, shifted)]
        yield {
            "problem": "robustness",
            "method": method,
            "first_design": index,
            "nominal_accuracy": accuracies[0],
            "shifted_accuracy": accuracies[1],
            "worst_accuracy": min(accuracies),
        }


if __name__ == "__main__":
    for row in run():
        print(json.dumps(row, allow_nan=False))
    for row in run_discriminating():
        print(json.dumps(row, allow_nan=False))
