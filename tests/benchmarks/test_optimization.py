"""Tests for the optimizer benchmark harness."""

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.benchmarks import (
    benchmark_optimizer,
    benchmark_optimizers,
    benchmark_result_record,
    benchmark_result_records,
)
from robotorchan.optim.backends import optimize_acqf_ga, optimize_acqf_sampling
from robotorchan.optim.constraints import CandidateConstraints


class _Quadratic(AcquisitionFunction):
    def __init__(self) -> None:
        torch.nn.Module.__init__(self)

    def forward(self, X: Tensor) -> Tensor:
        return -((X - 0.35) ** 2).sum(dim=(-1, -2))


def test_benchmark_optimizer_reports_common_metrics() -> None:
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    result = benchmark_optimizer(
        "sampling",
        optimize_acqf_sampling,
        _Quadratic(),
        bounds,
        1,
        optimizer_kwargs={"num_samples": 32, "method": "random"},
        seed=7,
    )
    assert result.name == "sampling"
    assert result.candidate.shape == (1, 1)
    assert result.acquisition_value.ndim == 0
    assert result.wall_time_seconds >= 0
    assert result.acquisition_evaluations == 32
    assert result.feasible is None
    assert result.seed == 7


def test_benchmark_optimizer_reports_feasibility() -> None:
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    constraints = CandidateConstraints(
        inequality_constraints=(
            (
                torch.tensor([0]),
                torch.tensor([1.0], dtype=torch.double),
                0.2,
            ),
        )
    )
    result = benchmark_optimizer(
        "ga",
        optimize_acqf_ga,
        _Quadratic(),
        bounds,
        1,
        optimizer_kwargs={"population_size": 16, "generations": 3},
        constraints=constraints,
        seed=4,
    )
    assert result.feasible is True
    # GA evaluates 3 populations of 16 plus one final raw-value evaluation.
    assert result.acquisition_evaluations == 49


def test_benchmark_optimizers_runs_multiple_seeds() -> None:
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    results = benchmark_optimizers(
        {
            "random": (
                optimize_acqf_sampling,
                {"num_samples": 16, "method": "random"},
            ),
        },
        _Quadratic,
        bounds,
        1,
        seeds=(1, 2),
    )
    assert [result.seed for result in results] == [1, 2]
    assert all(result.name == "random" for result in results)


def test_benchmark_rejects_infeasible_ga_result() -> None:
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    constraints = CandidateConstraints(
        inequality_constraints=(
            (
                torch.tensor([0]),
                torch.tensor([1.0], dtype=torch.double),
                2.0,
            ),
        )
    )

    with pytest.raises(ValueError, match="no feasible candidate"):
        benchmark_optimizer(
            "ga",
            optimize_acqf_ga,
            _Quadratic(),
            bounds,
            1,
            optimizer_kwargs={"population_size": 16, "generations": 3},
            constraints=constraints,
            seed=11,
        )


def test_benchmark_result_records_are_serialization_friendly() -> None:
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    results = benchmark_optimizers(
        {
            "random": (
                optimize_acqf_sampling,
                {"num_samples": 8, "method": "random"},
            ),
        },
        _Quadratic,
        bounds,
        1,
        seeds=(3, 5),
    )

    records = benchmark_result_records(results)

    assert records == [benchmark_result_record(result) for result in results]
    assert [record["seed"] for record in records] == [3, 5]
    assert all(isinstance(record["candidate"], list) for record in records)
    assert all(isinstance(record["acquisition_value"], float) for record in records)
    assert all(
        set(record)
        == {
            "name",
            "candidate",
            "acquisition_value",
            "wall_time_seconds",
            "acquisition_evaluations",
            "seconds_per_acquisition_evaluation",
            "feasible",
            "constraint_violation",
            "seed",
        }
        for record in records
    )
    for result, record in zip(results, records, strict=True):
        expected = result.wall_time_seconds / result.acquisition_evaluations
        assert record["seconds_per_acquisition_evaluation"] == expected


def test_benchmark_optimizer_evaluates_final_constraint_only_once():
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    calls = []

    def constraint(x):
        calls.append(x.clone())
        return x[0] - 0.5

    def optimizer(acquisition, bounds, q, **kwargs):
        candidate = bounds.new_full((q, 1), 0.25)
        return candidate, acquisition(candidate.unsqueeze(0))

    result = benchmark_optimizer(
        "fixed",
        optimizer,
        _Quadratic(),
        bounds,
        1,
        constraints=CandidateConstraints(nonlinear_inequality_constraints=((constraint, True),)),
    )
    assert len(calls) == 1
    assert result.feasible is False
    assert result.constraint_violation == 0.25


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_benchmark_optimizer_synchronizes_only_timed_cuda_work(monkeypatch):
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double, device="cuda")
    events = []
    synchronize = torch.cuda.synchronize

    def record_sync(device):
        events.append("sync")
        synchronize(device)

    def optimizer(acquisition, bounds, q, **kwargs):
        events.append("optimize")
        candidate = bounds.new_full((q, 1), 0.25)
        return candidate, acquisition(candidate.unsqueeze(0))

    monkeypatch.setattr(torch.cuda, "synchronize", record_sync)
    result = benchmark_optimizer("fixed", optimizer, _Quadratic(), bounds, 1)
    assert events == ["sync", "optimize", "sync"]
    assert result.acquisition_evaluations == 1
