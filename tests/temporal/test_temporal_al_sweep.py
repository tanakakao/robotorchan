import pytest

from robotorchan.benchmarks.temporal_al_sweep import (
    run_temporal_al_sweep,
    summarize_temporal_al_sweep,
)


def test_temporal_al_sweep():
    rows = run_temporal_al_sweep(
        task="level_set",
        budgets=(2, 3),
        delays=(0.0, 0.2),
        seeds=(0, 1),
        cost_per_observation=2.5,
        methods=("random",),
        grid_size=5,
        fit_steps=1,
        num_candidates=4,
    )
    assert len(rows) == 8
    for row in rows:
        assert row["observations"] == row["budget"]
        assert row["total_cost"] == 2.5 * row["budget"]
    summaries = summarize_temporal_al_sweep(rows)
    assert len(summaries) == 4
    assert all(row["n"] == 2 and row["iou_sd"] is not None for row in summaries)
    with pytest.raises(ValueError, match="Duplicate seed"):
        summarize_temporal_al_sweep(rows + rows)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_temporal_al_sweep_dispatch(task):
    options = {"fit_steps": 1} if task == "regression" else {"epochs": 2, "num_samples": 8}
    rows = run_temporal_al_sweep(
        task=task,
        budgets=(2,),
        delays=(0.0,),
        seeds=(0,),
        methods=("random",),
        num_candidates=4,
        **options,
    )
    assert len(rows) == 1
    assert summarize_temporal_al_sweep(rows)[0]["n"] == 1


def test_temporal_al_sweep_invalid_budget():
    with pytest.raises(ValueError, match="Invalid"):
        run_temporal_al_sweep(budgets=(3,), q=2)
