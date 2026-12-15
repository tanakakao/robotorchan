import pytest

from robotorchan.benchmarks.physical_bo_report import summarize_physical_bo


def _row(method, seed, regret):
    return {
        "scenario": "aligned",
        "method": method,
        "seed": seed,
        "initial_indices": [0, 1, 2],
        "rounds": 2,
        "num_candidates": 11,
        "fit_steps": 0,
        "noise_std": 0.015,
        "simple_regret": regret,
        "cumulative_regret": regret,
        "seconds": 1.0,
    }


def test_paired_summary():
    rows = [_row("bo", 0, 3), _row("bo", 1, 5), _row("pibo", 1, 2), _row("pibo", 0, 2)]
    summary = summarize_physical_bo(rows)
    metric = summary[1]["metrics"]["simple_regret"]
    assert summary[1]["n_seeds"] == 2
    assert metric["mean"] == 2
    assert metric["paired_mean_delta"] == -2
    assert metric["paired_sd_delta"] == pytest.approx(2**0.5)
    assert summary[0]["metrics"]["simple_regret"]["paired_mean_delta"] == 0


def test_unpaired_summary_rejected():
    baseline = _row("bo", 0, 3)
    with pytest.raises(ValueError, match="same seeds"):
        summarize_physical_bo([baseline, _row("pibo", 1, 2)])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_physical_bo([baseline, baseline])
    other = _row("pibo", 0, 2)
    other["initial_indices"] = [1, 2, 3]
    with pytest.raises(ValueError, match="initial_indices"):
        summarize_physical_bo([baseline, other])
