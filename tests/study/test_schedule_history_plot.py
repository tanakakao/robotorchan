"""Schedule visualization uses recorded proposal metadata."""

import pytest
from botorch.acquisition import qUpperConfidenceBound
from botorch.acquisition.logei import qLogExpectedImprovement

from robotorchan.study import AcquisitionStage, create_study
from robotorchan.visualization import prepare_schedule_history_data


def test_schedule_history_switch():
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        n_initial_trials=2,
        seed=12,
        optimizer_kwargs={"num_restarts": 2, "raw_samples": 8},
        acquisition_schedule=[
            AcquisitionStage(0, qUpperConfidenceBound, {"beta": 2.0}),
            AcquisitionStage(3, qLogExpectedImprovement),
        ],
    )
    study.optimize(lambda trial: -((trial.params["x"] - 0.4) ** 2), max_evaluations=4)
    data = prepare_schedule_history_data(study)
    assert [series.name for series in data.series] == [
        "qUpperConfidenceBound",
        "qLogExpectedImprovement",
    ]
    assert [series.x for series in data.series] == [(2.0,), (3.0,)]
    assert study.trials[2].generation["acquisition_source"] == "fixed"
    fit = prepare_schedule_history_data(study, component="fit")
    assert [series.name for series in fit.series] == ["initial", "full"]


def test_missing_schedule_history():
    study = create_study(search_space={"x": (0.0, 1.0)})
    with pytest.raises(ValueError, match="No recorded"):
        prepare_schedule_history_data(study)
    with pytest.raises(ValueError, match="Unknown"):
        prepare_schedule_history_data(study, component="unknown")
