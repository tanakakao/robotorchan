"""Batch history uses recorded membership rather than fixed-size inference."""

import pytest

from robotorchan.study import create_study
from robotorchan.study.trial import TrialState
from robotorchan.visualization._history import prepare_study_history_data


@pytest.mark.parametrize("direction,best", [("maximize", (3.0, 4.0)), ("minimize", (1.0, 1.0))])
def test_batch_history(direction, best):
    study = create_study(
        search_space={"x": (0.0, 1.0)}, direction=direction, n_initial_trials=20, seed=17
    )
    a = study.ask_batch(3)
    b = study.ask_batch(2)
    study.tell(b[0], 4.0)
    study.tell(a[0], 1.0)
    study.tell(a[1], 3.0)
    study.tell(a[2], state=TrialState.FAIL)
    data = prepare_study_history_data(study, group_by="batch", show_mean=True)
    assert data.xlabel == "Batch number"
    assert data.series[0].x == (0.0, 0.0, 1.0)
    assert data.series[1].y == best
    assert data.series[2].y == (2.0, 4.0)


def test_unknown_batch_membership():
    study = create_study(search_space={"x": (0.0, 1.0)})
    trial = study.add_trial({"x": 0.5})
    study.start_trial(trial.number)
    study.tell(trial, 1.0)
    with pytest.raises(ValueError, match="explicit batch metadata"):
        prepare_study_history_data(study, group_by="batch")
