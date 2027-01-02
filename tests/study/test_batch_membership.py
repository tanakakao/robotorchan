"""Batch membership survives evaluation and Study restoration."""

from robotorchan.study import create_study
from robotorchan.study.trial import TrialState


def test_batch_membership_and_restore():
    study = create_study(search_space={"x": (0.0, 1.0)}, n_initial_trials=20, seed=17)
    first = study.ask_batch(3)
    second = study.ask_batch(2)
    assert [(t.batch_id, t.batch_index, t.batch_size) for t in first] == [
        (0, 0, 3),
        (0, 1, 3),
        (0, 2, 3),
    ]
    assert [t.batch_id for t in second] == [1, 1]
    study.tell(second[1], 1.0)
    study.tell(first[0], state=TrialState.FAIL)
    assert study.get_trial(first[0].number).batch_id == 0
    restored = create_study(
        search_space={"x": (0.0, 1.0)}, n_initial_trials=20, initial_trials=study.trials
    )
    assert restored.trials == study.trials
    assert restored.ask().batch_id == 2
