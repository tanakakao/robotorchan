"""Proposal provenance and portable trial snapshots."""

from robotorchan.reproducibility import trial_from_record, trial_to_record
from robotorchan.study import create_study


def test_initial_generation_history():
    study = create_study(search_space={"x": (0.0, 1.0)}, n_initial_trials=5)
    batch = study.ask_batch(2)
    for trial in batch:
        assert trial.generation == {"optimizer": "sobol", "fit": "initial"}
        finished = study.tell(trial, 1.0)
        assert trial_from_record(trial_to_record(finished)) == finished
    frame = study.generation_dataframe()
    assert list(frame["fit"]) == ["initial", "initial"]
    assert list(frame["batch_id"]) == [0, 0]


def test_legacy_generation_history():
    study = create_study(search_space={"x": (0.0, 1.0)})
    trial = study.add_trial({"x": 0.5})
    record = trial_to_record(trial)
    assert "generation" not in record
    assert not trial_from_record(record).generation
    assert study.generation_dataframe().empty
