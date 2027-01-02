"""Standard scalar Study stopping predicates."""

import pytest

from robotorchan.study import PatienceStopping, TargetStopping, create_study


@pytest.mark.parametrize("direction,sign", [("maximize", 1), ("minimize", -1)])
def test_target(direction, sign):
    study = create_study(
        search_space={"x": (0.0, 1.0)}, direction=direction, n_initial_trials=20
    )
    values = iter([0.0, sign * 0.5, sign * 1.0])
    study.optimize(lambda t: next(values), 10, stopping=[TargetStopping(sign * 0.5)])
    assert len(study.trials) == 2
    assert study.stop_reason == "criterion"


@pytest.mark.parametrize("direction,sign", [("maximize", 1), ("minimize", -1)])
def test_patience(direction, sign):
    study = create_study(
        search_space={"x": (0.0, 1.0)}, direction=direction, n_initial_trials=20
    )
    values = iter([0.0, sign * 0.25, sign * 0.5, sign * 0.5, sign * 0.5])
    study.optimize(
        lambda t: next(values), 10, stopping=[PatienceStopping(2, min_delta=0.25)]
    )
    assert len(study.trials) == 5
    assert study.stop_reason == "criterion"


def test_custom_and_or():
    study = create_study(search_space={"x": (0.0, 1.0)}, n_initial_trials=20)
    study.optimize(
        lambda t: 0.0,
        10,
        stopping=[TargetStopping(1.0), lambda s, t: t.number == 2],
    )
    assert len(study.trials) == 3
    assert study.stop_reason == "criterion"


@pytest.mark.parametrize("patience", [0, -1, True, 1.5])
def test_invalid_patience(patience):
    with pytest.raises(ValueError, match="patience"):
        PatienceStopping(patience)


def test_invalid_values():
    with pytest.raises(ValueError, match="target"):
        TargetStopping(float("nan"))
    with pytest.raises(ValueError, match="min_delta"):
        PatienceStopping(2, min_delta=-1)
