import pytest
import torch

from robotorchan.study import Categorical, Continuous, create_study
from robotorchan.visualization import plot_acquisition, plot_posterior


def test_named_mixed_slices():
    plt = pytest.importorskip("matplotlib.pyplot")
    study = create_study(
        search_space={"x": Continuous(0, 1), "cat": Categorical([0, 1, 2])},
        direction="minimize",
        n_initial_trials=6,
        seed=17,
    )
    study.optimize(lambda t: 1.0 + t.params["x"] + t.params["cat"], n_trials=6)
    state = torch.get_rng_state()
    ax = plot_posterior(study=study, dimension="x", group_by="cat")
    assert ax.get_xlabel() == "x"
    assert {line.get_label() for line in ax.lines} == {"cat=0", "cat=1", "cat=2"}
    assert all(line.get_ydata().min() > 0 for line in ax.lines)
    assert all(tuple(line.get_xdata()[[0, -1]]) == (0, 1) for line in ax.lines)
    plt.close(ax.figure)
    ax = plot_acquisition(study=study, dimension="x", group_by="cat", resolution=10)
    assert len(ax.lines) == 3
    plt.close(ax.figure)
    ax = plot_posterior(study=study, fixed_features={"cat": 1}, x_range=(0.2, 0.7))
    assert ax.lines[0].get_xdata()[-1] == pytest.approx(0.7)
    plt.close(ax.figure)
    assert torch.equal(state, torch.get_rng_state())
    assert len(study.trials) == 6


@pytest.mark.parametrize("plot", [plot_posterior, plot_acquisition])
def test_study_validation_before_fit(plot):
    study = create_study(search_space={"x": Continuous(0, 1)})
    with pytest.raises(ValueError, match="Unknown Study dimension"):
        plot(study=study, dimension="missing")
    with pytest.raises(ValueError, match="cannot be combined"):
        plot(object(), study=study)
    with pytest.raises(ValueError, match="group dimensions"):
        plot(study=study, group_by="x")
    assert not study.is_fitted
