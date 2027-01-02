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
    study.optimize(lambda t: 1.0 + t.params["x"] + t.params["cat"], max_evaluations=6)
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


def test_study_panels_and_fields():
    plt = pytest.importorskip("matplotlib.pyplot")
    from robotorchan.visualization import (
        plot_posterior_slices,
        plot_prediction_surface,
        plot_uncertainty,
    )

    study = create_study(
        search_space={"x": Continuous(0, 1), "y": Continuous(2, 4), "cat": Categorical([0, 1])},
        direction="minimize",
        n_initial_trials=8,
        seed=17,
    )
    study.optimize(lambda t: t.params["x"] + t.params["y"], max_evaluations=8)
    fig, axes = plot_posterior_slices(study=study, group_by="cat", ranges={"x": (0.1, 0.8)})
    assert [ax.get_xlabel() for ax in axes.flat] == ["x", "y"]
    assert axes[0, 0].lines[0].get_xdata()[-1] == pytest.approx(0.8)
    plt.close(fig)
    for plot in (plot_prediction_surface, plot_uncertainty):
        ax = plot(study=study, dimensions=("y", "x"), fixed_features={"cat": 0}, resolution=5)
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("y", "x")
        mesh = ax.collections[0]
        edges = mesh.get_coordinates()[0, :, 0]
        centers = (edges[1:] + edges[:-1]) / 2
        assert centers[[0, -1]].tolist() == pytest.approx((2, 4))
        assert mesh.get_array().min() >= 0
        plt.close(ax.figure)
    assert len(study.trials) == 8


def test_study_acquisition_surface_and_candidates():
    plt = pytest.importorskip("matplotlib.pyplot")
    from robotorchan.visualization import plot_acquisition_surface, plot_candidates

    study = create_study(
        search_space={"x": Continuous(0, 1), "y": Continuous(2, 4)},
        n_initial_trials=5,
        seed=17,
    )
    study.optimize(lambda t: t.params["x"] + t.params["y"], max_evaluations=5)
    state = torch.get_rng_state()
    ax = plot_acquisition_surface(study=study, dimensions=("y", "x"), resolution=5)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("y", "x")
    plt.close(ax.figure)
    assert torch.equal(state, torch.get_rng_state())
    ax = plot_candidates(study=study, dimensions=("x", "y"))
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("x", "y")
    plt.close(ax.figure)
    assert len(study.trials) == 5


def test_study_history_regret_and_unsupported_region():
    plt = pytest.importorskip("matplotlib.pyplot")
    from robotorchan.visualization import (
        plot_optimization_history,
        plot_regret,
        plot_trust_region,
    )

    study = create_study(
        search_space={"x": Continuous(0, 1), "y": Continuous(0, 1)},
        direction="minimize",
        n_initial_trials=4,
        seed=17,
    )
    study.optimize(lambda t: t.params["x"] + t.params["y"], max_evaluations=4)
    ax = plot_optimization_history(study=study)
    assert ax.get_xlabel() == "Trial number"
    plt.close(ax.figure)
    ax = plot_regret(study=study, optimum=0.0)
    assert ax.lines[0].get_ydata()[-1] == pytest.approx(study.best_value)
    plt.close(ax.figure)
    with pytest.raises(NotImplementedError, match="TuRBOStrategy"):
        plot_trust_region(study=study)
    assert not study.is_fitted


def test_study_feasibility_fields_without_fit():
    plt = pytest.importorskip("matplotlib.pyplot")
    from robotorchan.visualization import plot_feasibility, plot_probability_of_feasibility

    study = create_study(
        search_space={"x": Continuous(0, 1), "y": Continuous(2, 4)},
        direction="maximize",
    )
    ax = plot_feasibility(study=study, dimensions=("y", "x"), resolution=5)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("y", "x")
    plt.close(ax.figure)
    ax = plot_probability_of_feasibility(
        lambda X: X[:, 0, 0], study=study, dimensions=("x", "y"), resolution=5
    )
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("x", "y")
    plt.close(ax.figure)
    assert not study.is_fitted
    assert not study.trials


def test_study_multiobjective_joint_observations():
    plt = pytest.importorskip("matplotlib.pyplot")
    from robotorchan.study.trial import Trial, TrialState
    from robotorchan.visualization import plot_hypervolume, plot_pareto_front

    names = ("strength", "cost")
    trials = [
        Trial(
            number=i,
            params={"x": i / 4},
            state=TrialState.COMPLETE,
            evaluation_mask=tuple(observations),
            observations=observations,
        )
        for i, observations in enumerate(
            [{"strength": 2.0, "cost": 4.0}, {"strength": 3.0}, {"strength": 4.0, "cost": 2.0}]
        )
    ]
    study = create_study(
        search_space={"x": Continuous(0, 1)},
        output_names=names,
        decoupled_proposer=lambda *args, **kwargs: None,
        initial_trials=trials,
    )
    directions = ("maximize", "minimize")
    ax = plot_pareto_front(study=study, directions=directions, objectives=names)
    assert (ax.get_xlabel(), ax.get_ylabel()) == names
    assert sum(len(c.get_offsets()) for c in ax.collections) == 2
    plt.close(ax.figure)
    ax = plot_hypervolume(
        study=study, directions=directions, reference_point=torch.tensor([0.0, 5.0])
    )
    assert list(ax.lines[0].get_xdata()) == [0, 2]
    assert list(ax.lines[0].get_ydata()) == pytest.approx([2.0, 12.0])
    plt.close(ax.figure)
    assert len(study.trials) == 3
    assert not study.is_fitted


def test_study_fidelity_minimize():
    plt = pytest.importorskip("matplotlib.pyplot")
    from robotorchan.visualization import plot_fidelity

    study = create_study(
        search_space={"x": Continuous(0, 1), "fidelity": Continuous(0.2, 1)},
        direction="minimize",
        n_initial_trials=6,
        seed=17,
    )
    study.optimize(lambda t: 2.0 + t.params["x"] + t.params["fidelity"], max_evaluations=6)
    state = torch.get_rng_state()
    ax = plot_fidelity(
        study=study,
        dimension="x",
        fidelity_dim="fidelity",
        fidelities=[0.2, 1.0],
        resolution=8,
    )
    assert ax.get_xlabel() == "x"
    assert len(ax.lines) == 2
    assert all(line.get_ydata().min() > 0 for line in ax.lines)
    plt.close(ax.figure)
    assert torch.equal(state, torch.get_rng_state())
    assert len(study.trials) == 6
