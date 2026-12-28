"""Render vibration predictions, partial sensing and design diagnostics."""

import torch

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    coordinate_posterior,
    make_functional_output_gp,
)
from robotorchan.visualization import (
    PlotData,
    PlotSeries,
    prepare_functional_curves_data,
    prepare_functional_map_data,
    prepare_optimization_history_data,
    prepare_pareto_front_data,
    render_field,
    render_plot,
)


def prepare():
    torch.manual_seed(17)
    t = torch.linspace(0, 1, 33, dtype=torch.double)
    x = t[::4, None]
    curves = 1 / (1 + ((t - 0.3 - 0.35 * x) / 0.1) ** 2)
    train = curves[::2]
    basis = FunctionalBasis.fit_fpca(t, train, 4)
    gp = make_functional_output_gp(x[::2], FunctionalData(t, train), basis=basis)
    gp.fit(optimizer_kwargs={"options": {"maxiter": 20}})
    posterior = gp.posterior(x[3:4])
    metadata = dict(domain="Frequency", grid_unit="Hz", channels=("Amplitude",), units=("mm/s",))
    observed = FunctionalData(100 * t, curves[3:4], **metadata)
    target = curves[4]
    prediction = prepare_functional_curves_data(
        observed,
        labels=["Held out"],
        mean=posterior.mean[0],
        variance=posterior.variance[0],
        samples=posterior.rsample(torch.Size([2]))[:, 0],
        target=target,
        tolerance=0.06,
        title="Vibration at load 0.375",
    )
    mask = torch.zeros_like(curves, dtype=torch.bool)
    mask[::2, ::4] = True
    model = make_functional_output_gp(x[::2], FunctionalData(t, curves[::2], mask=mask[::2]))
    model.fit(optimizer_kwargs={"options": {"maxiter": 20}})
    sd = coordinate_posterior(model, x, t).variance.sqrt()
    field = prepare_functional_map_data(
        FunctionalData(100 * t, curves, mask=mask, **metadata),
        sd,
        settings=x[:, 0],
        setting_label="Load fraction",
    )
    coeff = basis.transform(curves[3:4])
    restored = basis.inverse_transform(coeff)[0]
    reconstruction = prepare_functional_curves_data(
        observed,
        profiles={
            "FPCA": restored,
            "Residual": curves[3] - restored,
            "Linear interpolation": FunctionalData(100 * t[::4], curves[3:4, ::4]).interpolate(
                100 * t
            )[0, :, 0],
        },
        title="Reconstruction at load 0.375",
    )
    modes = PlotData(
        [
            PlotSeries(f"Mode {i + 1}", (100 * t).tolist(), v.tolist())
            for i, v in enumerate(basis.matrix.T)
        ],
        "Training modes",
        "Frequency [Hz]",
        "Basis value",
    )
    scores = PlotData(
        [PlotSeries("Score", range(1, 5), coeff[0].tolist(), "scatter")],
        "Load 0.375",
        "Mode",
        "Coefficient",
    )
    temp = 800 + 300 * torch.stack([t, t.square(), t.sqrt()])
    profiles = prepare_functional_curves_data(
        FunctionalData(
            t * 60,
            temp[:1],
            domain="Time",
            grid_unit="min",
            channels=("Temperature",),
            units=("K",),
        ),
        labels=["Reference"],
        profiles={"Slow start": temp[1], "Fast start": temp[2]},
        title="Candidate firing profiles",
    )
    loss = torch.trapezoid((curves - target).square(), t)
    feasible = curves[:, t < 0.3].amax(1) < 0.8
    pareto = prepare_pareto_front_data(
        torch.stack([loss, x[:, 0].square()], 1),
        directions=["minimize", "minimize"],
        feasible=feasible,
        objective_names=("Integrated loss", "Relative energy"),
    )
    history = prepare_optimization_history_data(loss, direction="minimize", feasible=feasible)
    return [prediction, field, reconstruction, modes, scores, profiles, pareto, history]


def main():
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(15, 18), layout="constrained")
    for i, (ax, data) in enumerate(zip(axes.flat, prepare(), strict=True)):
        renderer = render_field if i == 1 else render_plot
        renderer(data, ax=ax)
    return fig


if __name__ == "__main__":
    main().show()
