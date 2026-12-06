"""Figures for optimization runs.

Most of these take :class:`~runsim.optimize.base.OptimizationResult` objects, so
one call renders a single run or several backends side by side.
:func:`plot_response_comparison` is the exception: it takes finished time series,
for the case where the runs have already been made and reloaded rather than
being re-simulated for the figure.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from runsim.io.summary import SummaryData
from runsim.optimize.base import OptimizationProblem, OptimizationResult

__all__ = [
    "BACKEND_STYLE",
    "plot_convergence",
    "plot_control_allocation",
    "plot_optimized_response",
    "plot_response_comparison",
    "plot_objective_breakdown",
    "plot_pareto_front",
]

#: A colour per optimization backend, so figures stay readable across notebooks.
BACKEND_STYLE = {
    "ensemble-gradient": {"color": "#2ca02c", "marker": "o"},
    "pet-enopt": {"color": "#9467bd", "marker": "s"},
    "jutuldarcy-adjoint": {"color": "#d62728", "marker": "^"},
    "scipy-powell": {"color": "#ff7f0e", "marker": "v"},
    "scipy-nelder-mead": {"color": "#8c564b", "marker": "D"},
    "pymoo-ga": {"color": "#17becf", "marker": "P"},
    "pymoo-de": {"color": "#7f7f7f", "marker": "X"},
    "pymoo-pso": {"color": "#bcbd22", "marker": "*"},
    "pymoo-cmaes": {"color": "#e377c2", "marker": "h"},
    "pymoo-nsga2": {"color": "#17becf", "marker": "P"},
}


def _style(name: str) -> dict:
    return BACKEND_STYLE.get(name, {"marker": "o"})


def plot_convergence(
    results: Sequence[OptimizationResult],
    *,
    title: str | None = None,
    against: str = "iteration",
):
    """Objective against iteration -- or against simulations spent.

    Args:
        results: One or more finished optimizations.
        title: Figure title.
        against: ``"iteration"`` compares search progress; ``"evaluations"``
            compares cost, which is the fairer axis when the backends spend
            very different numbers of simulations per step.
    """
    import matplotlib.pyplot as plt

    objective = results[0].objective if results else "objective"
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for result in results:
        if not result.history:
            continue
        steps, values = zip(*result.history, strict=True)
        x = (
            np.asarray(steps)
            if against == "iteration"
            else np.linspace(0, result.n_evaluations, len(values))
        )
        ax.plot(
            x,
            values,
            label=f"{result.optimizer} ({result.simulator})",
            linewidth=1.8,
            **_style(result.optimizer),
        )

    if results:
        ax.axhline(
            results[0].baseline_value,
            color="0.4",
            linestyle=":",
            linewidth=1.4,
            label="base case",
        )

    ax.set_xlabel("Iteration" if against == "iteration" else "Simulations")
    ax.set_ylabel(objective)
    ax.set_title(title or "Optimization convergence")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_control_allocation(
    results: Sequence[OptimizationResult],
    *,
    title: str | None = None,
    show_bounds: bool = True,
):
    """Optimized controls against the base case, grouped by variable."""
    import matplotlib.pyplot as plt

    results = [r for r in results if r.spec is not None]
    if not results:
        raise ValueError("No results carry a control spec to plot.")

    spec = results[0].spec
    x = np.arange(spec.size, dtype=float)
    width = 0.8 / (len(results) + 1)

    fig, ax = plt.subplots(figsize=(max(7.0, 0.9 * spec.size), 4.4))
    ax.bar(
        x - 0.4 + width / 2,
        spec.initial,
        width,
        label="base case",
        color="0.65",
    )
    for i, result in enumerate(results, start=1):
        ax.bar(
            x - 0.4 + (i + 0.5) * width,
            result.best_controls,
            width,
            label=f"{result.optimizer} ({result.simulator})",
            color=_style(result.optimizer).get("color"),
        )

    if show_bounds:
        ax.plot(x, spec.lower, "k_", markersize=14, label="bounds")
        ax.plot(x, spec.upper, "k_", markersize=14)

    ax.set_xticks(x)
    ax.set_xticklabels(spec.names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(f"Control [{spec.unit}]")
    ax.set_title(title or "Optimized controls")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_optimized_response(
    problem: OptimizationProblem,
    result: OptimizationResult,
    keywords: Sequence[str],
    *,
    title: str | None = None,
    ncols: int = 2,
):
    """Field response of the base case against the optimum.

    Re-runs both control vectors with ``keep_runs`` forced on, because the
    search itself discards output to keep the disk usage sane.
    """
    import matplotlib.pyplot as plt

    keep = problem.keep_runs
    problem.keep_runs = True
    try:
        base = problem.evaluate(result.spec.initial, label="compare-base")
        best = problem.evaluate(result.best_controls, label="compare-best")
    finally:
        problem.keep_runs = keep

    keywords = list(keywords)
    nrows = int(np.ceil(len(keywords) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 3.4 * nrows), squeeze=False)

    pairs = [("base case", base, "0.45", ":"), ("optimized", best, "#2ca02c", "-")]
    for ax, keyword in zip(axes.ravel(), keywords, strict=False):
        for label, evaluation, colour, linestyle in pairs:
            if evaluation.run is None or not evaluation.run.ok:
                continue
            summary = evaluation.run.summary()
            values = summary.get(keyword)
            if values is None:
                continue
            ax.plot(
                summary.days / 365.25,
                values,
                label=label,
                color=colour,
                linestyle=linestyle,
                linewidth=1.8,
            )
        ax.set_xlabel("Time [years]")
        ax.set_ylabel(keyword)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes.ravel()[len(keywords) :]:
        ax.set_axis_off()

    fig.suptitle(title or f"{result.case}: base case vs optimum ({result.simulator})")
    fig.tight_layout()
    return fig


def plot_objective_breakdown(
    breakdowns: dict[str, dict[str, float]],
    *,
    title: str = "Objective breakdown",
    total_key: str = "NPV",
):
    """Stacked contributions to an objective, one bar per scenario.

    Feed it ``{"base case": objective.breakdown(summary), "optimized": ...}``.
    """
    import matplotlib.pyplot as plt

    scenarios = list(breakdowns)
    components = [
        key
        for key in next(iter(breakdowns.values()))
        if key != total_key and not key.endswith("]")
    ]

    fig, ax = plt.subplots(figsize=(max(6.0, 2.2 * len(scenarios)), 4.4))
    x = np.arange(len(scenarios), dtype=float)
    positive = np.zeros(len(scenarios))
    negative = np.zeros(len(scenarios))

    for component in components:
        values = np.array([breakdowns[s].get(component, 0.0) for s in scenarios])
        bottom = np.where(values >= 0, positive, negative)
        ax.bar(x, values, 0.55, bottom=bottom, label=component)
        positive = positive + np.where(values >= 0, values, 0.0)
        negative = negative + np.where(values < 0, values, 0.0)

    totals = [
        breakdowns[s].get(total_key, positive[i] + negative[i]) for i, s in enumerate(scenarios)
    ]
    ax.plot(x, totals, "k_", markersize=28, markeredgewidth=2.5, label=total_key)
    for i, total in enumerate(totals):
        ax.annotate(
            f"{total:.3g}",
            (x[i], total),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.axhline(0, color="0.3", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_pareto_front(
    result: OptimizationResult,
    *,
    x_index: int = 0,
    y_index: int = 1,
    title: str | None = None,
    annotate: bool = False,
):
    """Scatter the Pareto front from a multi-objective pymoo run.

    Every point is a schedule that cannot be improved on one objective without
    giving up something on the other -- which is the useful output when the
    goals genuinely conflict, rather than one compromise answer.

    Args:
        result: A result from :class:`~runsim.optimize.pymoo_opt.PymooOptimizer`
            run with several objectives.
        x_index, y_index: Which two objectives to plot.
        title: Figure title.
        annotate: Label each point with its control vector. Readable only for
            a handful of points and a couple of controls.
    """
    import matplotlib.pyplot as plt

    front = result.extra.get("pareto_objectives")
    if front is None:
        raise ValueError(
            f"{result.optimizer} carries no Pareto front. Run a pymoo backend "
            "with several objectives to produce one."
        )
    front = np.atleast_2d(front)
    names = result.extra.get("objective_names", [])
    controls = np.atleast_2d(result.extra.get("pareto_controls", np.empty((len(front), 0))))

    order = np.argsort(front[:, x_index])
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(front[order, x_index], front[order, y_index], "-", color="0.7", linewidth=1, zorder=1)
    scatter = ax.scatter(
        front[:, x_index],
        front[:, y_index],
        c=np.arange(len(front)),
        cmap="viridis",
        s=70,
        zorder=2,
        edgecolor="black",
        linewidth=0.5,
    )

    # Mark the point the result reports as "best" on the primary objective.
    best = int(np.argmax(front[:, 0]))
    ax.scatter(
        front[best, x_index],
        front[best, y_index],
        marker="*",
        s=320,
        color="#d62728",
        edgecolor="black",
        linewidth=0.6,
        zorder=3,
        label=f"best on {names[0] if names else 'objective 0'}",
    )

    if annotate and controls.size:
        for i in range(len(front)):
            ax.annotate(
                np.array2string(controls[i], precision=1, separator=","),
                (front[i, x_index], front[i, y_index]),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=6,
            )

    ax.set_xlabel(names[x_index] if len(names) > x_index else f"objective {x_index}")
    ax.set_ylabel(names[y_index] if len(names) > y_index else f"objective {y_index}")
    ax.set_title(title or f"{result.case}: Pareto front ({result.optimizer})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.colorbar(scatter, ax=ax, label="front index", shrink=0.85)
    fig.tight_layout()
    return fig


def plot_response_comparison(
    base: SummaryData,
    optimized: SummaryData,
    keywords: Sequence[str],
    *,
    title: str | None = None,
    ncols: int = 2,
    labels: tuple[str, str] = ("base case", "optimized"),
):
    """Field response of two finished runs, side by side.

    The counterpart of :func:`plot_optimized_response` for series that have
    already been simulated -- reloaded from a
    :class:`~runsim.io.store.RunStore`, say. That one re-runs both control
    vectors, which on a case where a single simulation is minutes is a poor
    trade for a figure.

    Args:
        base: The reference run.
        optimized: The run to compare against it.
        keywords: Summary keywords to plot, one panel each.
        title: Figure title.
        ncols: Panels per row.
        labels: Legend labels for the two runs.
    """
    import matplotlib.pyplot as plt

    keywords = list(keywords)
    nrows = int(np.ceil(len(keywords) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 3.4 * nrows), squeeze=False)

    pairs = ((labels[0], base, "0.45", ":"), (labels[1], optimized, "#2ca02c", "-"))
    for ax, keyword in zip(axes.ravel(), keywords, strict=False):
        for label, summary, colour, style in pairs:
            values = summary.get(keyword)
            if values is None:
                continue
            ax.plot(
                summary.days / 365.25,
                values,
                label=label,
                color=colour,
                linestyle=style,
                linewidth=1.8,
            )
        ax.set_xlabel("Time [years]")
        ax.set_ylabel(keyword)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes.ravel()[len(keywords) :]:
        ax.set_axis_off()

    fig.suptitle(title or "Base case against optimum")
    fig.tight_layout()
    return fig
