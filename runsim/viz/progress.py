"""Views of how an optimisation got where it got.

A final number says the search worked; these say *how*, which is what a reader
needs to believe it. They fall into three groups:

**Search progress.** The objective against simulation count, with the running
best, so a stage that converged early is distinguishable from one that ran out
of budget.

**Storage outcome.** Injected, retained and recycled mass per candidate, and the
retention-against-storage frontier every evaluation traces out. Under a fixed
field total the injected mass is identical for every candidate, so the whole
spread on these axes is placement.

**Constraint compliance.** The constant-total constraint is what makes the
comparison controlled, so it is worth showing that it held rather than saying so.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "evaluation_physics",
    "plot_value_waterfall",
    "plot_optimization_performance",
    "STAGE_COLOURS",
    "well_allocation",
    "plot_well_allocation",
    "financial_breakdown",
    "plot_financial_performance",
    "stage_performance",
    "plot_stage_performance",
    "plot_schedule_evolution",
    "plot_search_progress",
    "plot_mass_balance",
    "plot_storage_frontier",
    "plot_retention_gain",
    "plot_constraint_compliance",
]


def evaluation_physics(stored: Any, objective: Any) -> dict[str, np.ndarray]:
    """Per-evaluation storage numbers, from the summaries saved with the run.

    Costs no simulation: scoring already loaded every series, and the store kept
    them precisely so that this kind of question can be asked afterwards.

    Args:
        stored: A :class:`~runsim.io.store.StoredRun`.
        objective: Anything with ``tonnes()``, for the mass conversion --
            normally the run's own objective, so the numbers here and the ones
            it scored agree by construction.

    Returns:
        Arrays keyed ``index``, ``value``, ``injected_mt``, ``recycled_mt``,
        ``retained_mt``, ``retention_pct``, ``brine_mm3``, one entry per
        successful evaluation whose summary was kept.
    """
    from runsim.optimize.objectives import brine_total  # noqa: PLC0415

    index, value, injected, recycled, brine = [], [], [], [], []
    for row in stored.evaluations:
        if not row.get("ok"):
            continue
        n = int(row["index"])
        try:
            summary = stored.summary(n)
        except FileNotFoundError:
            continue  # a run saved without summaries still plots its objective
        index.append(n)
        value.append(float(row["value"]))
        injected.append(objective.tonnes(summary.final("FGIT")) / 1e6)
        recycled.append(objective.tonnes(summary.final("FGPT")) / 1e6)
        brine.append(float(brine_total(summary).sum()) / 1e6)

    injected = np.asarray(injected)
    recycled = np.asarray(recycled)
    retained = injected - recycled
    with np.errstate(divide="ignore", invalid="ignore"):
        retention = np.where(injected > 0, 100.0 * retained / injected, np.nan)
    return {
        "index": np.asarray(index),
        "value": np.asarray(value),
        "injected_mt": injected,
        "recycled_mt": recycled,
        "retained_mt": retained,
        "retention_pct": retention,
        "brine_mm3": np.asarray(brine),
    }


def plot_search_progress(
    runs: dict[str, Any], *, baseline: float | None = None, unit: str = "MEUR"
):
    """Every evaluation in order, with the running best over it.

    Two things to read. The scatter shows how hard the search had to work --
    a wide cloud means the population was still exploring. The step line shows
    when each stage stopped improving: one that flattens early converged, one
    still climbing at the right edge ran out of budget rather than ideas.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    offset = 0
    for n, (label, stored) in enumerate(runs.items()):
        rows = [r for r in stored.evaluations if r.get("ok")]
        values = np.asarray([float(r["value"]) for r in rows])
        if not values.size:
            continue
        x = offset + np.arange(values.size)
        colour = f"C{n}"
        axes[0].scatter(x, values, s=14, alpha=0.45, color=colour)
        axes[0].plot(x, np.maximum.accumulate(values), lw=1.8, color=colour, label=label)
        axes[0].axvline(offset, color="0.85", lw=1, zorder=0)
        offset += values.size

        # Per stage, on its own axis, so a short stage is not squashed.
        axes[1].plot(
            np.arange(values.size),
            np.maximum.accumulate(values),
            lw=1.8,
            marker="o",
            ms=3,
            color=colour,
            label=label,
        )

    for ax, title, xlabel in (
        (axes[0], "Cumulative search: every simulation in order", "Simulation (all stages)"),
        (axes[1], "Per stage, from its own start", "Simulation within the stage"),
    ):
        if baseline is not None:
            ax.axhline(baseline, color="0.4", ls="--", lw=1.2, label="flat baseline")
        ax.set(xlabel=xlabel, ylabel=f"Objective [{unit}]", title=title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_mass_balance(cases: dict[str, dict[str, float]], *, unit: str = "Mt"):
    """Where the CO2 ended up, and what the producers lifted doing it.

    **Left.** Injected, retained and recycled, one group per case. Under a fixed
    field total the injected bar is the same height everywhere -- that is the
    constraint working, and it is what makes the other two comparable. All the
    difference between cases is in the split.

    **Right.** Brine produced, when the cases carry it. This is not a free
    quantity to read alongside the left panel: the producers are on a water rate
    target, so a well that has taken CO2 breakthrough makes gas instead of water
    and *under*-delivers its brine. Rising brine therefore means the producers
    stayed on water longer, which is the same fact as the falling recycled bar,
    seen from the other side. It is charged at 5/m3 in the objective, so it is
    also a real cost -- the optimiser is buying reduced recycling at 40/t with
    slightly more brine handling.

    Args:
        cases: ``{label: {"injected_mt": .., "retained_mt": .., "recycled_mt": ..,
            "brine_mm3": ..}}``. The brine key is optional; without it only the
            left panel is drawn.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = list(cases)
    x = np.arange(len(labels))
    width = 0.26
    series = [
        ("injected_mt", "injected", "#4c72b0"),
        ("retained_mt", "retained", "#55a868"),
        ("recycled_mt", "recycled", "#dd8452"),
    ]
    with_brine = all("brine_mm3" in row for row in cases.values())

    fig, axes = plt.subplots(
        1,
        2 if with_brine else 1,
        figsize=(1.9 * len(labels) + (9 if with_brine else 4), 4.6),
        squeeze=False,
    )
    ax = axes[0][0]
    for n, (key, name, colour) in enumerate(series):
        heights = [cases[label][key] for label in labels]
        bars = ax.bar(x + (n - 1) * width, heights, width, label=name, color=colour)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set(ylabel=f"CO2 [{unit}]", title="Where the injected CO2 ended up")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    if with_brine:
        ax = axes[0][1]
        heights = [cases[label]["brine_mm3"] for label in labels]
        bars = ax.bar(x, heights, 0.55, color="#4c9fd0")
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        # The spread is a couple of percent on a large number; a zero-based axis
        # would show four bars of visually identical height.
        low, high = min(heights), max(heights)
        margin = max((high - low) * 0.6, high * 0.01)
        ax.set_ylim(low - margin, high + margin)
        ax.axhline(heights[0], color="0.45", ls="--", lw=1.2, label="baseline")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set(ylabel="brine produced [Mm3]", title="What the producers lifted")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


def plot_storage_frontier(
    runs: dict[str, Any],
    objective: Any,
    *,
    baseline: dict[str, float] | None = None,
    unit: str = "MEUR",
):
    """Retention against retained mass, one point per candidate simulated.

    The frontier the search actually traced out. With the field total pinned,
    retained mass and retention are two views of the same quantity, so the cloud
    collapses onto a line -- and that is the point: on this problem there is no
    trade-off to make between storing more and storing it more securely. They
    are the same objective, and the money follows both.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, ax = plt.subplots(figsize=(7.6, 5))
    best_point = None
    for n, (label, stored) in enumerate(runs.items()):
        physics = evaluation_physics(stored, objective)
        if not physics["index"].size:
            continue
        points = ax.scatter(
            physics["retained_mt"],
            physics["retention_pct"],
            c=physics["value"],
            cmap="viridis",
            s=34,
            edgecolor="white",
            linewidth=0.5,
            label=label,
            marker=["o", "s", "^", "D", "v"][n % 5],
        )
        top = int(np.argmax(physics["value"]))
        if best_point is None or physics["value"][top] > best_point[2]:
            best_point = (
                physics["retained_mt"][top],
                physics["retention_pct"][top],
                physics["value"][top],
                label,
            )

    if baseline is not None:
        ax.scatter(
            [baseline["retained_mt"]],
            [baseline["retention_pct"]],
            marker="X",
            s=170,
            color="crimson",
            edgecolor="white",
            linewidth=1.2,
            zorder=5,
            label="flat baseline",
        )
    if best_point is not None:
        ax.scatter(
            [best_point[0]],
            [best_point[1]],
            marker="*",
            s=340,
            color="gold",
            edgecolor="black",
            linewidth=0.8,
            zorder=6,
            label=f"best ({best_point[3]})",
        )

    fig.colorbar(points, ax=ax, label=f"Objective [{unit}]")
    ax.set(
        xlabel="CO2 retained [Mt]",
        ylabel="Retention efficiency [%]",
        title="Every candidate the search simulated",
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def plot_retention_gain(summaries: dict[str, Any], objective: Any, *, years: float = 24.0):
    """Storage and retention, baseline against optimum, over time.

    Three panels: cumulative retained mass, the recycled mass that is the
    difference between them, and retention efficiency. The gap opening between
    the curves is the result; when it opens says whether it came from early
    breakthrough avoided or from late-life management.

    Args:
        summaries: ``{label: SummaryData}``, baseline first.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for n, (label, summary) in enumerate(summaries.items()):
        t = np.asarray(summary.days) / 365.25
        injected = objective.tonnes(np.asarray(summary.require("FGIT"))) / 1e6
        recycled = objective.tonnes(np.asarray(summary.require("FGPT"))) / 1e6
        retained = injected - recycled
        with np.errstate(divide="ignore", invalid="ignore"):
            retention = np.where(injected > 0, 100.0 * retained / injected, np.nan)

        style = {"color": f"C{n}", "lw": 1.9, "label": label}
        axes[0].plot(t, retained, **style)
        axes[1].plot(t, recycled, **style)
        axes[2].plot(t, retention, **style)

    for ax, title, ylabel in (
        (axes[0], "CO2 retained", "Mt"),
        (axes[1], "CO2 recycled (produced back)", "Mt"),
        (axes[2], "Retention efficiency", "%"),
    ):
        ax.set(xlabel="Years", ylabel=ylabel, title=title, xlim=(0, years))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_constraint_compliance(
    runs: dict[str, Any],
    total: float,
    n_wells: int,
    *,
    decoders: dict[str, Any] | None = None,
):
    """How exactly every candidate met the fixed field total.

    The constant-total constraint is what makes the study a comparison of
    placement rather than of quantity, so it carries the result. Asserting it
    is cheap; this shows it -- every candidate the search ever simulated, in
    parts per million of the target.

    Args:
        runs: ``{label: StoredRun}``.
        total: The field total each period must sum to, sm3/day.
        n_wells: Injectors, to reshape a flat control vector by period.
        decoders: ``{label: callable}`` for stages whose decision variables are
            not rates. Stage D's are shape parameters, so summing them directly
            measures nothing -- the ``b`` half sums to about zero and reads as a
            100% constraint violation when the schedule it decodes to is exact.
            A run with no decoder is assumed to store rates.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    worst = 0.0
    offset = 0
    for n, (label, stored) in enumerate(runs.items()):
        controls = [
            k for k in (stored.evaluations[0] if stored.evaluations else {}) if k.startswith("x::")
        ]
        if not controls:
            continue
        decode = (decoders or {}).get(label)
        errors, periods = [], None
        for row in stored.evaluations:
            if not row.get("ok"):
                continue
            raw = np.asarray([float(row[k]) for k in controls])
            rates = np.asarray(decode(raw), dtype=float) if decode else raw
            periods = max(1, rates.size // n_wells)
            x = rates.reshape(periods, n_wells)
            errors.extend(1e6 * np.abs(x.sum(axis=1) - total) / total)
        if not errors:
            continue
        errors = np.asarray(errors)
        worst = max(worst, float(errors.max()))
        ax.scatter(
            offset + np.arange(errors.size),
            errors,
            s=13,
            alpha=0.55,
            color=f"C{n}",
            label=f"{label} ({periods} period(s))",
        )
        offset += errors.size

    ax.set(
        xlabel="Candidate, every period of every simulation",
        ylabel="|sum(q) - target| [ppm of target]",
        title=f"The fixed field total held: worst error {worst:.3g} ppm",
    )
    ax.set_yscale("symlog", linthresh=1e-9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_schedule_evolution(
    schedules: dict[str, Any],
    injectors: list[str],
    *,
    years: float,
    floor: float | None = None,
    ceiling: float | None = None,
    reference: float | None = None,
    panel_labels: bool = True,
    rate_scale: float = 1.0,
    rate_unit: str = "sm3/day",
    ncols: int | None = None,
    legend: bool = True,
):
    """One panel per schedule representation, on a shared rate axis.

    The figure the ladder exists to produce: what each step of control freedom
    actually buys, read as rates rather than as objective values. A single shared
    rate is one flat line; per-well control fans it out; per-period control lets
    the lines move. The common axis is the point -- panels scaled independently
    would let a small reallocation look like a large one.

    Args:
        schedules: ``{label: array}`` in panel order, each ``(periods, wells)``
            in sm3/day. A single-period schedule is drawn as one flat step.
        injectors: Well names, in the column order of the arrays.
        years: Length of the operating horizon.
        floor, ceiling: Per-well bounds, drawn as reference lines. Worth showing
            even when slack: a schedule that sits on a bound is being shaped by
            it, and that is invisible without the line.
        reference: The uniform allocation, drawn as a faint line in every panel
            so each schedule can be read against the case it improves on.
        panel_labels: Prefix each title with (a), (b), (c) for a paper caption.
        rate_scale: Multiplier applied to every rate before plotting, for
            reporting in another unit. Use
            :func:`runsim.units.mtpa_per_sm3_day` for megatonnes per year.
        rate_unit: Axis label for the scaled rate.
        ncols: Panels per row. Defaults to one row of everything.
        legend: Name the wells and the bound lines below the figure. Turn it off
            for a paper figure whose caption carries that instead -- but then the
            caption has to say what the dotted lines are, because nothing else
            in the figure will.

    Returns:
        The figure.

    Raises:
        ValueError: When a schedule's column count does not match ``injectors`` --
            silently plotting the wrong well against the wrong name is worse than
            not plotting at all.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = list(schedules)
    floor = None if floor is None else floor * rate_scale
    ceiling = None if ceiling is None else ceiling * rate_scale
    reference = None if reference is None else reference * rate_scale
    arrays = []
    for label in labels:
        array = np.atleast_2d(np.asarray(schedules[label], dtype=float)) * rate_scale
        if array.shape[1] != len(injectors):
            raise ValueError(
                f"schedule {label!r} has {array.shape[1]} columns for {len(injectors)} injectors."
            )
        arrays.append(array)

    columns = ncols or len(labels)
    rows = -(-len(labels) // columns)
    fig, grid = plt.subplots(
        rows,
        columns,
        figsize=(4.6 * columns, 4.4 * rows),
        sharey=True,
        sharex=True,
        squeeze=False,
    )
    axes = [ax for row in grid for ax in row]
    for ax in axes[len(labels) :]:
        ax.set_visible(False)

    guides: list[tuple[Any, str]] = []
    for n, (label, array) in enumerate(zip(labels, arrays)):
        ax = axes[n]
        periods = array.shape[0]
        edges = np.linspace(0.0, years, periods + 1)

        # Drawn on every panel, but only panel 0's handles reach the legend.
        if reference is not None:
            line = ax.axhline(reference, color="0.55", lw=1.0, ls="-", zorder=1)
            if n == 0:
                guides.append((line, f"uniform allocation, {reference:,.4g} {rate_unit}"))
        for bound, name, colour in (
            (ceiling, "ceiling", "crimson"),
            (floor, "floor", "steelblue"),
        ):
            if bound is not None:
                line = ax.axhline(bound, color=colour, ls=":", lw=1.4, zorder=1)
                if n == 0:
                    guides.append((line, f"per-well {name}, {bound:,.4g} {rate_unit}"))

        for w, well in enumerate(injectors):
            # Repeat the last value so the final period is drawn as a full step
            # rather than ending at its own left edge.
            ax.step(
                edges,
                np.r_[array[:, w], array[-1, w]],
                where="post",
                lw=1.9,
                color=f"C{w % 10}",
                label=well,
                zorder=3,
            )

        # When every well carries the same rate the nine lines coincide and the
        # panel reads as a single well, which is the opposite of what it shows.
        spread = float(np.ptp(array)) / max(float(np.mean(array)), 1e-9)
        if spread < 1e-6:
            ax.annotate(
                f"all {len(injectors)} wells coincident",
                xy=(0.5, float(array.mean())),
                xycoords=("axes fraction", "data"),
                xytext=(0, 14),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="0.25",
            )

        title = f"({chr(97 + n)}) {label}" if panel_labels else label
        ax.set(title=title, xlim=(0, years))
        ax.grid(alpha=0.3)
        # Every panel carries its own time axis. sharex would hide the tick
        # labels on all but the grid's bottom row, which leaves the upper panels
        # of a multi-row figure with no readable abscissa -- and a panel a
        # reader has to trace downwards to date is a panel they misread.
        ax.set_xlabel("Time [years]")
        ax.tick_params(labelbottom=True)
        if n % columns == 0:
            ax.set_ylabel(f"CO2 injection rate [{rate_unit}]")

    # One legend for the figure: the wells are the same in every panel. The
    # bounds go in it too -- a reader cannot be expected to infer that a dotted
    # red line is a per-well ceiling, and an unexplained guide line in a figure
    # is worse than no guide line.
    if legend:
        drawn, drawn_names = axes[0].get_legend_handles_labels()
        named = set(injectors)
        wells = [(h, name) for h, name in zip(drawn, drawn_names) if name in named]
        handles = [h for h, _ in wells] + [h for h, _ in guides]
        names = [name for _, name in wells] + [name for _, name in guides]

        spare = axes[len(labels) :]
        if spare:
            # A grid that does not divide evenly leaves a cell doing nothing.
            # Putting the legend in it costs no figure area and keeps it beside
            # the panels rather than stranded under them.
            cell = spare[0]
            cell.set_visible(True)
            cell.axis("off")
            cell.legend(handles, names, loc="center", ncol=2, fontsize=8, frameon=False)
        else:
            fig.legend(
                handles,
                names,
                loc="lower center",
                ncol=min(len(injectors), 9),
                fontsize=8,
                frameon=False,
                bbox_to_anchor=(0.5, -0.09 / rows),
            )
    fig.tight_layout()
    return fig


def stage_performance(
    summaries: dict[str, Any],
    objective: Any,
    *,
    rates: dict[str, Any] | None = None,
    years: float | None = None,
) -> dict[str, dict[str, float]]:
    """Field-level totals for each schedule representation.

    Args:
        summaries: ``{label: SummaryData}`` in the order the panels should read.
        objective: Anything with ``tonnes()``, for the mass conversion.
        rates: ``{label: (periods, wells) array}`` in sm3/day. Supplying it adds
            the *requested* cumulative injection -- what the schedule asked the
            simulator for -- alongside the realized figure it delivered.
        years: Operating horizon, needed with ``rates``.

    Returns:
        ``{label: {injected_mt, retained_mt, recycled_mt, brine_mm3,
        retention_pct, requested_mt, shortfall_pct}}``. The last two are present
        only when ``rates`` and ``years`` are given.

    Raises:
        ValueError: When ``rates`` is supplied without ``years``.
    """
    from runsim.optimize.objectives import brine_total  # noqa: PLC0415

    if rates is not None and years is None:
        raise ValueError("`years` is required to turn a rate schedule into a requested total")

    out: dict[str, dict[str, float]] = {}
    for label, summary in summaries.items():
        injected = objective.tonnes(summary.final("FGIT")) / 1e6
        recycled = objective.tonnes(summary.final("FGPT")) / 1e6
        row = {
            "injected_mt": injected,
            "recycled_mt": recycled,
            "retained_mt": injected - recycled,
            "brine_mm3": float(brine_total(summary).sum()) / 1e6,
            "retention_pct": 100.0 * (1.0 - recycled / injected) if injected else float("nan"),
        }
        if rates is not None and label in rates:
            schedule = np.atleast_2d(np.asarray(rates[label], dtype=float))
            days = years * 365.25 / schedule.shape[0]
            volume = float((schedule.sum(axis=1) * days).sum())
            requested = objective.tonnes(volume) / 1e6
            row["requested_mt"] = requested
            row["shortfall_pct"] = (
                100.0 * (requested - injected) / requested if requested else float("nan")
            )
        out[label] = row
    return out


def plot_stage_performance(
    performance: dict[str, dict[str, float]],
    *,
    panels: list[str] | None = None,
    keys: list[str] | None = None,
    mass_unit: str = "Mt",
    ncols: int | None = None,
):
    """Field-level performance across the schedule representations.

    Panels on a shared categorical axis, so the representations line up
    vertically and a reader can follow one of them down the figure.

    Args:
        performance: From :func:`stage_performance`, in panel order.
        panels: Which quantities to show and in what order, from
            ``injected_mt``, ``retained_mt``, ``recycled_mt``, ``brine_mm3``,
            ``retention_pct`` and ``requested`` (a paired requested-against-
            realized panel). Defaults to all six.
        keys: Short labels for the categorical axis, one per entry. Defaults to
            the first character of each label, which gives A, B, C, D, E.
        mass_unit: Label for the CO2 mass axes.
        ncols: Panels per row. Defaults to three, or two when four or fewer
            panels are shown.

    Returns:
        The figure.

    Raises:
        ValueError: On an unknown panel name.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    specs = {
        "injected_mt": ("cumulative CO2 injected", mass_unit, "#4c72b0", "{:.2f}"),
        "retained_mt": ("CO2 stored", mass_unit, "#55a868", "{:.2f}"),
        "recycled_mt": ("cumulative CO2 produced (recycled)", mass_unit, "#dd8452", "{:.2f}"),
        "brine_mm3": ("cumulative brine produced", "Mm3", "#4c9fd0", "{:.2f}"),
        "retention_pct": ("CO2 retention efficiency", "%", "#8172b3", "{:.2f}"),
        "requested": ("requested vs realized cumulative injection", mass_unit, None, None),
    }
    wanted = panels or list(specs)
    unknown = [name for name in wanted if name not in specs]
    if unknown:
        raise ValueError(f"Unknown panel(s) {unknown}. Choose from {list(specs)}.")

    labels = list(performance)
    ticks = keys or [label[0] for label in labels]
    x = np.arange(len(labels))

    def value(field):
        return np.array([performance[label].get(field, np.nan) for label in labels])

    columns = ncols or (2 if len(wanted) <= 4 else 3)
    rows = -(-len(wanted) // columns)
    fig, grid = plt.subplots(rows, columns, figsize=(4.7 * columns, 4.0 * rows), squeeze=False)
    axes = [ax for row in grid for ax in row]
    for ax in axes[len(wanted) :]:
        ax.set_visible(False)

    for n, field in enumerate(wanted):
        ax = axes[n]
        title, unit, colour, fmt = specs[field]

        if field == "requested":
            requested, realized = value("requested_mt"), value("injected_mt")
            if np.isfinite(requested).any():
                width = 0.38
                ax.bar(x - width / 2, requested, width, label="requested", color="0.6")
                ax.bar(x + width / 2, realized, width, label="realized", color="#c44e52")
                # One annotation per pair rather than a label on each bar: the
                # pairs are near-identical, so two numbers a few pixels apart
                # collide, and the quantity worth reading is the gap.
                for m, (want, got) in enumerate(zip(requested, realized)):
                    if not (np.isfinite(want) and np.isfinite(got)):
                        continue
                    gap = 100.0 * (want - got) / want if want else float("nan")
                    ax.annotate(
                        f"{got:.2f}\n{gap:+.3f}%",
                        (m, max(want, got)),
                        textcoords="offset points",
                        xytext=(0, 3),
                        ha="center",
                        fontsize=7,
                    )
                ax.set_ylim(0, float(np.nanmax([requested, realized])) * 1.22)
                ax.legend(fontsize=8, loc="lower left")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "requested injection not supplied",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="0.4",
                )
        else:
            heights = value(field)
            bars = ax.bar(x, heights, 0.6, color=colour)
            ax.bar_label(bars, fmt=fmt, fontsize=7, padding=2)
            span = float(np.nanmax(heights) - np.nanmin(heights))
            top = float(np.nanmax(heights))
            # A spread this small is solver noise, not signal. Exact equality is
            # the wrong test: two runs of the same fixed total agree to nine
            # figures, not to the bit, and a windowed axis would magnify the
            # last of them into a visible difference.
            if span < 1e-3 * abs(top):
                ax.set_ylim(0, top * 1.15)
            elif span < 0.15 * top:
                # Percentages and near-identical masses need a windowed axis; a
                # zero-based one renders a five-point spread as equal bars.
                margin = max(span * 0.9, top * 0.01)
                ax.set_ylim(float(np.nanmin(heights)) - margin, top + margin)

        ax.set(title=f"({chr(97 + n)}) {title}", ylabel=unit)
        ax.set_xticks(x, ticks)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


#: Order and display names of the objective's cash-flow terms.
CASH_TERMS = (
    ("storage revenue", "CO2 storage\nrevenue"),
    ("injection cost", "CO2 injection\ncost"),
    ("recycling cost", "CO2 recycling\ncost"),
    ("brine disposal", "brine production\n& treatment"),
)


def financial_breakdown(summaries: dict[str, Any], objective: Any) -> dict[str, dict[str, float]]:
    """Each schedule's objective split into its cash-flow terms.

    Delegates to the objective's own ``breakdown``, so the terms are the ones
    the optimizer actually summed. Recomputing them from reported masses would
    reproduce them closely and agree by luck rather than by construction --
    and a decomposition that does not close is worse than none.

    Args:
        summaries: ``{label: SummaryData}``.
        objective: An objective exposing ``breakdown`` and ``unit``.

    Returns:
        ``{label: {term: value, ..., "cash flow": total}}``.
    """
    return {label: objective.breakdown(summary) for label, summary in summaries.items()}


def plot_financial_performance(
    breakdowns: dict[str, dict[str, float]],
    *,
    keys: list[str] | None = None,
    unit: str = "MEUR",
    reference: str | None = None,
    optimum: str | None = None,
):
    """Financial objective by representation, and where the gain comes from.

    **(a)** The objective for each schedule representation, on a zero-based
    axis. A windowed axis would make the differences look larger than they are,
    and the point of the panel is that the improvement is real at full scale.

    **(b)** A waterfall from the reference case to the optimum, decomposing the
    change into the objective's own cash-flow terms. Costs that fall appear as
    positive contributions and costs that rise as negative ones, since what is
    plotted is each term's contribution to the change in objective. The bars
    close on the final total by construction: they are differences of the terms
    the objective summed, not independent estimates.

    Args:
        breakdowns: From :func:`financial_breakdown`, in panel order.
        keys: Short labels for the categorical axis, one per entry.
        unit: Objective unit, for the axis labels.
        reference: Which entry the waterfall starts from. Defaults to the first.
        optimum: Which entry it ends at. Defaults to the last.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = list(breakdowns)
    ticks = keys or [label[0] for label in labels]
    start = reference or labels[0]
    end = optimum or labels[-1]
    totals = np.array([breakdowns[label]["cash flow"] for label in labels])

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.2))

    # --- (a) objective by representation -------------------------------------
    bars = left.bar(np.arange(len(labels)), totals, 0.6, color="#4c72b0")
    base = breakdowns[start]["cash flow"]
    for n, (bar, total) in enumerate(zip(bars, totals)):
        text = f"{total:,.1f}"
        if labels[n] != start:
            text += f"\n{100.0 * (total - base) / abs(base):+.1f}% vs {ticks[0]}"
        left.annotate(
            text,
            (bar.get_x() + bar.get_width() / 2, total),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )
    left.set_xticks(np.arange(len(labels)), ticks)
    # Zero-based deliberately: a truncated axis would exaggerate the differences.
    left.set_ylim(0, float(totals.max()) * 1.22)
    left.set(
        title="(a) financial objective by representation", ylabel=f"Financial objective [{unit}]"
    )
    left.grid(axis="y", alpha=0.3)

    # --- (b) waterfall from reference to optimum -----------------------------
    deltas = [(name, breakdowns[end][key] - breakdowns[start][key]) for key, name in CASH_TERMS]
    names = [ticks[labels.index(start)]] + [n for n, _ in deltas] + [ticks[labels.index(end)]]
    steps = [d for _, d in deltas]

    running = breakdowns[start]["cash flow"]
    x = np.arange(len(names))
    right.bar(0, running, 0.6, color="0.55")
    right.annotate(
        f"{running:,.1f}",
        (0, running),
        textcoords="offset points",
        xytext=(0, 4),
        ha="center",
        fontsize=8,
    )
    for n, step in enumerate(steps, start=1):
        bottom = running if step >= 0 else running + step
        right.bar(n, abs(step), 0.6, bottom=bottom, color="#55a868" if step >= 0 else "#c44e52")
        right.annotate(
            f"{step:+,.1f}",
            (n, bottom + abs(step)),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8,
        )
        # Connector to the next bar's base, so the steps read as a chain.
        right.plot([n - 0.3, n + 0.3], [running, running], color="0.6", lw=0.8, zorder=0)
        running += step
        right.plot([n - 0.3, n + 0.3], [running, running], color="0.6", lw=0.8, zorder=0)
    right.bar(len(names) - 1, running, 0.6, color="0.35")
    right.annotate(
        f"{running:,.1f}",
        (len(names) - 1, running),
        textcoords="offset points",
        xytext=(0, 4),
        ha="center",
        fontsize=8,
    )

    right.set_xticks(x, names, fontsize=8)
    right.set_ylim(0, max(float(totals.max()), running) * 1.22)
    right.set(
        title=f"(b) value from {ticks[labels.index(start)]} to {ticks[labels.index(end)]}",
        ylabel=f"Financial objective [{unit}]",
    )
    right.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


#: One colour per representation, reference first. Grey marks the reference
#: because it is the thing being improved on rather than a competitor; the rest
#: run light to dark so the ladder reads as a progression.
STAGE_COLOURS = ("0.6", "#a6cee3", "#5aa0d0", "#2f7ab8", "#14508c")


def well_allocation(
    rates: dict[str, Any], injectors: list[str], objective: Any, *, years: float
) -> dict[str, np.ndarray]:
    """Cumulative CO2 each well injects under each schedule, in megatonnes.

    Integrates the schedule rather than reading a well total from the summary,
    so the answer is the allocation the optimizer chose. The two agree here --
    no injector ever left rate control -- but they are different quantities and
    only one of them is a property of the schedule.

    Args:
        rates: ``{label: (periods, wells) array}`` in sm3/day.
        injectors: Well names, in the column order of the arrays.
        objective: Anything with ``tonnes()``, for the mass conversion.
        years: Operating horizon.

    Returns:
        ``{label: array of len(injectors)}`` in Mt.

    Raises:
        ValueError: When a schedule's column count does not match ``injectors``.
    """
    out = {}
    for label, schedule in rates.items():
        array = np.atleast_2d(np.asarray(schedule, dtype=float))
        if array.shape[1] != len(injectors):
            raise ValueError(
                f"schedule {label!r} has {array.shape[1]} columns for {len(injectors)} injectors."
            )
        days = years * 365.25 / array.shape[0]
        out[label] = np.array([objective.tonnes(v) / 1e6 for v in (array * days).sum(axis=0)])
    return out


def plot_well_allocation(
    allocations: dict[str, np.ndarray],
    injectors: list[str],
    *,
    keys: list[str] | None = None,
    reference: str | None = None,
    colours: tuple[str, ...] = STAGE_COLOURS,
):
    """How each representation distributes the field total across the wells.

    **(a)** Cumulative injection per well, one bar per representation, with the
    equal-allocation line drawn for reference.

    **(b)** The same data as a change against the reference, which is where the
    redistribution is legible: absolute bars of similar height hide a
    reallocation that a difference plot makes obvious. Because the field total is
    fixed, every bar above zero is paid for by one below it, and the panel sums
    to zero for each representation.

    Rate bounds are deliberately not drawn. They constrain rate; this figure
    reports cumulative mass, and a line at a rate limit would be a different
    quantity sharing an axis.

    Args:
        allocations: From :func:`well_allocation`, reference first.
        injectors: Well names, in plotting order.
        keys: Short labels for the legend. Defaults to each label's first word.
        reference: Which entry the difference panel is taken against. Defaults
            to the first.
        colours: One per representation.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = list(allocations)
    ticks = keys or [label.split()[0] for label in labels]
    base = reference or labels[0]
    x = np.arange(len(injectors))
    equal = float(np.mean(allocations[base]))

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 8.6))

    width = 0.8 / len(labels)
    for n, label in enumerate(labels):
        offset = (n - (len(labels) - 1) / 2) * width
        top.bar(
            x + offset, allocations[label], width, label=ticks[n], color=colours[n % len(colours)]
        )
    top.axhline(
        equal,
        color="crimson",
        ls=":",
        lw=1.5,
        label=f"equal allocation ({ticks[0]}): {equal:.2f} Mt/well",
    )
    top.set_xticks(x, injectors)
    top.set(title="(a) cumulative CO2 injection by well", ylabel="Cumulative CO2 injected [Mt]")
    top.legend(fontsize=8, ncol=3)
    top.grid(axis="y", alpha=0.3)

    others = [label for label in labels if label != base]
    width = 0.8 / max(len(others), 1)
    for n, label in enumerate(others):
        offset = (n - (len(others) - 1) / 2) * width
        bottom.bar(
            x + offset,
            allocations[label] - allocations[base],
            width,
            label=ticks[labels.index(label)],
            color=colours[labels.index(label) % len(colours)],
        )
    bottom.axhline(0.0, color="black", lw=1.0)
    # Symmetric about zero, so a reduction reads as plainly as an increase.
    span = (
        max(float(np.abs(allocations[label] - allocations[base]).max()) for label in others)
        if others
        else 1.0
    )
    bottom.set_ylim(-span * 1.25, span * 1.25)
    bottom.set_xticks(x, injectors)
    bottom.set(
        title=f"(b) change in cumulative allocation relative to {ticks[0]}",
        ylabel=f"Change vs {ticks[0]} [Mt]",
    )
    bottom.legend(fontsize=8, ncol=4)
    bottom.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


def plot_optimization_performance(
    histories: dict[str, Any],
    increments: list[tuple[str, float]],
    *,
    reference: float | None = None,
    reference_label: str = "A",
    unit: str = "MEUR",
    colours: tuple[str, ...] = STAGE_COLOURS[1:],
    panels: tuple[str, ...] = ("convergence", "increments"),
):
    """How the search progressed, and what each step of freedom was worth.

    **(a)** Best-so-far objective against simulator evaluations, one curve per
    formulation, each ending at its own evaluation count. Because the stages are
    warm-started, a curve begins at its predecessor's optimum rather than at
    zero -- the vertical offsets between curve starts are the continuation
    working, not a plotting artefact.

    **(b)** The increment each added degree of freedom bought, which the
    absolute objective cannot show: four bars of similar height on an absolute
    plot can hide a tenfold difference in what the last one contributed.

    Args:
        histories: ``{label: values}`` in evaluation order. A formulation that
            involved no search is given a single value and drawn as one point.
        increments: ``[(description, value), ...]`` for panel (b), in order.
        reference: The unoptimized case, drawn as a horizontal line.
        reference_label: Its name, for the line's legend entry.
        unit: Objective unit.
        colours: One per history.
        panels: Which of ``convergence`` and ``increments`` to draw. Reporting
            the increments elsewhere is a reason to leave them out here.

    Returns:
        The figure.

    Raises:
        ValueError: On an unknown panel name.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    known = ("convergence", "increments")
    unknown = [p for p in panels if p not in known]
    if unknown:
        raise ValueError(f"Unknown panel(s) {unknown}. Choose from {list(known)}.")

    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 5.4), squeeze=False)
    slots = dict(zip(panels, axes[0]))
    left, right = slots.get("convergence"), slots.get("increments")

    for n, (label, values) in enumerate(histories.items() if left is not None else ()):
        values = np.atleast_1d(np.asarray(values, dtype=float))
        best = np.maximum.accumulate(values)
        x = np.arange(1, best.size + 1)
        colour = colours[n % len(colours)]
        if best.size == 1:
            # No search: one evaluation, drawn as a point rather than a line
            # that would imply a trajectory it does not have.
            left.plot(x, best, "o", ms=9, color=colour, label=f"{label} (no search)")
        else:
            left.plot(x, best, "-", lw=2.0, color=colour, label=label)
        # Curves start where their predecessor finished, so end labels land on
        # top of the next curve; a background keeps them readable.
        left.annotate(
            f"{best[-1]:,.1f}",
            (x[-1], best[-1]),
            textcoords="offset points",
            xytext=(8, -3),
            fontsize=8,
            color=colour,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.2},
        )

    if left is not None and reference is not None:
        left.axhline(
            reference,
            color="0.45",
            ls="--",
            lw=1.4,
            label=f"{reference_label} reference, {reference:,.1f}",
        )
    if left is None:
        pass
    else:
        left.set(
            xlabel="Cumulative reservoir-simulation evaluations",
            ylabel=f"Best-so-far financial objective [{unit}]",
            title="optimization convergence"
            if len(panels) == 1
            else "(a) optimization convergence",
        )
        left.margins(x=0.12)
        left.grid(alpha=0.3)
        left.legend(fontsize=8, loc="lower right")

    if right is None:
        fig.tight_layout()
        return fig

    names = [name for name, _ in increments]
    values = np.array([value for _, value in increments], dtype=float)
    x = np.arange(len(values))
    bars = right.bar(x, values, 0.6, color=[colours[n % len(colours)] for n in range(len(values))])
    right.bar_label(bars, fmt="%+.1f", fontsize=9, padding=3)
    right.set_xticks(x, names, fontsize=8)
    right.set(
        ylabel=f"Incremental financial value [{unit}]",
        title="value gained from increasing scheduling flexibility"
        if len(panels) == 1
        else "(b) value gained from increasing scheduling flexibility",
    )
    right.set_ylim(0, float(values.max()) * 1.2)
    right.grid(axis="y", alpha=0.3)
    for tick in right.get_xticklabels():
        tick.set_rotation(18)
        tick.set_ha("right")

    fig.tight_layout()
    return fig


def plot_value_waterfall(
    values: dict[str, float],
    transitions: list[tuple[str, str]],
    *,
    groups: tuple[tuple[str, list[str]], ...] = (),
    summaries: list[tuple[str, str, str]] | None = None,
    unit: str = "MEUR",
    reference_colour: str = "0.62",
    optimized_colour: str = "#2f7ab8",
    gain_colour: str = "#55a868",
):
    """Progressive value across representations, as a stepped waterfall.

    The representations stay the visual anchors -- one bar each at its absolute
    objective -- with the increment between adjacent pairs drawn as a floating
    bar on the connector. A conventional waterfall would replace the anchors
    with the increments and lose the ability to read an absolute value off the
    axis, which is the thing a reader wants first.

    Args:
        values: ``{label: objective}`` in order.
        transitions: ``[(short, description), ...]``, one per adjacent pair.
        groups: ``[(heading, [labels]), ...]`` drawn above the bars with a
            separator between them. Use it to keep a non-optimized benchmark
            visually apart from the optimized cases.
        summaries: ``[(first, last, text), ...]`` drawn as spanning brackets.
        unit: Objective unit.
        reference_colour: Bars in the first group.
        optimized_colour: Bars in later groups.
        gain_colour: The floating increment bars.

    Returns:
        The figure.

    Raises:
        ValueError: When ``transitions`` does not have one entry per adjacent
            pair -- a silently short list would drop an increment from a figure
            whose whole purpose is that they add up.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = list(values)
    if len(transitions) != len(labels) - 1:
        raise ValueError(
            f"{len(transitions)} transitions for {len(labels)} representations; "
            f"expected {len(labels) - 1}."
        )

    first_group = set(groups[0][1]) if groups else set()
    heights = np.array([values[label] for label in labels], dtype=float)
    x = np.arange(len(labels), dtype=float) * 2.0  # room for the increments

    low = float(heights.min())
    high = float(heights.max())
    span = high - low
    # Bars stand on `base`, leaving a clear strip beneath for the spanning
    # summaries. Drawn at the axis floor they would sit on top of the bars.
    base = low - span * 0.30
    floor = base - span * 0.30
    ceiling = high + span * 0.42

    fig, ax = plt.subplots(figsize=(12.5, 7.2))

    for n, label in enumerate(labels):
        colour = reference_colour if label in first_group or not groups else optimized_colour
        ax.bar(x[n], heights[n] - base, 1.0, bottom=base, color=colour, zorder=2)
        ax.annotate(
            f"{heights[n]:,.1f}",
            (x[n], heights[n]),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=10,
            fontweight="bold",
            zorder=4,
        )

    for n, (short, description) in enumerate(transitions):
        start, end = heights[n], heights[n + 1]
        mid = (x[n] + x[n + 1]) / 2.0
        ax.bar(mid, end - start, 0.7, bottom=start, color=gain_colour, zorder=2)
        # Connectors, as a waterfall has: the increment leaves one bar's top and
        # arrives at the next.
        ax.plot([x[n] + 0.5, mid + 0.35], [start, start], color="0.45", lw=0.9, zorder=1)
        ax.plot([mid - 0.35, x[n + 1] - 0.5], [end, end], color="0.45", lw=0.9, zorder=1)
        ax.annotate(
            f"{end - start:+,.1f}\n{description}",
            (mid, start),
            textcoords="offset points",
            xytext=(0, -8),
            ha="center",
            va="top",
            fontsize=8.5,
            zorder=4,
        )
        ax.annotate(
            short,
            (mid, ceiling),
            textcoords="offset points",
            xytext=(0, -12),
            ha="center",
            fontsize=8,
            color="0.35",
        )

    if len(groups) > 1:
        boundary = (x[len(groups[0][1]) - 1] + x[len(groups[0][1])]) / 2.0
        ax.axvline(boundary, color="0.75", ls="--", lw=1.2, zorder=0)
        used = 0
        for heading, members in groups:
            centre = float(np.mean(x[used : used + len(members)]))
            ax.annotate(
                heading,
                (centre, ceiling),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=10,
                fontweight="bold",
            )
            used += len(members)

    for n, (start, end, text) in enumerate(summaries or []):
        a, b = labels.index(start), labels.index(end)
        level = floor + span * (0.08 + 0.13 * n)
        ax.annotate(
            "",
            (x[a], level),
            xytext=(x[b], level),
            arrowprops={
                "arrowstyle": "|-|",
                "color": "0.4",
                "lw": 1.0,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        ax.annotate(
            text,
            ((x[a] + x[b]) / 2.0, level),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8.5,
            color="0.25",
        )

    ax.set_xticks(x, labels)
    ax.set_ylim(floor, ceiling)
    ax.set_xlim(x[0] - 1.2, x[-1] + 1.2)
    ax.set_ylabel(f"Financial objective [{unit}]")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig
