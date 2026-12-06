"""Top views of the CO2 plume, from restart files.

A summary curve says how much CO2 came back; it cannot say *where* it went. For
a storage study that is the question -- a schedule that stores the same mass in
a different place is a different plan -- so these read the restart file and map
the plume in the plan view an operator would recognise.

Restart output is off during an optimisation: a hundred and thirty evaluations
of it would be tens of gigabytes. The two cases that matter, the baseline and
the winning schedule, are re-run once each with ``restart_output=True``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np

from runsim.io import fields

__all__ = [
    "restart_steps",
    "interval_map",
    "plot_reservoir_response",
    "producer_exposure",
    "plume_map",
    "plume_volume_map",
    "plume_footprint",
    "plot_plume_maps",
    "plot_plume_difference",
    "plot_footprint_history",
]

#: Gas saturation below which a cell is not considered part of the plume.
#: The relative-permeability table gives a critical gas saturation of 0.18, so
#: anything under it is immobile; this is deliberately lower, because immobile
#: CO2 is still CO2 that arrived and still marks where the plume reached.
PLUME_THRESHOLD = 0.02


# The reading itself lives in runsim.io.fields, so that an objective can use it
# too -- it used to be private here, which is why nothing outside the plotting
# code could read a cell field. These are thin aliases, kept so the call sites
# below read as they did.
_grid = fields.grid
_restart = fields.restart
_active_index = fields.active_index


def _field(unrst: str | Path, quantity: str, step: int) -> np.ndarray:
    return fields.cell_field(unrst, quantity, step)


def restart_steps(unrst: str | Path, quantity: str = "SGAS") -> int:
    """How many report steps the restart file holds for ``quantity``."""
    return fields.n_report_steps(unrst, quantity)


def plume_map(
    egrid: str | Path,
    unrst: str | Path,
    *,
    step: int = -1,
    quantity: str = "SGAS",
    reduce: str = "max",
) -> np.ndarray:
    """An ``(ny, nx)`` plan view of one restart step.

    Args:
        egrid: The run's ``.EGRID``.
        unrst: The run's unified restart file.
        step: Which report step; ``-1`` is the last.
        quantity: Restart keyword, ``SGAS`` by default.
        reduce: How to collapse each vertical column.

            ``max``
                The largest value anywhere in the column. This is the plume
                *footprint*: CO2 is buoyant, so it sits at the top of the
                structure, and a column average would dilute it to nothing
                against twenty-two layers of brine.
            ``mean``
                Pore-volume weighted average over the column.
            ``sum``
                Column total, for an extensive quantity.

    Returns:
        ``(ny, nx)``, with ``NaN`` wherever the whole column is inactive, so
        the field outline reads as blank rather than as zero saturation.

    Raises:
        ValueError: On an unknown ``reduce``.
    """
    if reduce not in {"max", "mean", "sum"}:
        raise ValueError(f"reduce must be 'max', 'mean' or 'sum', not {reduce!r}")

    grid = _grid(str(egrid))
    nx, ny, nz = grid.get_nx(), grid.get_ny(), grid.get_nz()
    values = _field(unrst, quantity, step)

    field = np.full(nx * ny * nz, np.nan)
    active = _active_index(str(egrid))
    if values.size != active.size:
        raise ValueError(
            f"{quantity} has {values.size:,} values for {active.size:,} active cells."
        )
    field[active] = values
    cube = field.reshape(nz, ny, nx)

    # Columns outside the field outline are inactive top to bottom, so their
    # reduction is legitimately undefined -- NaN is what we want plotted, and
    # numpy warns about it once per call rather than staying quiet.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if reduce == "max":
            return np.nanmax(cube, axis=0)
        if reduce == "sum":
            return np.nansum(cube, axis=0)
        return np.nanmean(cube, axis=0)


def plume_volume_map(
    egrid: str | Path,
    init: str | Path,
    unrst: str | Path,
    *,
    step: int = -1,
    quantity: str = "SGAS",
) -> np.ndarray:
    """An ``(ny, nx)`` map of CO2 reservoir volume per column, in thousand rm3.

    The saturation footprint answers "did CO2 reach here". By late in a project
    it answers yes almost everywhere, and stops discriminating between
    schedules. This answers "how much is here", by weighting saturation with the
    pore volume it sits in, so a thick high-porosity column and a thin tight one
    no longer look the same.

    Args:
        egrid: The run's ``.EGRID``.
        init: The run's ``.INIT``, for ``PORV``.
        unrst: The run's unified restart file.
        step: Which report step; ``-1`` is the last.
        quantity: Saturation keyword to weight.

    Returns:
        ``(ny, nx)`` in 10^3 rm3, ``NaN`` on wholly inactive columns.
    """
    from resdata.resfile import ResdataFile  # noqa: PLC0415

    grid = _grid(str(egrid))
    nx, ny, nz = grid.get_nx(), grid.get_ny(), grid.get_nz()
    saturation = _field(unrst, quantity, step)

    porv_all = np.asarray(ResdataFile(str(init))["PORV"][0], dtype=float)
    porv = porv_all[porv_all > 0] if porv_all.size != saturation.size else porv_all
    if porv.size != saturation.size:
        raise ValueError(
            f"PORV has {porv.size:,} usable values for {saturation.size:,} {quantity} values."
        )

    field = np.full(nx * ny * nz, np.nan)
    active = _active_index(str(egrid))
    field[active] = saturation * porv / 1e3
    with np.errstate(invalid="ignore"):
        return np.nansum(field.reshape(nz, ny, nx), axis=0)


def interval_map(
    egrid: str | Path,
    init: str | Path,
    unrst: str | Path,
    *,
    keyword: str,
    step: int = -1,
    layers: tuple[int, int] | None = None,
    weighted: bool = True,
) -> np.ndarray:
    """A pore-volume weighted plan view of one property over a layer interval.

    Args:
        egrid: The run's ``.EGRID``.
        init: The run's ``.INIT``, for ``PORV``.
        unrst: The run's unified restart file.
        keyword: Restart keyword -- ``SGAS``, ``PRESSURE``, ``SWAT``.
        step: Report step; ``-1`` is the last.
        layers: Inclusive 1-based ``(first, last)`` to average over. ``None``
            takes the whole column.
        weighted: Weight by pore volume. A thick high-porosity cell and a thin
            tight one contribute equally to an unweighted mean, which for a
            saturation is not what the eye should be told.

    Returns:
        ``(ny, nx)``, ``NaN`` where the interval holds no active cells.
    """
    from resdata.resfile import ResdataFile  # noqa: PLC0415

    grid = _grid(str(egrid))
    nx, ny, nz = grid.get_nx(), grid.get_ny(), grid.get_nz()
    values = _field(unrst, keyword, step)

    porv_all = np.asarray(ResdataFile(str(init))["PORV"][0], dtype=float)
    porv = porv_all[porv_all > 0] if porv_all.size != values.size else porv_all
    if porv.size != values.size:
        raise ValueError(
            f"PORV has {porv.size:,} usable values for {values.size:,} {keyword} values."
        )

    active = _active_index(str(egrid))
    numerator = np.full(nx * ny * nz, np.nan)
    denominator = np.full(nx * ny * nz, np.nan)
    weight = porv if weighted else np.ones_like(porv)
    numerator[active] = values * weight
    denominator[active] = weight

    first, last = layers or (1, nz)
    window = slice(first - 1, last)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        top = np.nansum(numerator.reshape(nz, ny, nx)[window], axis=0)
        bottom = np.nansum(denominator.reshape(nz, ny, nx)[window], axis=0)
    return np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1.0), np.nan)


def plot_reservoir_response(
    cases: dict[str, tuple[Any, Any, Any]],
    *,
    step: int,
    layers: tuple[int, int] | None = None,
    heads: dict[str, tuple[int, int]] | None = None,
    injectors: list[str] | None = None,
    label_wells: list[str] | None = None,
    years_per_step: float = 0.5,
    properties: tuple[str, ...] = ("SGAS", "PRESSURE"),
    panel_height: float = 9.0,
):
    """Saturation and pressure for two cases, and the difference between them.

    Six panels: saturation for each case and their difference on the top row,
    pressure below. The two case panels in each row share a colour scale, and
    each difference panel is symmetric about zero, so a gain and a loss of the
    same size are drawn with the same weight.

    Args:
        cases: ``{label: (egrid, init, unrst)}``, reference first.
        step: Report step to map.
        layers: Inclusive 1-based interval to average over.
        heads: ``{well: (i, j)}``, 1-based, drawn on every panel.
        injectors: Which of them to draw as injectors.
        label_wells: Which to name. ``None`` names all of ``heads``.
        years_per_step: For the title.
        properties: Which restart keywords to map, one row each. A single
            entry gives a 1x3 figure with much larger maps, which is what the
            difference panel needs to be inspectable.
        panel_height: Height of one row, in inches.

    Returns:
        ``(figure, differences)`` -- the second a ``{keyword: (ny, nx) array}``
        of the difference maps, so the comparison can be quantified rather than
        only looked at.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = list(cases)
    reference, optimum = labels[0], labels[-1]
    year = step * years_per_step

    maps, differences = {}, {}
    for keyword in properties:
        for label, (egrid, init, unrst) in cases.items():
            maps[(keyword, label)] = interval_map(
                egrid, init, unrst, keyword=keyword, step=step, layers=layers
            )
        differences[keyword] = maps[(keyword, optimum)] - maps[(keyword, reference)]

    window = _crop(*maps.values())
    known = {
        "SGAS": ("CO2 saturation", "inferno_r", "[-]"),
        "SWAT": ("water saturation", "Blues", "[-]"),
        "PRESSURE": ("reservoir pressure", "viridis", "[bar]"),
    }
    rows = [(k, *known.get(k, (k, "viridis", ""))) for k in properties]

    # The reservoir is tall and narrow, so panel width follows its aspect
    # rather than a fixed number -- a wide figure would be mostly margin.
    fig, grid = plt.subplots(
        len(rows),
        3,
        figsize=(0.62 * panel_height * 3, panel_height * len(rows)),
        squeeze=False,
    )
    for r, (keyword, title, cmap, unit) in enumerate(rows):
        shared = [maps[(keyword, label)][window] for label in labels]
        low = float(np.nanmin(shared))
        high = float(np.nanmax(shared))
        for c, label in enumerate(labels):
            ax = grid[r][c]
            plan = maps[(keyword, label)][window]
            ax.imshow(np.isfinite(plan), origin="lower", cmap="Greys", vmin=0, vmax=6)
            image = ax.imshow(plan, origin="lower", cmap=cmap, vmin=low, vmax=high)
            ax.set_title(f"({'abcdef'[r * 3 + c]}) {title} - {label}", fontsize=12)
            _panel_wells(ax, heads, injectors, label_wells, window)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(image, ax=grid[r][:2], shrink=0.72, label=f"{title} {unit}")

        ax = grid[r][2]
        delta = differences[keyword][window]
        span = float(np.nanmax(np.abs(delta)))
        ax.imshow(np.isfinite(delta), origin="lower", cmap="Greys", vmin=0, vmax=6)
        diff = ax.imshow(delta, origin="lower", cmap="RdBu_r", vmin=-span, vmax=span)
        ax.set_title(
            f"({'abcdef'[r * 3 + 2]}) delta {title} - {optimum} - {reference}", fontsize=12
        )
        _panel_wells(ax, heads, injectors, label_wells, window)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(diff, ax=ax, shrink=0.72, label=f"change {unit}")

    interval = f"layers {layers[0]}-{layers[1]}" if layers else "all layers"
    fig.suptitle(f"Year {year:.0f}, pore-volume weighted over {interval}", y=1.0)
    return fig, differences


def _panel_wells(ax, heads, injectors, label_wells, window):
    """Well markers on one panel, in the cropped frame."""
    if not heads:
        return
    shifted = {w: (i - window[1].start, j - window[0].start) for w, (i, j) in heads.items()}
    named = set(label_wells) if label_wells is not None else set(shifted)
    for well, (i, j) in shifted.items():
        _wells(ax, {well: (i, j)}, injectors, label=well in named)


def plume_footprint(
    egrid: str | Path,
    unrst: str | Path,
    *,
    quantity: str = "SGAS",
    threshold: float = PLUME_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Plume area at every report step.

    Area rather than saturation, because that is the quantity a containment
    argument is made in: how far the CO2 has spread, not how concentrated it is.

    Returns:
        ``(steps, area_km2)``.
    """
    grid = _grid(str(egrid))

    # Column footprint area, from the cell centres of the top layer.
    corners = np.asarray([grid.get_cell_corner(c, ijk=(0, 0, 0)) for c in range(8)], dtype=float)
    dx = float(np.ptp(corners[:, 0])) or 1.0
    dy = float(np.ptp(corners[:, 1])) or 1.0
    cell_km2 = dx * dy / 1e6

    n = restart_steps(unrst, quantity)
    areas = np.zeros(n)
    for step in range(n):
        plan = plume_map(egrid, unrst, step=step, quantity=quantity, reduce="max")
        areas[step] = np.count_nonzero(plan > threshold) * cell_km2
    return np.arange(n), areas


def _panel_map(case, step, quantity, init):
    """One panel's data: saturation footprint, or CO2 volume when ``init`` is given.

    Saturation answers "did CO2 reach here", which by late in a project is yes
    almost everywhere and stops telling the schedules apart. Volume answers "how
    much is here", which keeps discriminating.
    """
    egrid, unrst = case[0], case[1]
    if init is None:
        return plume_map(egrid, unrst, step=step, quantity=quantity, reduce="max"), "column max"
    return (
        plume_volume_map(egrid, init, unrst, step=step, quantity=quantity),
        "10^3 rm3 per column",
    )


def _crop(*maps: np.ndarray) -> tuple[slice, slice]:
    """Rows and columns where any of the maps has data.

    The grid is a bounding box and most of it is inactive, so an uncropped plan
    view is mostly empty margin.
    """
    finite = np.zeros_like(maps[0], dtype=bool)
    for m in maps:
        finite |= np.isfinite(m)
    rows, cols = np.where(finite)
    return (
        slice(max(rows.min() - 2, 0), rows.max() + 3),
        slice(max(cols.min() - 2, 0), cols.max() + 3),
    )


def _wells(
    ax, heads: dict[str, tuple[int, int]] | None, injectors: list[str] | None, label: bool = True
):
    from matplotlib.patheffects import withStroke  # noqa: PLC0415

    if not heads:
        return
    halo = [withStroke(linewidth=2.0, foreground="white")]
    for well, (i, j) in heads.items():
        is_injector = injectors is None or well in injectors
        ax.plot(
            i - 1,
            j - 1,
            "^" if is_injector else "v",
            ms=6,
            mfc="red" if is_injector else "royalblue",
            mec="white",
            mew=0.8,
            zorder=4,
        )
        if label:
            ax.annotate(
                well,
                (i - 1, j - 1),
                textcoords="offset points",
                xytext=(5, 3),
                fontsize=5.5,
                color="black",
                zorder=5,
                path_effects=halo,
            )


def plot_plume_maps(
    cases: dict[str, tuple[Any, Any]],
    *,
    steps: list[int] | None = None,
    years_per_step: float = 0.5,
    quantity: str = "SGAS",
    threshold: float = PLUME_THRESHOLD,
    heads: dict[str, tuple[int, int]] | None = None,
    injectors: list[str] | None = None,
    cmap: str = "inferno_r",
    label_wells: bool = False,
    inits: dict[str, Any] | None = None,
):
    """Plan views of each case at several times, on one shared colour scale.

    Args:
        cases: ``{label: (egrid, unrst)}``, typically the baseline and the
            optimised schedule.
        steps: Report steps to show. Defaults to four spread over the run.
        years_per_step: For titling; the deck steps six months.
        heads: ``{well: (i, j)}``, 1-based, to draw on every panel.
        injectors: Which of them are injectors, drawn red.
        label_wells: Name each well. Off by default -- twenty names on a panel
            this size is unreadable, and the difference plot carries them.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = list(cases)
    n_steps_available = min(restart_steps(u, quantity) for _, u in cases.values())
    if steps is None:
        steps = [int(round(f * (n_steps_available - 1))) for f in (0.25, 0.5, 0.75, 1.0)]
    steps = [s if s >= 0 else n_steps_available + s for s in steps]

    maps, scale = {}, "column max"
    for label, case in cases.items():
        for step in steps:
            maps[(label, step)], scale = _panel_map(case, step, quantity, (inits or {}).get(label))
    window = _crop(*maps.values())
    high = max(np.nanmax(m) for m in maps.values())

    fig, axes = plt.subplots(
        len(labels),
        len(steps),
        figsize=(3.1 * len(steps), 3.8 * len(labels)),
        squeeze=False,
    )
    for r, label in enumerate(labels):
        for c, step in enumerate(steps):
            ax = axes[r][c]
            plan = maps[(label, step)][window]
            shown = np.where(plan > threshold, plan, np.nan)
            ax.imshow(np.isfinite(plan), origin="lower", cmap="Greys", vmin=0, vmax=6)
            image = ax.imshow(shown, origin="lower", cmap=cmap, vmin=threshold, vmax=high)
            _wells(
                ax,
                {
                    w: (i - window[1].start, j - window[0].start)
                    for w, (i, j) in (heads or {}).items()
                },
                injectors,
                label=label_wells,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{step * years_per_step:.0f} years", fontsize=10)
            if c == 0:
                ax.set_ylabel(label, fontsize=10)

    fig.colorbar(image, ax=axes, shrink=0.75, label=f"{quantity} ({scale})")
    return fig


def plot_plume_difference(
    baseline: tuple[Any, Any],
    optimized: tuple[Any, Any],
    *,
    step: int = -1,
    quantity: str = "SGAS",
    years_per_step: float = 0.5,
    heads: dict[str, tuple[int, int]] | None = None,
    injectors: list[str] | None = None,
    labels: tuple[str, str] = ("baseline", "optimized"),
    inits: tuple[Any, Any] | None = None,
):
    """The two plumes side by side, and what the optimiser moved.

    The third panel is the one worth reading: red is CO2 the optimised schedule
    put somewhere the baseline did not, blue is where it took CO2 away. A
    schedule that stores more is only interesting if you can see where it
    decided to store it.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    a, scale = _panel_map(baseline, step, quantity, (inits or (None, None))[0])
    b, _ = _panel_map(optimized, step, quantity, (inits or (None, None))[1])
    window = _crop(a, b)
    a, b = a[window], b[window]
    heads = {w: (i - window[1].start, j - window[0].start) for w, (i, j) in (heads or {}).items()}

    n = restart_steps(optimized[1], quantity)
    year = (n - 1 if step in (-1, n - 1) else step) * years_per_step

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4))
    high = float(np.nanmax([np.nanmax(a), np.nanmax(b)]))

    floor = PLUME_THRESHOLD if inits is None else 0.0
    for ax, plan, title in zip(axes[:2], (a, b), labels):
        ax.imshow(np.isfinite(plan), origin="lower", cmap="Greys", vmin=0, vmax=6)
        image = ax.imshow(
            np.where(plan > floor, plan, np.nan),
            origin="lower",
            cmap="inferno_r",
            vmin=floor,
            vmax=high,
        )
        _wells(ax, heads, injectors)
        ax.set_title(f"{title}, {year:.0f} years")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=axes[:2], shrink=0.7, label=f"{quantity} ({scale})")

    delta = b - a
    span = float(np.nanmax(np.abs(delta))) or 1.0
    axes[2].imshow(np.isfinite(delta), origin="lower", cmap="Greys", vmin=0, vmax=6)
    diff = axes[2].imshow(delta, origin="lower", cmap="RdBu_r", vmin=-span, vmax=span)
    _wells(axes[2], heads, injectors)
    axes[2].set_title(f"{labels[1]} - {labels[0]}")
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    fig.colorbar(diff, ax=axes[2], shrink=0.7, label=f"change, {scale}")
    return fig


def plot_footprint_history(
    cases: dict[str, tuple[Any, Any]],
    *,
    quantity: str = "SGAS",
    threshold: float = PLUME_THRESHOLD,
    years_per_step: float = 0.5,
):
    """Plume area against time, one line per case.

    Spreading is not automatically bad -- a wider plume contacts more rock and
    dissolves faster -- but it is what a containment argument has to address,
    so it is worth seeing whether the optimiser bought its retention by
    spreading the CO2 or by keeping it away from the producers.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, (egrid, unrst) in cases.items():
        steps, area = plume_footprint(egrid, unrst, quantity=quantity, threshold=threshold)
        ax.plot(steps * years_per_step, area, marker="o", ms=3, lw=1.6, label=label)
    ax.set(
        xlabel="Years",
        ylabel="Plume area [km2]",
        title=f"Plume footprint ({quantity} > {threshold})",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def producer_exposure(
    egrid: str | Path,
    init: str | Path,
    unrst: str | Path,
    completions: dict[str, list[tuple[int, int, int]]],
    *,
    step: int = -1,
    quantity: str = "SGAS",
) -> dict[str, float]:
    """Pore-volume weighted saturation at each well's own perforated cells.

    The question a saturation map cannot answer directly: how much CO2 has
    actually reached the cells a producer is open to. Measured at the
    completions rather than within an arbitrary radius, because the completed
    cells are what the well produces from -- a radius would need a justification
    the geometry does not supply, and would change the answer.

    Args:
        egrid: The run's ``.EGRID``.
        init: The run's ``.INIT``, for ``PORV``.
        unrst: The run's unified restart file.
        completions: ``{well: [(i, j, k), ...]}``, 1-based as decks use.
        step: Report step; ``-1`` is the last.
        quantity: Restart keyword to average.

    Returns:
        ``{well: value}``. A well whose completions all fall in inactive cells
        is omitted rather than reported as zero, which would read as "no CO2
        here" instead of "not measured".
    """
    from resdata.resfile import ResdataFile  # noqa: PLC0415

    grid = _grid(str(egrid))
    values = _field(unrst, quantity, step)
    porv_all = np.asarray(ResdataFile(str(init))["PORV"][0], dtype=float)
    porv = porv_all[porv_all > 0] if porv_all.size != values.size else porv_all

    out: dict[str, float] = {}
    for well, cells in completions.items():
        active = []
        for i, j, k in cells:
            index = grid.get_active_index(ijk=(i - 1, j - 1, k - 1))
            if index >= 0:
                active.append(index)
        if not active:
            continue
        index = np.array(sorted(set(active)))
        out[well] = float(np.average(values[index], weights=porv[index]))
    return out
