"""Plot helpers shared by the example scripts and the notebooks.

Everything here works off :class:`~runsim.results.RunResult` objects, so the
same call renders an OPM Flow run, a JutulDarcy run, or both on one axis.

matplotlib is imported lazily -- the rest of ``runsim`` does not need it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from runsim.io.results import RunResult, compare_series

__all__ = [
    "SIMULATOR_STYLE",
    "plot_field_comparison",
    "plot_well_comparison",
    "plot_timings",
    "plot_layer_map",
    "reservoir_field",
    "simulated_actnum",
    "layer_grid",
    "save_figure",
]

#: One colour and line style per simulator, so figures read consistently.
SIMULATOR_STYLE: dict[str, dict[str, Any]] = {
    "opm-flow": {"color": "#1f77b4", "linestyle": "-", "linewidth": 1.8},
    "jutuldarcy": {"color": "#d62728", "linestyle": "--", "linewidth": 1.8},
}

_UNITS = {
    "FPR": "bar",
    "FPRP": "bar",
    "WBHP": "bar",
    "BHP": "bar",
    "FOPR": "sm3/day",
    "FWPR": "sm3/day",
    "FGPR": "sm3/day",
    "FWIR": "sm3/day",
    "FGIR": "sm3/day",
    "WOPR": "sm3/day",
    "WWPR": "sm3/day",
    "WGIR": "sm3/day",
    "WWIR": "sm3/day",
    "FOPT": "sm3",
    "FWPT": "sm3",
    "FGIT": "sm3",
    "FWIT": "sm3",
    "FGIP": "sm3",
    "FWIP": "sm3",
    "FGIPR": "rm3",
    "FWCT": "-",
    "WWCT": "-",
}


def _style(simulator: str) -> dict[str, Any]:
    return SIMULATOR_STYLE.get(simulator, {"linewidth": 1.5})


def _label(keyword: str, well: str | None = None) -> str:
    unit = _UNITS.get(keyword.upper())
    name = f"{keyword}:{well}" if well else keyword
    return f"{name} [{unit}]" if unit else name


def _years(days: np.ndarray) -> np.ndarray:
    return days / 365.25


# ── Time series ──────────────────────────────────────────────────────────


def plot_field_comparison(
    results: Sequence[RunResult],
    keywords: Sequence[str],
    *,
    title: str | None = None,
    x_unit: str = "years",
    ncols: int = 2,
    figsize: tuple[float, float] | None = None,
):
    """One panel per field keyword, one line per simulator.

    Args:
        results: Runs of the *same* case by different simulators.
        keywords: Field summary keywords, e.g. ``["FPR", "FGIP"]``.
        title: Figure title. Defaults to the case name.
        x_unit: ``"years"`` or ``"days"``.
        ncols: Panels per row.

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    keywords = list(keywords)
    nrows = int(np.ceil(len(keywords) / ncols))
    figsize = figsize or (6.0 * ncols, 3.4 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for ax, keyword in zip(axes.ravel(), keywords, strict=False):
        days, series = compare_series(list(results), keyword)
        if not series:
            ax.text(
                0.5,
                0.5,
                f"{keyword}\nnot reported",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color="0.5",
            )
            ax.set_axis_off()
            continue
        x = _years(days) if x_unit == "years" else days
        for simulator, values in series.items():
            ax.plot(x, values, label=simulator, **_style(simulator))
        ax.set_xlabel(f"Time [{x_unit}]")
        ax.set_ylabel(_label(keyword))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes.ravel()[len(keywords) :]:
        ax.set_axis_off()

    case = results[0].case if results else ""
    fig.suptitle(title or f"{case}: field response", fontsize=12)
    fig.tight_layout()
    return fig


def plot_well_comparison(
    results: Sequence[RunResult],
    keyword: str,
    wells: Sequence[str] | None = None,
    *,
    title: str | None = None,
    x_unit: str = "years",
    ncols: int = 2,
    max_wells: int = 8,
):
    """One panel per well for a single well keyword, one line per simulator."""
    import matplotlib.pyplot as plt

    usable = [r for r in results if r.ok and r.has_summary]
    if not usable:
        raise ValueError("No successful runs with summary data to plot.")

    if wells is None:
        # Wells every simulator reported, so panels are comparable.
        common = set(usable[0].summary().well_names)
        for run in usable[1:]:
            common &= set(run.summary().well_names)
        wells = sorted(common)[:max_wells]
    wells = list(wells)

    nrows = int(np.ceil(len(wells) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 3.0 * nrows), squeeze=False)

    for ax, well in zip(axes.ravel(), wells, strict=False):
        days, series = compare_series(usable, keyword, well=well)
        for simulator, values in series.items():
            ax.plot(
                _years(days) if x_unit == "years" else days,
                values,
                label=simulator,
                **_style(simulator),
            )
        ax.set_title(well, fontsize=10)
        ax.set_xlabel(f"Time [{x_unit}]")
        ax.set_ylabel(_label(keyword))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes.ravel()[len(wells) :]:
        ax.set_axis_off()

    case = usable[0].case
    fig.suptitle(title or f"{case}: {keyword} per well", fontsize=12)
    fig.tight_layout()
    return fig


def plot_timings(results: Sequence[RunResult], *, title: str = "Run time by simulator"):
    """Grouped bar chart of wall-clock time per case and simulator."""
    import matplotlib.pyplot as plt

    cases = list(dict.fromkeys(r.case for r in results))
    simulators = list(dict.fromkeys(r.simulator for r in results))
    lookup = {(r.case, r.simulator): r for r in results}

    x = np.arange(len(cases), dtype=float)
    width = 0.8 / max(len(simulators), 1)

    fig, ax = plt.subplots(figsize=(max(7.0, 1.8 * len(cases)), 4.2))
    for offset, simulator in enumerate(simulators):
        heights, labels = [], []
        for case in cases:
            run = lookup.get((case, simulator))
            heights.append(run.wall_time if (run and run.ok) else 0.0)
            labels.append("" if (run and run.ok) else "failed")
        bars = ax.bar(
            x + offset * width - 0.4 + width / 2,
            heights,
            width,
            label=simulator,
            color=_style(simulator).get("color"),
        )
        ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(cases, rotation=20, ha="right")
    ax.set_ylabel("Wall-clock time [s]")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


# ── Reservoir maps ───────────────────────────────────────────────────────


def _phase_row(quantity: str, n_phases: int, deck: Path) -> int:
    """Row of JutulDarcy's ``Saturations`` array holding a saturation keyword.

    JutulDarcy stores saturations in the canonical phase order -- aqueous,
    liquid, vapour -- keeping only the phases the deck declares. Which row
    a two-phase model's second one is therefore depends on the deck, so read
    the RUNSPEC phase keywords rather than guessing.
    """
    if n_phases >= 3:
        order = ["SWAT", "SOIL", "SGAS"]
    else:
        deck = Path(deck)
        text = deck.read_text(errors="ignore") if deck.is_file() else ""
        order = [
            saturation
            for keyword, saturation in (("WATER", "SWAT"), ("OIL", "SOIL"), ("GAS", "SGAS"))
            if _declares(text, keyword)
        ] or ["SWAT", "SGAS"]

    if quantity not in order:
        raise KeyError(
            f"JutulDarcy result has no {quantity}; this model carries {', '.join(order)}"
        )
    row = order.index(quantity)
    if row >= n_phases:
        raise KeyError(f"JutulDarcy result has no {quantity} ({n_phases} phases present)")
    return row


def _declares(deck_text: str, keyword: str) -> bool:
    """True when a phase keyword appears on a line of its own in the deck."""
    import re  # noqa: PLC0415

    return re.search(rf"^[ \t]*{keyword}[ \t]*(?:--.*)?$", deck_text, re.MULTILINE) is not None


def reservoir_field(result: RunResult, quantity: str = "SGAS", step: int = -1) -> np.ndarray:
    """Per-active-cell values of a reservoir quantity at one report step.

    Understands both simulators' native storage:

    * OPM Flow -- read from the unified restart file (``SGAS``, ``SWAT``,
      ``PRESSURE``).
    * JutulDarcy -- taken from the in-memory ``STATES`` list.

    Both order values by active cell index, so the two are directly comparable.
    """
    quantity = quantity.upper()

    if result.simulator == "jutuldarcy":
        states = result.extra.get("raw", {}).get("STATES")
        if not states:
            raise ValueError("This JutulDarcy result carries no reservoir states.")
        state = states[step]
        if quantity == "PRESSURE":
            # JutulDarcy reports pressure in Pa; the summaries are in bar.
            return np.asarray(state["Pressure"], dtype=float) / 1.0e5
        saturations = np.asarray(state["Saturations"], dtype=float)
        return saturations[_phase_row(quantity, saturations.shape[0], result.deck)]

    from runsim.io.fields import cell_field  # noqa: PLC0415 -- optional dependency

    return cell_field(result.output_dir / f"{result.deck.stem}.UNRST", quantity, step)


def simulated_actnum(result: RunResult, fallback: np.ndarray | None = None) -> np.ndarray:
    """The ACTNUM the simulator actually used, not the one the deck declared.

    Grid processing drops cells the deck counts as active -- pinched-out layers,
    cells below ``MINPV``, cells left with no finite transmissibility. On Norne
    that is 496 cells, and using the deck's ACTNUM to scatter a restart array
    then fails outright. OPM Flow writes what it settled on into the ``.EGRID``,
    which is the honest source.

    Falls back to ``fallback`` (typically the deck's ACTNUM) when no EGRID is
    available, which is the case for JutulDarcy -- it keeps its mesh in memory.
    """
    egrid = result.output_dir / f"{result.deck.stem}.EGRID"
    if egrid.is_file():
        from resdata.grid import Grid  # noqa: PLC0415 -- optional dependency

        return np.asarray(Grid(str(egrid)).export_actnum(), dtype=int)
    if fallback is None:
        raise FileNotFoundError(f"No EGRID at {egrid} and no fallback ACTNUM given.")
    return np.asarray(fallback, dtype=int).ravel()


def layer_grid(
    values: np.ndarray,
    actnum: np.ndarray,
    dims: tuple[int, int, int],
    layer: int,
) -> np.ndarray:
    """Scatter active-cell values into an ``(ny, nx)`` map of one layer.

    Inactive cells come back as NaN so they render as blanks.

    Args:
        values: One value per active cell, in natural (active-index) order.
        actnum: Full-grid ACTNUM, length ``nx * ny * nz``.
        dims: ``(nx, ny, nz)``.
        layer: 1-based layer index.

    Raises:
        ValueError: When ``values`` and ``actnum`` disagree on how many cells
            are active. Silently truncating would put every value in the wrong
            cell, so this has to be an error -- see :func:`simulated_actnum`.
    """
    nx, ny, nz = dims
    actnum = np.asarray(actnum).ravel()
    values = np.asarray(values, dtype=float).ravel()
    active = int((actnum > 0).sum())
    if values.size != active:
        raise ValueError(
            f"{values.size:,} values for {active:,} active cells. The deck's ACTNUM "
            "and the simulator's processed grid disagree; pass the ACTNUM the run "
            "actually used (runsim.viz.comparison.simulated_actnum)."
        )
    full = np.full(actnum.size, np.nan)
    full[actnum > 0] = values
    return full.reshape(nz, ny, nx)[layer - 1]


def plot_layer_map(
    results: Sequence[RunResult],
    actnum: np.ndarray,
    dims: tuple[int, int, int],
    layer: int,
    *,
    quantity: str = "SGAS",
    step: int = -1,
    title: str | None = None,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
):
    """Side-by-side maps of one layer, one panel per simulator."""
    import matplotlib.pyplot as plt

    maps, drawn, skipped = [], [], []
    for run in (r for r in results if r.ok):
        try:
            values = reservoir_field(run, quantity, step)
            maps.append(layer_grid(values, simulated_actnum(run, actnum), dims, layer))
            drawn.append(run)
        except (ValueError, FileNotFoundError) as exc:
            # Two simulators can settle on different active sets for the same
            # deck, and then no single mapping renders both. Say so and draw
            # what can be drawn rather than failing the whole figure.
            skipped.append(f"{run.simulator}: {exc}")

    if not drawn:
        raise ValueError(f"No result could be mapped for {quantity}:\n  " + "\n  ".join(skipped))
    for note in skipped:
        print(f"plot_layer_map: skipped {note}")

    usable = drawn
    fig, axes = plt.subplots(1, len(usable), figsize=(5.2 * len(usable), 4.6), squeeze=False)

    if vmax is None:
        finite = [np.nanmax(m) for m in maps if np.isfinite(m).any()]
        vmax = max(finite) if finite else 1.0
    if vmin is None:
        vmin = 0.0

    for ax, run, grid in zip(axes.ravel(), usable, maps, strict=True):
        image = ax.imshow(grid, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"{run.simulator}", fontsize=10)
        ax.set_xlabel("i")
        ax.set_ylabel("j")
        fig.colorbar(image, ax=ax, shrink=0.85, label=quantity)

    case = usable[0].case if usable else ""
    fig.suptitle(title or f"{case}: {quantity}, layer {layer}", fontsize=12)
    fig.tight_layout()
    return fig


def save_figure(fig, path: str | Path, dpi: int = 130) -> Path:
    """Save a figure, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
