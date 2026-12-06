"""CO2 storage capacity and containment figures.

A storage project is judged on more than how much CO2 went underground: what
matters is how much stayed, and in what form. CO2 held as mobile free gas can
still migrate; CO2 held by capillary forces in the pore throats, or dissolved
into the brine, is progressively harder to move. The plots here separate those.

Everything is read from OPM Flow's ``CO2STORE`` mass keywords, which report
kilogrammes directly and need no volumetric conversion:

``FGMIP``
    Total CO2 mass in place.
``FGMGP``
    Mass in the free gas phase.
``FGMDS``
    Mass dissolved in the brine.
``FGMMO``
    Mass in the *mobile* gas phase, so ``FGMGP - FGMMO`` is the residually
    trapped part.

``FGMTR`` is deliberately not used. It is documented as a trapping quantity but
comes back many times larger than ``FGMIP`` -- 781 Mt against 37.5 Mt on the
Norne CO2 case -- so it cannot be a subset of what is in place, and treating it
as an inventory would overstate secure storage twentyfold.

JutulDarcy reports none of these keywords, so :func:`plot_storage_capacity`
needs an OPM Flow run. :func:`plot_storage_summary` falls back to the
injected-minus-produced balance, which both simulators support.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters for type checkers
    from runsim.io.summary import SummaryData

__all__ = ["trapping_inventory", "plot_storage_capacity", "plot_storage_summary"]

#: How securely each mechanism holds CO2, least to most, with plotting colours.
TRAPPING_MECHANISMS = (
    ("mobile free gas", "#d62728"),
    ("residually trapped", "#ff7f0e"),
    ("dissolved in brine", "#1f77b4"),
)


def trapping_inventory(summary: SummaryData) -> dict[str, np.ndarray]:
    """CO2 mass by trapping mechanism over time, in tonnes.

    Args:
        summary: A finished ``CO2STORE`` run from OPM Flow.

    Returns:
        One series per mechanism plus ``"total"``, ordered least to most secure.

    Raises:
        KeyError: When the run carries no CO2 mass keywords -- JutulDarcy
            reports none of them, and a volumetric run reports none either.
    """
    in_place = summary.get("FGMIP")
    free = summary.get("FGMGP")
    dissolved = summary.get("FGMDS")
    mobile = summary.get("FGMMO")
    if in_place is None or free is None or dissolved is None:
        available = ", ".join(sorted(summary.field)[:12]) or "(none)"
        raise KeyError(
            f"{summary.source or 'this run'} reports no CO2 mass keywords "
            f"(FGMIP/FGMGP/FGMDS). Field keys available: {available}. "
            "These come from OPM Flow's CO2STORE; JutulDarcy does not write them."
        )

    # Without FGMMO nothing separates mobile from residual, so call it all mobile
    # rather than inventing a split.
    mobile = free if mobile is None else np.minimum(mobile, free)
    return {
        "mobile free gas": mobile / 1000.0,
        "residually trapped": (free - mobile) / 1000.0,
        "dissolved in brine": dissolved / 1000.0,
        "total": in_place / 1000.0,
    }


def plot_storage_capacity(
    summary: SummaryData,
    *,
    pore_volume: float | None = None,
    title: str | None = None,
    injector_bhp_limit: float | None = None,
):
    """Four views of what a CO2 store is actually holding.

    Args:
        summary: A finished ``CO2STORE`` run from OPM Flow.
        pore_volume: Reservoir pore volume in rm3. Adds a storage-intensity
            panel in kg of CO2 per m3 of pore space, which is what makes the
            number comparable between fields.
        title: Figure title.
        injector_bhp_limit: Fracture-pressure limit in bar, drawn as the
            headroom the project still has.
    """
    import matplotlib.pyplot as plt

    inventory = trapping_inventory(summary)
    years = summary.days / 365.25
    total = inventory["total"]
    shares = [inventory[name] for name, _ in TRAPPING_MECHANISMS]
    colours = [colour for _, colour in TRAPPING_MECHANISMS]
    labels = [name for name, _ in TRAPPING_MECHANISMS]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.4))

    # ── Where the CO2 is ────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.stackplot(years, [s / 1e6 for s in shares], labels=labels, colors=colours, alpha=0.9)
    ax.plot(years, total / 1e6, color="0.2", linewidth=1.2, label="total in place")
    ax.set_ylabel("CO2 stored [Mt]")
    ax.set_title("Storage inventory by trapping mechanism")

    # ── How securely ────────────────────────────────────────────────────
    ax = axes[0, 1]
    safe = np.where(total > 0, total, np.nan)
    ax.stackplot(years, [100 * s / safe for s in shares], labels=labels, colors=colours, alpha=0.9)
    ax.set_ylabel("Share of CO2 in place [%]")
    ax.set_ylim(0, 100)
    ax.set_title("Storage security: the mix shifts as the plume ages")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)

    # ── Capacity used, and what leaked back ─────────────────────────────
    ax = axes[1, 0]
    injected = summary.get("FGIT")
    produced = summary.get("FGPT")
    if injected is not None:
        density = _surface_density(summary, total)
        ax.plot(years, injected * density / 1e9, color="0.35", label="injected")
        ax.plot(years, total / 1e6, color="#2ca02c", linewidth=2, label="retained")
        if produced is not None:
            ax.plot(
                years,
                produced * density / 1e9,
                color="#d62728",
                linestyle="--",
                label="back-produced",
            )
        ax.set_ylabel("CO2 [Mt]")
        ax.set_title("Capacity used against capacity lost")

    # ── What limits going further ───────────────────────────────────────
    ax = axes[1, 1]
    pressure = summary.get("FPR")
    if pressure is not None:
        ax.plot(years, pressure, color="0.25", label="field pressure")
        if injector_bhp_limit:
            ax.axhline(
                injector_bhp_limit,
                color="crimson",
                linestyle=":",
                label=f"injector limit {injector_bhp_limit:g} bar",
            )
            ax.set_ylim(min(pressure.min() * 0.9, 0.0), injector_bhp_limit * 1.05)
        ax.set_ylabel("Pressure [bar]")
    if pore_volume:
        twin = ax.twinx()
        intensity = total * 1000.0 / pore_volume
        twin.plot(years, intensity, color="#9467bd", linestyle="-.", label="storage intensity")
        twin.set_ylabel("Storage intensity [kg CO2 / m3 pore]", color="#9467bd")
        twin.tick_params(axis="y", labelcolor="#9467bd")
        twin.set_xlim(years[0], years[-1])
        # One legend for both axes, or the intensity line goes unlabelled.
        handles = ax.get_legend_handles_labels()
        extra = twin.get_legend_handles_labels()
        ax.legend(handles[0] + extra[0], handles[1] + extra[1], fontsize=8, loc="center left")
    ax.set_title("What limits further capacity")

    for ax in axes.ravel():
        ax.set_xlabel("Time [years]")
        ax.set_xlim(years[0], years[-1])
        ax.grid(alpha=0.3)
        if ax.get_legend() is None:
            ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(title or "CO2 storage capacity", fontsize=13)
    fig.tight_layout()
    return fig


def _surface_density(summary: SummaryData, mass_tonnes: np.ndarray) -> float:
    """kg/sm3 implied by this run, so volumes and masses stay consistent.

    Taking it from the run rather than a constant means the injected curve lands
    exactly on the retained one when nothing has been produced back.
    """
    injected = summary.get("FGIT")
    produced = summary.get("FGPT")
    if injected is None or not np.any(injected):
        return 1.868433
    net = injected - (produced if produced is not None else 0.0)
    usable = net > 0
    if not np.any(usable):
        return 1.868433
    return float(np.median(mass_tonnes[usable] * 1000.0 / net[usable]))


def plot_storage_summary(
    summary: SummaryData, *, surface_density: float, title: str | None = None
):
    """Injected, retained and recycled CO2 -- the view both simulators support.

    :func:`plot_storage_capacity` needs OPM Flow's mass keywords. This one works
    from ``FGIT`` and ``FGPT`` alone, which is all JutulDarcy reports, so the two
    simulators can be compared on the same axes.
    """
    import matplotlib.pyplot as plt

    injected = summary.require("FGIT") * surface_density / 1e9
    produced = summary.get("FGPT")
    produced = np.zeros_like(injected) if produced is None else produced * surface_density / 1e9
    years = summary.days / 365.25

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    axes[0].plot(years, injected, color="0.35", label="injected")
    axes[0].plot(years, injected - produced, color="#2ca02c", linewidth=2, label="retained")
    axes[0].plot(years, produced, color="#d62728", linestyle="--", label="back-produced")
    axes[0].set_ylabel("CO2 [Mt]")
    axes[0].set_title("Storage capacity used")

    retention = np.where(
        injected > 0, 100 * (1 - produced / np.where(injected > 0, injected, 1)), np.nan
    )
    axes[1].plot(years, retention, color="#2ca02c")
    axes[1].axhline(95.0, color="0.6", linestyle=":", label="95% target")
    axes[1].set_ylabel("Retention efficiency [%]")
    axes[1].set_title("How much of it stayed")

    for ax in axes:
        ax.set_xlabel("Time [years]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(title or "CO2 storage", fontsize=12)
    fig.tight_layout()
    return fig
