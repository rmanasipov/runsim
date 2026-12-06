"""What each well was actually told to do, and whether it could.

A control table is not decoration. A rate target only means something if the
well could deliver it, and an injector that has hit its pressure limit is no
longer on rate control at all -- it is on BHP, quietly injecting less than the
schedule says. Reading the deck alone cannot tell the two apart; this reads the
deck for the instruction and the summary for what happened.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

__all__ = [
    "parse_well_controls",
    "control_table",
    "plot_well_bhp",
    "field_injection_rate",
    "field_production_rate",
    "plot_injection_rates",
    "plot_production_rates",
    "select_by_change",
    "plot_well_response",
    "plot_recycling_rate",
]

#: Item positions in a WCONINJE record, 1-based as the manual numbers them.
_INJECTOR_ITEMS = {"type": 2, "status": 3, "mode": 4, "surface_rate": 5, "bhp": 7}

#: Item positions in a WCONPROD record.
_PRODUCER_ITEMS = {"status": 2, "mode": 3, "orat": 4, "wrat": 5, "bhp": 9}


def _expand(record: str) -> list[str]:
    """Record text into items, with ``N*`` defaults expanded to N placeholders.

    Eclipse decks abbreviate runs of defaulted items, so ``3*`` occupies three
    positions while being one token. Indexing the raw split therefore reads the
    wrong item -- a producer's BHP limit comes back as its liquid rate.
    """
    items: list[str] = []
    for token in record.replace("/", " ").split():
        match = re.fullmatch(r"(\d+)\*", token)
        if match:
            items.extend(["*"] * int(match.group(1)))
        elif token == "*":
            items.append("*")
        else:
            items.append(token.strip("'"))
    return items


def _blocks(text: str, keyword: str) -> list[list[list[str]]]:
    """Every occurrence of ``keyword``, as a list of expanded records."""
    out = []
    for block in re.finditer(rf"^{keyword}\b(.*?)^\s*/\s*$", text, re.M | re.S):
        records = []
        for line in block.group(1).splitlines():
            line = line.split("--")[0].strip()
            if line and not line.startswith("/"):
                records.append(_expand(line))
        if records:
            out.append(records)
    return out


def _item(record: list[str], position: int) -> str | None:
    """One item by its 1-based position, or ``None`` when defaulted or absent."""
    if len(record) < position:
        return None
    value = record[position - 1]
    return None if value == "*" else value


def parse_well_controls(deck_text: str) -> dict[str, list[dict[str, Any]]]:
    """Every well's control instruction, one entry per control period.

    Args:
        deck_text: The deck as written, including all its ``WCONINJE`` and
            ``WCONPROD`` blocks.

    Returns:
        ``{well: [{period, duty, mode, target, unit, bhp_limit, bhp_kind}, ...]}``
        in period order.
    """
    controls: dict[str, list[dict[str, Any]]] = {}

    for period, records in enumerate(_blocks(deck_text, "WCONINJE")):
        for record in records:
            well = record[0]
            rate = _item(record, _INJECTOR_ITEMS["surface_rate"])
            bhp = _item(record, _INJECTOR_ITEMS["bhp"])
            controls.setdefault(well, []).append(
                {
                    "period": period,
                    "duty": "injector",
                    "phase": _item(record, _INJECTOR_ITEMS["type"]),
                    "status": _item(record, _INJECTOR_ITEMS["status"]),
                    "mode": _item(record, _INJECTOR_ITEMS["mode"]),
                    "target": float(rate) if rate else None,
                    "unit": "sm3/day",
                    "bhp_limit": float(bhp) if bhp else None,
                    "bhp_kind": "max",
                }
            )

    for period, records in enumerate(_blocks(deck_text, "WCONPROD")):
        for record in records:
            well = record[0]
            mode = _item(record, _PRODUCER_ITEMS["mode"])
            bhp = _item(record, _PRODUCER_ITEMS["bhp"])
            # The target sits in whichever item the control mode names.
            key = {"WRAT": "wrat", "ORAT": "orat"}.get(mode or "", "wrat")
            target = _item(record, _PRODUCER_ITEMS[key])
            controls.setdefault(well, []).append(
                {
                    "period": period,
                    "duty": "producer",
                    "phase": "WATER",
                    "status": _item(record, _PRODUCER_ITEMS["status"]),
                    "mode": mode,
                    "target": float(target) if target else None,
                    "unit": "sm3/day",
                    "bhp_limit": float(bhp) if bhp else None,
                    "bhp_kind": "min",
                }
            )

    return controls


def _bhp(summary: Any, well: str) -> np.ndarray:
    """A well's bottom-hole pressure, with the shut-in zeros dropped.

    A closed well reports 0 bar, which would otherwise become the minimum and
    make every producer look as though it had hit its floor.
    """
    series = summary.wells.get(well, {}).get("WBHP")
    if series is None:
        return np.asarray([])
    values = np.asarray(series, dtype=float)
    return values[values > 0]


def control_table(
    deck_text: str,
    summary: Any,
    *,
    injectors: list[str] | None = None,
    producers: list[str] | None = None,
    tolerance: float = 1.0,
    injector_rate_scale: float = 1.0,
) -> Any:
    """Instruction against outcome, one row per well.

    Args:
        deck_text: The deck the run used.
        summary: That run's :class:`SummaryData`, for the achieved pressures.
        injectors, producers: Restrict and order the rows. ``None`` takes
            whatever the deck declares.
        injector_rate_scale: Multiplier for the injector target columns only,
            for reporting in another unit. Producer targets are brine -- water,
            not CO2 -- so they are never scaled by it.
        tolerance: How close to its limit, in bar, a well must come before it is
            reported as having reached it. A well on rate control that touches
            its BHP limit has silently switched to pressure control and is no
            longer delivering the schedule, so this is the column to read first.

    Returns:
        A ``pandas.DataFrame`` indexed by well.
    """
    import pandas as pd  # noqa: PLC0415

    controls = parse_well_controls(deck_text)
    wanted = list(injectors or []) + list(producers or []) or list(controls)

    rows = []
    for well in wanted:
        periods = controls.get(well)
        if not periods:
            continue
        first = periods[0]
        scale = injector_rate_scale if first["duty"] == "injector" else 1.0
        targets = [p["target"] * scale for p in periods if p["target"] is not None]
        limit = first["bhp_limit"]
        pressure = _bhp(summary, well)

        if pressure.size:
            low, high, last = pressure.min(), pressure.max(), pressure[-1]
            if limit is None:
                reached, margin = None, None
            elif first["bhp_kind"] == "max":
                margin, reached = limit - high, bool(high >= limit - tolerance)
            else:
                margin, reached = low - limit, bool(low <= limit + tolerance)
        else:
            low = high = last = margin = None
            reached = None

        rows.append(
            {
                "duty": first["duty"],
                "phase": first["phase"],
                "control": first["mode"],
                "target min": min(targets) if targets else None,
                "target max": max(targets) if targets else None,
                "BHP limit": limit,
                "limit kind": first["bhp_kind"],
                "BHP min": low,
                "BHP max": high,
                "BHP final": last,
                "margin to limit": margin,
                "limit reached": reached,
            }
        )
    return pd.DataFrame(rows, index=pd.Index(wanted[: len(rows)], name="well"))


def plot_well_bhp(
    summary: Any,
    *,
    injectors: list[str],
    producers: list[str],
    injector_limit: float,
    producer_limit: float,
    years: float | None = None,
    title: str = "Bottom-hole pressure against the limits",
):
    """Every well's pressure history, against the limit it is held to.

    Two panels because the limits point opposite ways: an injector must stay
    *below* its ceiling, a producer *above* its floor. Drawn on a shared
    pressure axis so the gap between the two groups -- which is what drives flow
    across the field -- is readable.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    days = np.asarray(summary.days, dtype=float)
    t = days / 365.25

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
    for ax, wells, limit, kind, name in (
        (axes[0], injectors, injector_limit, "ceiling", "CO2 injectors"),
        (axes[1], producers, producer_limit, "floor", "brine producers"),
    ):
        for n, well in enumerate(wells):
            series = summary.wells.get(well, {}).get("WBHP")
            if series is None:
                continue
            values = np.asarray(series, dtype=float)
            shown = np.where(values > 0, values, np.nan)  # shut-in reports 0 bar
            ax.plot(t[: shown.size], shown, lw=1.3, label=well, color=f"C{n % 10}")
        ax.axhline(limit, color="crimson", ls="--", lw=1.6, label=f"{kind} {limit:.1f} bar")
        ax.set(xlabel="Years", title=name)
        if years:
            ax.set_xlim(0, years)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, ncol=2)
    axes[0].set_ylabel("BHP [bar]")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return fig


def field_injection_rate(summary: Any, injectors: list[str]) -> np.ndarray:
    """Total gas injected across the field at each report step, sm3/day.

    Summed from ``WGIR`` rather than read from ``FGIR``, which this deck does
    not request. Summing the wells is the better measurement anyway: it is what
    the simulator *delivered*, so it catches a well that fell off its rate
    target onto BHP control -- which the deck's own numbers never would.

    Args:
        summary: A :class:`SummaryData`.
        injectors: Which wells to sum.

    Returns:
        One value per report step. Wells absent from the summary contribute
        nothing rather than raising, so a partial well list still totals.
    """
    total = None
    for well in injectors:
        series = summary.wells.get(well, {}).get("WGIR")
        if series is None:
            continue
        values = np.asarray(series, dtype=float)
        total = values.copy() if total is None else total + values
    return total if total is not None else np.zeros_like(np.asarray(summary.days))


def plot_injection_rates(
    cases: dict[str, Any],
    injectors: list[str],
    *,
    target: float | None = None,
    years: float | None = None,
    breakdown: str | None = None,
    rate_scale: float = 1.0,
    rate_unit: str = "sm3/day",
):
    """Field injection rate against time, and how it is made up.

    **Left.** The field total for each case. Under the constant-total constraint
    these are flat lines lying on top of one another and on the target -- which
    is the point. The constraint is what makes the study a comparison of
    placement rather than of quantity, and this is it holding in the *delivered*
    rate rather than merely in the deck.

    **Right.** The same total for one case, broken into its wells. Every
    schedule in the study fills this envelope differently while keeping its
    height fixed; that redistribution is the entire decision variable.

    Args:
        cases: ``{label: SummaryData}``.
        injectors: Wells to sum, and to stack in the breakdown.
        target: Draws the design rate as a reference line.
        years: X-axis limit.
        breakdown: Which case to decompose. Defaults to the last one, which is
            normally the optimised schedule.
        rate_scale: Multiplier applied to every rate before plotting, for
            reporting in another unit.
        rate_unit: Axis label for the scaled rate.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    scaled_target = None if target is None else target * rate_scale

    for n, (label, summary) in enumerate(cases.items()):
        t = np.asarray(summary.days, dtype=float) / 365.25
        total = field_injection_rate(summary, injectors) * rate_scale
        axes[0].plot(
            t[: total.size], total, lw=2.0, color=f"C{n}", label=label, ls="-" if n == 0 else "--"
        )
    if scaled_target is not None:
        axes[0].axhline(
            scaled_target,
            color="crimson",
            ls=":",
            lw=1.6,
            label=f"design total {scaled_target:,.4g}",
        )
        # A flat line plotted on a tight axis looks like noise; give it room so
        # the reader can see it is flat rather than merely unresolved.
        axes[0].set_ylim(0, scaled_target * 1.35)
    axes[0].set(
        xlabel="Years",
        ylabel=f"Field gas injection [{rate_unit}]",
        title="Total field injection rate",
    )
    if years:
        axes[0].set_xlim(0, years)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    which = breakdown or list(cases)[-1]
    summary = cases[which]
    t = np.asarray(summary.days, dtype=float) / 365.25
    series, names = [], []
    for well in injectors:
        values = summary.wells.get(well, {}).get("WGIR")
        if values is None:
            continue
        series.append(np.asarray(values, dtype=float) * rate_scale)
        names.append(well)
    if series:
        axes[1].stackplot(t[: series[0].size], *series, labels=names)
    if scaled_target is not None:
        axes[1].axhline(scaled_target, color="black", ls=":", lw=1.4)
    axes[1].set(
        xlabel="Years", ylabel=f"Injection [{rate_unit}]", title=f"How {which} fills that total"
    )
    if years:
        axes[1].set_xlim(0, years)
    axes[1].legend(fontsize=6.5, ncol=3, loc="lower center")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    return fig


def field_production_rate(summary: Any, producers: list[str], keyword: str) -> np.ndarray:
    """Total production across the field at each report step, sm3/day.

    Args:
        summary: A :class:`SummaryData`.
        producers: Which wells to sum.
        keyword: ``WGPR`` for CO2, ``WWPR`` for brine.

    Returns:
        One value per report step; wells absent from the summary contribute
        nothing rather than raising.
    """
    total = None
    for well in producers:
        series = summary.wells.get(well, {}).get(keyword)
        if series is None:
            continue
        values = np.asarray(series, dtype=float)
        total = values.copy() if total is None else total + values
    return total if total is not None else np.zeros_like(np.asarray(summary.days))


def plot_production_rates(
    cases: dict[str, Any],
    producers: list[str],
    *,
    brine_target: float | None = None,
    years: float | None = None,
    breakdown: str | None = None,
    co2_scale: float = 1.0,
    co2_unit: str = "sm3/day",
):
    """What comes back out: recycled CO2 and produced brine, per well.

    The mirror of :func:`plot_injection_rates`, and it reads the opposite way.
    Injection is held flat by construction; production is the free response, and
    it is where the whole objective is decided.

    **Top row, CO2.** The recycling that costs 40/t. The gap between the cases is
    the result: breakthrough is postponed, not prevented. The stack names the
    wells responsible, which the field total cannot.

    **Bottom row, brine.** Both cases start on the target and fall away from it.
    That decline is not a modelling artefact -- it is the same wells failing.
    A producer is on a water rate target with a BHP floor beneath it; once CO2
    breaks through it makes gas instead of water, loses the pressure to lift its
    share, drops onto the floor and under-delivers. Read the two rows together
    and a well's brine band collapses exactly as its CO2 band grows.

    Args:
        cases: ``{label: SummaryData}``.
        producers: Wells to sum and to stack.
        brine_target: Draws the field brine target as a reference line.
        years: X-axis limit.
        breakdown: Which case to decompose. Defaults to the last.
        co2_scale: Multiplier for the CO2 row only, for reporting in another
            unit. **The brine row is deliberately not scaled.** Produced brine
            is water; multiplying it by a CO2 density gives a number with the
            right units and no meaning.
        co2_unit: Axis label for the scaled CO2 rate.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    which = breakdown or list(cases)[-1]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4))

    rows = (
        ("WGPR", f"CO2 produced back [{co2_unit}]", "Recycled CO2", None, co2_scale),
        ("WWPR", "Brine produced [sm3/day]", "Produced brine", brine_target, 1.0),
    )
    for row, (keyword, ylabel, title, reference, scale) in enumerate(rows):
        left, right = axes[row]

        for n, (label, summary) in enumerate(cases.items()):
            t = np.asarray(summary.days, dtype=float) / 365.25
            total = field_production_rate(summary, producers, keyword) * scale
            left.plot(
                t[: total.size],
                total,
                lw=2.0,
                color=f"C{n}",
                label=label,
                ls="-" if n == 0 else "--",
            )
        if reference is not None:
            left.axhline(
                reference, color="crimson", ls=":", lw=1.6, label=f"target {reference:,.4g}"
            )
        left.set(xlabel="Years", ylabel=ylabel, title=f"{title}: field total")
        left.grid(alpha=0.3)
        left.legend(fontsize=8)

        summary = cases[which]
        t = np.asarray(summary.days, dtype=float) / 365.25
        series, names = [], []
        for well in producers:
            values = summary.wells.get(well, {}).get(keyword)
            if values is None:
                continue
            series.append(np.asarray(values, dtype=float) * scale)
            names.append(well)
        handles = None
        if series:
            handles = right.stackplot(t[: series[0].size], *series, labels=names)
        if reference is not None:
            right.axhline(reference, color="black", ls=":", lw=1.4)
        right.set(xlabel="Years", ylabel=ylabel, title=f"{title}: {which}, by well")
        right.grid(alpha=0.3)

        if years:
            left.set_xlim(0, years)
            right.set_xlim(0, years)

    # One legend for both stacks, below the figure. A per-axes legend sits on
    # top of a stackplot, which fills its axes by construction and leaves the
    # legend covering exactly the wells it is naming.
    if handles:
        fig.legend(
            handles,
            names,
            loc="lower center",
            ncol=min(len(names), 6),
            fontsize=8,
            frameon=False,
            bbox_to_anchor=(0.5, -0.04),
        )
    fig.tight_layout()
    return fig


def select_by_change(change, names: list[str], *, count: int = 3, increased: bool = True):
    """The wells whose allocation moved most, by magnitude.

    A mechanical rule, applied before any pressure history is looked at. Picking
    wells after seeing their response is how a figure comes to support a
    hypothesis the data does not.

    Args:
        change: Change in allocation per well, in ``names`` order.
        names: Well names.
        count: How many to return.
        increased: ``True`` for the largest gains, ``False`` for the largest
            reductions.

    Returns:
        Well names, largest movement first.
    """
    change = np.asarray(change, dtype=float)
    order = np.argsort(-change if increased else change)
    picked = [int(i) for i in order if (change[i] > 0) == increased]
    return [names[i] for i in picked[:count]]


def plot_well_response(
    cases: dict[str, Any],
    *,
    increased: list[str],
    reduced: list[str],
    producers: list[str],
    injector_bhp_max: float,
    co2_density: float,
    years: float | None = None,
    top_producers: int = 4,
):
    """Well-level dynamic response of the optimized allocation.

    Colour identifies the well and line style the case -- dashed for the
    reference, solid for the optimum -- so the change at each well is read
    directly rather than by matching entries in a legend.

    **(a), (b)** Bottom-hole pressure for the wells whose allocation moved most
    in each direction, on a shared axis. The panels are drawn to test whether
    pressure capacity explains where the CO2 went; on this field it does not,
    and the shared axis with the constraint line is what shows that.

    **(c)** Field recycling rate, which the cumulative figure cannot express:
    when back-production happens, not how much.

    **(d)** The same rate split by producer, with minor contributors combined,
    so it is legible whether the remaining recycling is spread across the field
    or concentrated in a few pathways.

    Args:
        cases: ``{label: SummaryData}``, reference first and optimum last.
        increased, reduced: Wells for panels (a) and (b), from
            :func:`select_by_change`.
        producers: Production wells, for panels (c) and (d).
        injector_bhp_max: The pressure ceiling, in bar. Pressures are plotted
            in bar, as the deck and the constraint are both written in them.
        co2_density: Surface density, kg/sm3, for the rate conversion.
        years: X-axis limit.
        top_producers: How many producers to name in (d); the rest become
            "other".

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = list(cases)
    reference, optimum = labels[0], labels[-1]
    styles = {reference: "--", optimum: "-"}
    to_mtpa = co2_density * 365.25 / 1e9

    fig, grid = plt.subplots(2, 2, figsize=(13.5, 8.6))
    (top_left, top_right), (bottom_left, bottom_right) = grid

    limits = []
    for ax, wells, title in (
        (top_left, increased, "increased allocation"),
        (top_right, reduced, "reduced allocation"),
    ):
        for n, well in enumerate(wells):
            for label in labels:
                series = cases[label].wells.get(well, {}).get("WBHP")
                if series is None:
                    continue
                values = np.asarray(series, dtype=float)
                shown = np.where(values > 0, values, np.nan)
                t = np.asarray(cases[label].days, dtype=float)[: shown.size] / 365.25
                ax.plot(
                    t,
                    shown,
                    styles.get(label, "-"),
                    lw=1.6,
                    color=f"C{n}",
                    label=f"{well}, {label}",
                )
                limits.append((np.nanmin(shown), np.nanmax(shown)))
        ax.axhline(
            injector_bhp_max,
            color="crimson",
            ls=":",
            lw=1.5,
            label=f"max BHP {injector_bhp_max:.1f} bar",
        )
        ax.set(
            xlabel="Time [years]",
            ylabel="Bottom-hole pressure [bar]",
            title=f"({'ab'[wells is reduced]}) {title}",
        )
        if years:
            ax.set_xlim(0, years)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2, loc="upper left")

    # A shared scale is what makes the two panels comparable, and it has to
    # include the constraint or the headroom is invisible.
    low = min(v for v, _ in limits)
    high = max(injector_bhp_max, max(v for _, v in limits))
    span = high - low
    # Headroom above the ceiling for the legend, which sits top-right over the
    # empty space between the curves and the constraint line.
    for ax in (top_left, top_right):
        ax.set_ylim(low - span * 0.05, high + span * 0.22)

    for label in labels:
        summary = cases[label]
        t = np.asarray(summary.days, dtype=float) / 365.25
        rate = field_production_rate(summary, producers, "WGPR") * to_mtpa
        bottom_left.plot(
            t[: rate.size],
            rate,
            styles.get(label, "-"),
            lw=2.0,
            color="#c44e52" if label == optimum else "0.35",
            label=label,
        )
    bottom_left.set(
        xlabel="Time [years]",
        ylabel="CO2 produced (recycled) [Mtpa]",
        title="(c) field CO2 recycling rate",
    )
    if years:
        bottom_left.set_xlim(0, years)
    bottom_left.grid(alpha=0.3)
    bottom_left.legend(fontsize=8)

    summary = cases[optimum]
    t = np.asarray(summary.days, dtype=float) / 365.25
    series = {}
    for well in producers:
        values = summary.wells.get(well, {}).get("WGPR")
        if values is not None:
            series[well] = np.asarray(values, dtype=float) * to_mtpa
    ranked = sorted(series, key=lambda w: -float(series[w].sum()))
    named, rest = ranked[:top_producers], ranked[top_producers:]
    stack = [series[w] for w in named]
    names = list(named)
    if rest:
        stack.append(np.sum([series[w] for w in rest], axis=0))
        names.append(f"other ({len(rest)} wells)")
    if stack:
        bottom_right.stackplot(t[: stack[0].size], *stack, labels=names)
    bottom_right.set(
        xlabel="Time [years]",
        ylabel="CO2 produced (recycled) [Mtpa]",
        title=f"(d) recycling by producer, {optimum}",
    )
    if years:
        bottom_right.set_xlim(0, years)
    bottom_right.grid(alpha=0.3)
    bottom_right.legend(fontsize=7, loc="upper left")

    fig.tight_layout()
    return fig


def plot_recycling_rate(
    cases: dict[str, Any],
    producers: list[str],
    *,
    co2_density: float,
    years: float | None = None,
    title: str = "Field CO2 recycling rate",
):
    """Field CO2 back-production rate for the reference and the optimum.

    The rate rather than the cumulative, because the cumulative is reported
    elsewhere and cannot express the thing that matters here: *when* recycling
    happens. Optimization on this field does not prevent back-production, it
    postpones it, and only a rate history shows that.

    Dashed is the reference and solid the optimum, matching the convention used
    for schedule comparisons throughout.

    Args:
        cases: ``{label: SummaryData}``, reference first and optimum last.
        producers: Wells to sum.
        co2_density: Surface density, kg/sm3, for the mass conversion.
        years: X-axis limit.
        title: Shown above the axes.

    Returns:
        The figure.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = list(cases)
    optimum = labels[-1]
    to_mtpa = co2_density * 365.25 / 1e9

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, summary in cases.items():
        t = np.asarray(summary.days, dtype=float) / 365.25
        rate = field_production_rate(summary, producers, "WGPR") * to_mtpa
        ax.plot(
            t[: rate.size],
            rate,
            "-" if label == optimum else "--",
            lw=2.0,
            color="#c44e52" if label == optimum else "0.35",
            label=label,
        )
    ax.set(xlabel="Time [years]", ylabel="CO2 produced (recycled) [Mtpa]", title=title)
    if years:
        ax.set_xlim(0, years)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig
