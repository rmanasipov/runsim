"""Norne as a saline CO2 store.

The Norne dataset is an oil field. This case converts it into a CO2--brine
saline store: the grid, faults, non-neighbour connections, porosity and permeability are kept
exactly as published, while the hydrocarbon fluid model is replaced by OPM's
``CO2STORE`` in ``GASWATER`` mode -- CO2 is the gas phase, brine is the water
phase, and mutual solubility, CO2 density and brine properties are computed
internally from Spycher--Pruess and Span--Wagner.

Why Norne rather than a synthetic box: it is a real, faulted, well-instrumented
geometry with a published well set, which is a more honest test of a control
strategy than a Cartesian tank. What is lost is Norne's identity as an oil
field -- this is not a history match and makes no claim to be one.

**Brine producers stay open.** Shutting them would drive ``FGPT`` and ``FWPT``
to zero and collapse two of the four terms in the cash-flow objective.
Keeping them makes the case a study of injection
balanced against pressure management, with recycled CO2 and produced brine both
costing money.

Wells are taken from the published deck -- the nine wells Norne actually used
for injection become CO2 injectors, the eleven that were producing at the end of
history become brine producers.

The two simulators need slightly different decks, which is why ``dialect``
exists rather than one file serving both:

* OPM Flow needs ``DISGASW`` before it will dissolve CO2 into the brine at all;
  without it ``FGMDS`` is identically zero.
* JutulDarcy rejects ``DISGASW`` outright -- its ``co2brine`` model handles
  dissolution natively -- and also rejects ``SGWFN`` and ``SALTMF``, so the
  saturation tables are written as separate ``SGFN``/``SWFN`` and salinity as
  ``SALINITY``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from runsim.cases.base import Case
from runsim.cases.norne import NorneCase
from runsim.optimize.base import ControlSpec
from runsim.optimize.objectives import CO2StoreCashFlow

__all__ = [
    "NorneCO2Case",
    "INJECTOR_LAYERS",
    "PRODUCER_LAYERS",
    "INJECTORS",
    "BRINE_PRODUCERS",
    "DESIGN_RATE_MTPA",
    "TOTAL_INJECTION_RATE",
    "MAX_WELL_TONNES_PER_DAY",
    "TUBING_LIMIT_TONNES_PER_DAY",
    "MAX_WELL_RATE",
    "MIN_WELL_FRACTION",
    "MIN_WELL_RATE",
    "BRINE_TARGET_RATE",
    "BRINE_PER_CO2",
    "BRINE_RATE_CAP",
    "INJECTOR_BHP_MAX",
    "PRODUCER_BHP_MIN",
]

#: Wells Norne used for injection; they become the CO2 injectors.
INJECTORS = ["C-1H", "C-2H", "C-3H", "C-4AH", "C-4H", "F-1H", "F-2H", "F-3H", "F-4H"]
#: Wells still producing at the end of history; they become brine producers.
BRINE_PRODUCERS = [
    "B-1BH",
    "B-2H",
    "B-3H",
    "B-4DH",
    "D-1CH",
    "D-2H",
    "D-3BH",
    "E-1H",
    "E-2AH",
    "E-3CH",
    "K-3H",
]

#: CO2 density at surface conditions, kg/sm3.
#:
#: The density under which 50 EUR/tonne equals 2.61 EUR/Mscf (1 Mscf =
#: 28.3168 sm3 = 0.0522 t), so rho = 52.2 / 28.3168 = 1.8434 kg/sm3.
CO2_SURFACE_DENSITY = 1.8434

#: Design field rate in megatonnes of CO2 per year. Everything else scales
#: from here, so a rate study changes this one number.
#:
#: A lower rate spreads the fixed costs over too little CO2; a higher one brings
#: early breakthrough at the near injector-producer pairs and recycles gas.
DESIGN_RATE_MTPA = 1.5

#: Design total field injection, sm3/day.
#:
#: Held constant across every period; see :meth:`NorneCO2Case.schedule`. Over
#: 24 years 1.5 Mt/yr is 36 Mt, which at roughly 650 kg/m3 in place occupies
#: about 8% of Norne's 673 Mrm3 of pore volume.
TOTAL_INJECTION_RATE = DESIGN_RATE_MTPA * 1.0e9 / CO2_SURFACE_DENSITY / 365.25

#: Per-well mechanical ceiling in tonnes of CO2 per day.
#:
#: A 5.5-inch tubing takes about 1500 t/day under ideal conditions; thermal
#: stress from a large injectate-to-formation temperature difference derates
#: that to about 1000 t/day, the operating limit used here.
#:
#: These are tonnes per DAY. Read as megatonnes per year -- the 1500/1.5
#: coincidence makes that easy -- the ceiling comes out 2.7x too loose and stops
#: binding at all.
MAX_WELL_TONNES_PER_DAY = 1000.0

#: The un-derated 5.5-inch tubing capacity, for sensitivity runs.
TUBING_LIMIT_TONNES_PER_DAY = 1500.0

#: Per-well ceiling, sm3/day.
MAX_WELL_RATE = MAX_WELL_TONNES_PER_DAY * 1.0e3 / CO2_SURFACE_DENSITY

#: Per-well floor as a fraction of the field total.
#:
#: The floor is a modelling choice. A CO2 injector trickling along at a token rate is not a
#: real operating point: the well is either on or shut in, and a schedule that
#: parks one there still pays to keep it available.
#:
#: It is expressed as a fraction so that a rate study does not silently change
#: the problem. At 2 Mt/yr a flat 0.1 Mt/yr floor committed 45% of the field
#: total; holding that same 0.1 at 1.5 Mt/yr would commit 60% and hand the
#: optimiser a third less to redistribute. Fixing the fraction keeps the
#: optimiser's freedom constant across rates, which is what makes the scan above
#: a comparison of rates rather than of constraint tightness.
MIN_WELL_FRACTION = 0.05

#: Per-well floor, sm3/day. 0.075 Mt/yr at the 1.5 Mt/yr design rate.
MIN_WELL_RATE = MIN_WELL_FRACTION * TOTAL_INJECTION_RATE

#: Injector BHP ceiling, bar (6000 psi).
INJECTOR_BHP_MAX = 413.7
#: Producer BHP floor, bar (3000 psi).
PRODUCER_BHP_MIN = 206.8
#: Brine produced per unit of CO2 injected, both at surface conditions.
#:
#: The brine producers are there for pressure management, so what they should
#: produce is whatever replaces the CO2's reservoir volume -- not a fixed number.
#: Holding the rate constant while varying the field rate silently changes the
#: study: at 2 Mt/yr an 8,800 sm3/day target is roughly voidage-balanced, but at
#: 1 Mt/yr it is twice the voidage, so the field is drawn down and charged
#: disposal on brine it did not need to lift.
#:
#: The ratio is the voidage-balanced one measured at the 2 Mt/yr design rate.
BRINE_PER_CO2 = 8800.0 / (2.0e9 / 1.8434 / 365.25)

#: Field brine ceiling, sm3/day (65,000 bbl/day).
BRINE_RATE_CAP = 65_000.0 * 0.158987

#: Field brine production target at the design rate, sm3/day.
#:
#: Derived, not fixed, so that changing :data:`DESIGN_RATE_MTPA` moves the brine
#: target with it. At 1.5 Mt/yr this is 6,600 sm3/day, comfortably inside the
#: facility cap; the cap is still applied in :meth:`NorneCO2Case.schedule`
#: because a sensitivity run at a higher rate would otherwise exceed it.
BRINE_TARGET_RATE = min(TOTAL_INJECTION_RATE * BRINE_PER_CO2, BRINE_RATE_CAP)

#: Layers a CO2 injector may be completed in, of the grid's 22. ``None`` keeps
#: every published completion.
#:
#: The published Norne injectors are perforated from layer 1 -- the crest --
#: downwards, because they were drilled to inject water into an oil field. CO2
#: is buoyant, so the obvious worry is that this puts it straight under the seal
#: where it spreads into the producers.
#:
#: Measured, it makes no difference: restricting the injectors to layers 12-22
#: moved 12-year recycling from 2.01 Mt to 2.04 Mt. The published completions
#: already reach the bottom of the column, so CO2 enters deep either way, and
#: the rise time through eleven layers is negligible against a 24-year project.
#: The option stays because it is a reasonable thing to vary; the default leaves
#: the published model alone.
#:
#: What does move recycling is the field rate -- see :data:`TOTAL_INJECTION_RATE`.
INJECTOR_LAYERS = None

#: Layers a brine producer may be completed in. ``None`` keeps them all.
#:
#: Norne's producers sit at layers 5-14, in the interval the plume will occupy,
#: and no completion choice moves them out of it -- the wells are where they are.
PRODUCER_LAYERS = None

#: Reservoir temperature, degC, and datum depth/pressure from the Norne deck.
RESERVOIR_TEMPERATURE = 98.0
DATUM_DEPTH = 2639.0
DATUM_PRESSURE = 273.0
#: Brine salinity as molality (mol NaCl per kg water); Norne formation water.
SALINITY = 0.6

#: Default project length, years.
INJECTION_YEARS = 24

#: Shortest control period allowed, months.
#:
#: A rate the field is asked to hold for a few weeks is not an operable
#: schedule; emitters contract for steady intake and wells are not re-dialled
#: that often. Six months is the bound applied here, and it is enforced rather
#: than documented so an over-refined stage fails instead of producing a
#: schedule nobody could run.
MIN_CONTROL_MONTHS = 6.0

_RECORD = re.compile(r"'[^']*'|\S+")


class NorneCO2Case(Case):
    """Norne converted to a CO2 store, with its controls and constraints."""

    name = "norne-co2"
    family = "norne-co2"
    description = (
        "Norne as a saline CO2 store (CO2STORE/GASWATER), 9 CO2 injectors + 11 brine producers"
    )

    # ── Running ──────────────────────────────────────────────────────────

    def prepare(
        self,
        *,
        datasets_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        **options: Any,
    ) -> Path:
        """Write the base-case deck: every injector on an equal share.

        One rate, shared by all injectors, constant for the whole project: the
        schedule that gains are measured against.
        """
        _, output = self._paths(datasets_dir, output_dir)
        spec = self.control_spec(**options)
        return self.apply_controls(
            spec.initial,
            output_dir=Path(output) / "norne-co2",
            datasets_dir=datasets_dir,
            **options,
        )

    # ── Optimizing ───────────────────────────────────────────────────────

    def control_spec(
        self,
        *,
        periods: int = 1,
        groups: int = 0,
        total_rate: float = TOTAL_INJECTION_RATE,
        max_rate: float = MAX_WELL_RATE,
        min_rate: float = MIN_WELL_RATE,
        injectors: list[str] | None = None,
        **_: Any,
    ) -> ControlSpec:
        """Injection rates as decision variables, from coarse to fine.

        Space and time can be refined alternately, warm-starting each step from
        the last. ``groups`` and ``periods`` select the discretisation:

        =========================  ======  =======  =========
        discretisation             groups  periods  variables
        =========================  ======  =======  =========
        one rate, one period            1        1          1
        two groups                      2        1          2
        two groups, two halves          2        2          4
        per well, two halves            0        2         18
        per well, quarters              0        4         36
        =========================  ======  =======  =========

        Args:
            periods: Control periods over the injection window.
            groups: Split the injectors into this many equal groups sharing one
                rate. ``0`` gives every well its own rate.
            total_rate: The field total to hold fixed, sm3/day.
            max_rate: Per-well ceiling, sm3/day.
            min_rate: Per-well floor, sm3/day. Defaults to 0.1 Mtpa; pass ``0``
                to let the optimiser shut a well in entirely.
            injectors: Override the injector list.
        """
        _check_periods(periods, INJECTION_YEARS)
        wells = list(injectors or INJECTORS)
        units = _groups(wells, groups)
        _check_rate_bounds(len(wells), total_rate, min_rate, max_rate)
        share = total_rate / len(wells)

        names, initial = [], []
        for period in range(periods):
            for unit in units:
                label = unit[0] if len(unit) == 1 else "+".join(unit)
                names.append(label if periods == 1 else f"{label}@p{period}")
                initial.append(share * len(unit))

        n = len(names)
        index_groups = (
            None
            if periods == 1
            else [list(range(p * len(units), (p + 1) * len(units))) for p in range(periods)]
        )
        return ControlSpec(
            names=names,
            initial=np.asarray(initial, dtype=float),
            lower=np.full(n, min_rate),
            # A grouped variable carries its whole group, so its ceiling scales.
            upper=np.array([max_rate * len(units[i % len(units)]) for i in range(n)]),
            unit="sm3/day",
            total=total_rate,
            groups=index_groups,
        )

    def apply_controls(
        self,
        controls: np.ndarray,
        *,
        output_dir: str | Path,
        datasets_dir: str | Path | None = None,
        dialect: str = "opm",
        periods: int = 1,
        groups: int = 0,
        injection_years: int = INJECTION_YEARS,
        injectors: list[str] | None = None,
        producers: list[str] | None = None,
        brine_rate: float | None = None,
        injector_layers: tuple[int, int] | None = INJECTOR_LAYERS,
        producer_layers: tuple[int, int] | None = PRODUCER_LAYERS,
        restart_output: bool = False,
        **_: Any,
    ) -> Path:
        """Write a CO2STORE deck whose injectors follow ``controls``.

        Args:
            restart_output: Write per-step reservoir state. Off by default -- a
                search would multiply it by every candidate -- but it is what
                lets the plume itself be looked at rather than only the well
                totals.

        Args:
            dialect: ``"opm"`` or ``"jutuldarcy"``. Only the dissolution
                keyword differs; see the module docstring.
        """
        if dialect not in ("opm", "jutuldarcy"):
            raise ValueError(f"dialect must be 'opm' or 'jutuldarcy', not {dialect!r}")
        _check_periods(periods, injection_years)

        wells = list(injectors or INJECTORS)
        brine = list(producers or BRINE_PRODUCERS)
        units = _groups(wells, groups)
        rates = np.asarray(controls, dtype=float).reshape(periods, len(units))

        if brine_rate is None:
            # Match the voidage of what is actually being injected, and respect
            # the facility ceiling.
            brine_rate = min(float(rates.sum(axis=1).mean()) * BRINE_PER_CO2, BRINE_RATE_CAP)

        source = NorneCase.deck_path(datasets_dir)
        target = Path(output_dir) / "NORNE_CO2.DATA"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            _build_deck(
                source,
                dialect=dialect,
                injectors=wells,
                units=units,
                producers=brine,
                rates=rates,
                injection_years=injection_years,
                brine_rate=brine_rate,
                injector_layers=injector_layers,
                producer_layers=producer_layers,
                restart_output=restart_output,
            )
        )
        return target

    def default_objective(self, **options: Any) -> CO2StoreCashFlow:
        """The cash-flow objective."""
        return CO2StoreCashFlow(**options)


def _check_periods(periods: int, years: float) -> None:
    """Refuse a schedule that re-dials the wells more often than operations allow.

    Raises:
        ValueError: When the periods would each be shorter than
            :data:`MIN_CONTROL_MONTHS`.
    """
    if periods < 1:
        raise ValueError(f"periods must be at least 1, not {periods}")
    months = years * 12.0 / periods
    if months < MIN_CONTROL_MONTHS - 1e-9:
        raise ValueError(
            f"{periods} control periods over {years:g} years is "
            f"{months:.2f} months each, below the {MIN_CONTROL_MONTHS:g}-month "
            f"minimum. Use at most {int(years * 12.0 // MIN_CONTROL_MONTHS)} periods, "
            "or raise MIN_CONTROL_MONTHS if the field can really be re-dialled "
            "that often."
        )


def _check_rate_bounds(n_wells: int, total_rate: float, min_rate: float, max_rate: float) -> None:
    """Refuse box bounds the fixed total cannot be split within.

    A floor times the well count above the field total, or a ceiling times it
    below, leaves no feasible point at all -- and an optimiser handed one will
    spend its whole budget projecting onto an empty set rather than failing.

    Raises:
        ValueError: When no allocation satisfies both the bounds and the total.
    """
    if min_rate > max_rate:
        raise ValueError(f"min_rate {min_rate:,.0f} exceeds max_rate {max_rate:,.0f} sm3/day")
    if n_wells * min_rate > total_rate + 1e-6:
        raise ValueError(
            f"{n_wells} wells at a {min_rate:,.0f} sm3/day floor need "
            f"{n_wells * min_rate:,.0f} sm3/day, above the {total_rate:,.0f} sm3/day "
            "field total. Lower min_rate or raise the design rate."
        )
    if n_wells * max_rate < total_rate - 1e-6:
        raise ValueError(
            f"{n_wells} wells capped at {max_rate:,.0f} sm3/day can deliver only "
            f"{n_wells * max_rate:,.0f} sm3/day, below the {total_rate:,.0f} sm3/day "
            "field total."
        )


def _groups(wells: list[str], count: int) -> list[list[str]]:
    """Split ``wells`` into ``count`` contiguous groups, or one group per well."""
    if count <= 0 or count >= len(wells):
        return [[w] for w in wells]
    edges = np.linspace(0, len(wells), count + 1).astype(int)
    return [wells[a:b] for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


# ── Deck construction ────────────────────────────────────────────────────


def _records(block: str) -> list[list[str]]:
    """Split a keyword block into records, tokenising on quotes.

    Quoted group names contain spaces, so a plain whitespace split would
    misalign every field after them.
    """
    out = []
    for line in block.splitlines()[1:]:
        line = line.split("--")[0].strip()
        if line.endswith("/") and line != "/":
            out.append([t.strip("'") for t in _RECORD.findall(line)])
    return out


def extract_wells(schedule_text: str) -> tuple[dict[str, list[str]], dict[str, list[list[str]]]]:
    """Well headers and completions from a history schedule.

    A real schedule declares wells where they come on stream and reworks their
    completions as the field is developed, so both keywords appear many times
    over. Later records win, which leaves each well with the completion set it
    finished history with.

    Returns:
        ``(welspecs, compdat)`` -- one header record per well, and the list of
        completion records per well.
    """
    welspecs: dict[str, list[str]] = {}
    completions: dict[str, dict[tuple, list[str]]] = {}

    for match in re.finditer(r"^WELSPECS.*?^\s*/\s*$", schedule_text, re.M | re.S):
        for record in _records(match.group(0)):
            welspecs[record[0]] = record
    for match in re.finditer(r"^COMPDAT.*?^\s*/\s*$", schedule_text, re.M | re.S):
        for record in _records(match.group(0)):
            completions.setdefault(record[0], {})[tuple(record[1:5])] = record

    return welspecs, {w: list(c.values()) for w, c in completions.items()}


def _in_layers(record: list[str], window: tuple[int, int] | None) -> bool:
    """Whether a COMPDAT record's perforated interval overlaps ``window``."""
    if window is None:
        return True
    top, bottom = int(record[3]), int(record[4])
    return bottom >= window[0] and top <= window[1]


def _clip_layers(record: list[str], window: tuple[int, int] | None) -> list[str]:
    """A COMPDAT record trimmed to ``window``, so a well is not perforated
    outside the interval it was assigned."""
    if window is None:
        return record
    trimmed = list(record)
    trimmed[3] = str(max(int(record[3]), window[0]))
    trimmed[4] = str(min(int(record[4]), window[1]))
    return trimmed


def _well_section(
    welspecs: dict[str, list[str]],
    compdat: dict[str, list[list[str]]],
    injectors: list[str],
    producers: list[str],
    injector_layers: tuple[int, int] | None = None,
    producer_layers: tuple[int, int] | None = None,
) -> str:
    """WELSPECS and COMPDAT for the CO2 injectors and brine producers.

    The published headers name OIL as the preferred phase, which is meaningless
    in a gas--water run; injectors become GAS and brine producers WATER.
    """
    missing = [w for w in injectors + producers if w not in welspecs]
    if missing:
        raise KeyError(f"No WELSPECS for {', '.join(missing)} in the Norne schedule")

    header_lines, completion_lines = [], []
    windows = {
        **{w: injector_layers for w in injectors},
        **{w: producer_layers for w in producers},
    }
    for well, phase in [(w, "GAS") for w in injectors] + [(w, "WATER") for w in producers]:
        record = list(welspecs[well])
        record[5] = phase
        header = " ".join(_quote(t, i) for i, t in enumerate(record[:-1]))
        header_lines.append(f"  {header} /")

        window = windows[well]
        kept = [c for c in compdat.get(well, []) if _in_layers(c, window)]
        if not kept:
            raise ValueError(
                f"{well} has no completion inside layers {window}. Its published "
                f"perforations are "
                f"{sorted({(int(c[3]), int(c[4])) for c in compdat.get(well, [])})}."
            )
        for completion in kept:
            fields = " ".join(
                _quote(t, i) for i, t in enumerate(_clip_layers(completion, window)[:-1])
            )
            completion_lines.append(f"  {fields} /")

    return (
        "WELSPECS\n" + "\n".join(header_lines) + "\n/\n\n"
        "COMPDAT\n" + "\n".join(completion_lines) + "\n/\n"
    )


def _quote(token: str, index: int) -> str:
    """Re-quote a record's name fields; numbers and defaults stay bare."""
    if index == 0 or (index == 1 and not re.fullmatch(r"[\d.*+-]+", token)):
        return f"'{token}'"
    return f"'{token}'" if re.fullmatch(r"OPEN|SHUT|STOP|GAS|WATER|OIL|X|Y|Z", token) else token


def _producer_record(well: str, rate: float, dialect: str) -> str:
    """One brine producer, in the only control mode its simulator accepts.

    WCONPROD items are 1 well, 2 status, 3 mode, 4 oil, 5 water, 6 gas,
    7 liquid, 8 reservoir volume, 9 BHP.

    The two simulators disagree about what brine *is*, and it is not cosmetic:

    * OPM Flow in ``GASWATER`` mode has no oil phase, so brine is water. A
      liquid target is rejected outright -- "Canonical phase 1 is not active" --
      and the well must be on ``WRAT``.
    * JutulDarcy converts ``CO2STORE`` into a two-phase compositional
      ``co2brine`` model whose phases are Liquid and Vapour, so brine is the
      *liquid*. A ``WRAT`` target there asks for a phase that carries no flow
      and the linear system comes back singular; BHP control with a liquid
      ceiling is what works.

    Both end up at the same place -- when the rate ceiling binds, the two
    produce identical brine volumes -- but neither deck runs on the other's
    simulator, which is why they are written separately.
    """
    if dialect == "opm":
        return f"  '{well}' 'OPEN' 'WRAT' 1* {rate:.2f} 3* {PRODUCER_BHP_MIN} /"
    return f"  '{well}' 'OPEN' 'BHP' 3* {rate:.2f} 1* {PRODUCER_BHP_MIN} /"


def _schedule(
    injectors: list[str],
    units: list[list[str]],
    producers: list[str],
    rates: np.ndarray,
    injection_years: int,
    brine_rate: float,
    dialect: str,
) -> str:
    """Injection and brine-production schedule, one block per control period.

    Both BHP limits are written into the well controls rather than handled by
    the optimiser: the simulator
    curtails a rate that would breach pressure, so every candidate the optimiser
    proposes is physically feasible without it having to test anything.
    """
    rates = np.atleast_2d(rates)
    periods = rates.shape[0]
    years = [injection_years / periods] * periods
    per_producer = brine_rate / max(len(producers), 1)

    blocks = []
    for period, row in enumerate(rates):
        # A grouped variable carries the whole group, split evenly inside it.
        per_well = {well: row[u] / len(unit) for u, unit in enumerate(units) for well in unit}
        injection_records = []
        for well in injectors:
            rate = per_well[well]
            status = "'OPEN'" if rate > 0 else "'SHUT'"
            injection_records.append(
                f"  '{well}' 'GAS' {status} 'RATE' {rate:.2f} 1* {INJECTOR_BHP_MAX} /"
            )
        injection = "\n".join(injection_records)
        production = "\n".join(_producer_record(well, per_producer, dialect) for well in producers)
        steps = max(1, round(years[period] * 2))  # report twice a year
        blocks.append(
            f"-- control period {period + 1}/{periods}: {years[period]:g} year(s)\n"
            f"WCONINJE\n{injection}\n/\n\n"
            f"WCONPROD\n{production}\n/\n\n"
            f"TSTEP\n  {steps}*{years[period] * 365.25 / steps:.4f} /\n"
        )
    return "\n".join(blocks)


def _saturation_tables() -> str:
    """Brooks--Corey CO2--brine relative permeability, no capillary pressure.

    Residual brine 0.10 and residual CO2 0.20, the values the Johansen benchmark
    uses -- the Norne dataset has no CO2--brine measurements, so an analogue is
    unavoidable and is better stated than buried. Residual CO2 is what makes
    trapping work: without it CO2 drains back out of every cell it passes
    through.
    """
    srb, src = 0.10, 0.20
    sw = np.linspace(srb, 1.0, 11)
    krw = ((sw - srb) / (1.0 - srb)) ** 3.0
    sg = np.linspace(0.0, 1.0 - srb, 11)
    krg = np.clip((sg - src) / (1.0 - srb - src), 0.0, 1.0) ** 2.0

    swfn = "\n".join(f"  {s:6.4f} {k:10.6f} 0" for s, k in zip(sw, krw, strict=True))
    sgfn = "\n".join(f"  {s:6.4f} {k:10.6f} 0" for s, k in zip(sg, krg, strict=True))
    return f"SWFN\n{swfn} /\n\nSGFN\n{sgfn} /\n"


def _build_deck(
    source: Path,
    *,
    dialect: str,
    injectors: list[str],
    units: list[list[str]],
    producers: list[str],
    rates: np.ndarray,
    injection_years: int,
    brine_rate: float,
    injector_layers: tuple[int, int] | None = INJECTOR_LAYERS,
    producer_layers: tuple[int, int] | None = PRODUCER_LAYERS,
    restart_output: bool = False,
) -> str:
    """Assemble the CO2STORE deck from the published Norne grid.

    The GRID section is reused verbatim -- geometry, faults, non-neighbour
    connections and transmissibility multipliers are the whole reason for using
    Norne. Everything downstream of it is replaced.
    """
    text = source.read_text(errors="replace")
    source_dir = source.parent

    grid = _grid_section(text, source_dir)
    schedule_file = source_dir / "INCLUDE" / "BC0407_HIST01122006.SCH"
    welspecs, compdat = extract_wells(schedule_file.read_text(errors="replace"))

    # OPM needs telling to dissolve CO2 into brine; JutulDarcy's co2brine model
    # does it natively and will not parse the keyword.
    dissolution = "DISGASW\n" if dialect == "opm" else "-- DISGASW: OPM only\n"
    # Place the contact above the shallowest cell so the model starts as brine.
    contact = 0.0
    restart = "RPTRST\n BASIC=2 /\n" if restart_output else "-- no restart output"

    return f"""\
-- Norne converted to a saline CO2 store, generated by runsim.
--
-- Grid, faults, NNCs, porosity and permeability are the published Norne model.
-- The fluid system is CO2STORE/GASWATER: CO2 as the gas phase, brine as water,
-- with solubility and densities computed internally by the simulator.
-- Dialect: {dialect}
--
-- This is NOT a Norne history match. See runsim/cases/norne_co2.py.

RUNSPEC

TITLE
 NORNE CO2 STORE ({dialect})

DIMENS
 46 112 22 /

GAS
WATER
{dissolution}CO2STORE

METRIC

START
 1 JAN 2025 /

EQLDIMS
 1 100 20 /

TABDIMS
 1 1 40 40 /

WELLDIMS
 40 36 10 40 /

UNIFIN
UNIFOUT

{grid}
-- The GRID section above is the published Norne one verbatim, MINPV included.

EDIT

PROPS

-- Brine salinity as molality. JutulDarcy parses SALINITY but not SALTMF.
SALINITY
 {SALINITY} /

RTEMP
 {RESERVOIR_TEMPERATURE} /

{_saturation_tables()}
ROCK
-- Reference pressure with a typical sandstone compressibility (1/bar).
  {DATUM_PRESSURE:.2f} 4.5E-5 /

REGIONS

-- One rock type and one PVT region: the CO2-brine system is uniform here.
EQUALS
 'SATNUM'  1  1 46 1 112 1 22 /
 'PVTNUM'  1  1 46 1 112 1 22 /
 'EQLNUM'  1  1 46 1 112 1 22 /
 'FIPNUM'  2  1 46 1 112 1 22 /
/

-- FIPNUM 1 is the licensed storage compartment, 2 everything outside it, so
-- RGMIP in region 2 measures CO2 that has left the licence. The box is drawn
-- around the injector pattern; it is a modelling choice, not a real licence.
EQUALS
 'FIPNUM'  1  1 46 1 90 1 22 /
/

SOLUTION

{restart}

EQUIL
-- datum / pressure / gas-water contact above the model, so it starts brine-filled
  {DATUM_DEPTH:.1f} {DATUM_PRESSURE:.1f} {contact:.1f} 0 {contact:.1f} 0 1 1 0 /

SUMMARY

-- Volumes the objectives are built from.
FGIT
FGPT
FWPT
FWIT
FGIP
FPR

-- CO2 mass accounting. OPM writes these in any CO2STORE run; JutulDarcy does
-- not, which is why FGIP is computed as FGIT - FGPT rather than read.
FGMIP
FGMGP
FGMDS
FGMTR
FGMMO

RGMIP
/

WBHP
/
WGIR
/
WGIT
/
WWPR
/
WWPT
/
WGPR
/
WGPT
/

SCHEDULE

{_well_section(welspecs, compdat, injectors, producers, injector_layers, producer_layers)}
{_schedule(injectors, units, producers, rates, injection_years, brine_rate, dialect)}
END
"""


def _grid_section(text: str, source_dir: Path) -> str:
    """The published GRID section, with its includes made absolute.

    Quotes matter: an unquoted absolute path is terminated at its first "/",
    which the parser then reads as an empty record.
    """
    match = re.search(r"^GRID\b.*?(?=^EDIT\b)", text, re.M | re.S)
    if match is None:
        raise ValueError("No GRID section found in the Norne deck")

    include = re.compile(r"^INCLUDE[ \t]*(?:--[^\n]*)?\n[ \t]*(?:'([^']+)'|(\S+))[ \t]*/", re.M)

    def absolutise(m: re.Match) -> str:
        name = (m.group(1) or m.group(2)).strip()
        resolved = (source_dir / name).resolve()
        return f"INCLUDE\n  '{resolved}' /" if resolved.exists() else m.group(0)

    return include.sub(absolutise, match.group(0))
