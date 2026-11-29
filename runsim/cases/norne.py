"""The Norne field.

Norne is a real oil field in the Norwegian Sea, on stream since 1997. Statoil and
its partners released the simulation model in 2012, and until Volve it was the
only genuine North Sea field case openly available. See the
`Open Porous Media Norne page <https://opm-project.org/?page_id=559>`_.

Two variants exist and the difference matters:

``nohyst`` (default)
    Distributed with JutulDarcy through GeoEnergyIO and downloaded on first use.
    Hysteresis, tracers, ``VAPPARS`` and ``THPRES`` have been removed so the deck
    runs in JutulDarcy as well as OPM Flow, and it ships a ``REFERENCE.CSV`` of
    OPM Flow results to check against. Use this for anything comparing the two.

``atw2013``
    The opm-data deck, closer to the original benchmark, but it uses features
    JutulDarcy does not implement. OPM Flow only.

Norne differs from Egg and Brugge in a way that shapes the optimisation: the
published schedule is a **history match**, 46x112x22 (44,431 active cells) driven
by ``WCONHIST`` and ``WCONINJE`` records taken from the field's actual operation
between November 1997 and December 2006. A forward run reproduces history, so
there is nothing inside it to optimise. Optimisation instead appends a *forecast*
beyond December 2006 and varies the injection split over that window, which is
the question an operator actually faces.

The forecast is a modelling choice, not part of the dataset, so it is spelled out
here rather than buried:

* The four F-segment water injectors carry the controls. The C-segment gas
  injectors keep their last historical targets untouched.
* The base case continues the rates the wells were actually on at the end of
  history -- F-1H 9662, F-2H 4575, F-3H 7828, F-4H shut -- so "do nothing" means
  literally carrying on.
* Producers switch from ``WCONHIST`` to ``WCONPROD`` liquid-rate control at their
  end-of-history rates with a 150 bar floor. History wells have no BHP limit, and
  holding them to historical targets for five more years would let them produce
  the field down to nothing.
* End-of-history liquid production (22,073 sm3/day) and water injection (22,065
  sm3/day) balance to within 0.04%, so the base case starts at voidage balance
  and the optimiser is redistributing a fixed volume of water.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from runsim.cases.base import Case
from runsim.optimize.base import ControlSpec
from runsim.optimize.objectives import NPVOilWater

__all__ = [
    "NorneCase",
    "FORECAST_INJECTORS",
    "FINAL_HISTORICAL_RATES",
    "FORECAST_PRODUCERS",
    "FORECAST_MARKER",
]

#: Water injectors available to a forecast. The C-segment wells inject gas and
#: are left on their historical targets.
FORECAST_INJECTORS = ["F-1H", "F-2H", "F-3H", "F-4H"]

#: Water rates the F-wells were on at the end of history, sm3/day, read from the
#: published run rather than from the schedule -- F-3H is bottom-hole-pressure
#: limited, so its 13,000 sm3/day target is not what it actually injects, and
#: F-4H was stopped in 2006.
FINAL_HISTORICAL_RATES = {"F-1H": 9662.4, "F-2H": 4574.6, "F-3H": 7827.8, "F-4H": 0.0}

#: Historical injector BHP limits, bar. F-3H runs against its lower limit.
INJECTOR_BHP_LIMITS = {"F-1H": 600.0, "F-2H": 600.0, "F-3H": 450.0, "F-4H": 600.0}

#: Producers open at the end of history and their liquid rates, sm3/day.
FORECAST_PRODUCERS = {
    "B-1BH": 3405.4,
    "B-2H": 2626.5,
    "B-3H": 85.7,
    "B-4DH": 172.9,
    "D-1CH": 810.2,
    "D-2H": 2718.8,
    "D-3BH": 2962.0,
    "E-1H": 6865.8,
    "E-2AH": 1309.3,
    "E-3CH": 1083.6,
    "K-3H": 32.8,
}
#: Producer BHP floor for the forecast, bar. End-of-history BHPs run 183-248 bar,
#: so wells start on rate control and roll onto pressure as the field depletes.
PRODUCER_BHP_LIMIT = 150.0

#: Day on which history ends (1 December 2006, from a 6 November 1997 start).
HISTORY_END_DAY = 3312.0
#: Report steps in the published history.
FULL_STEPS = 350

#: Where the appended forecast begins, so history can be recovered from a
#: written deck.
FORECAST_MARKER = "-- ===== runsim forecast " + "=" * 52

_ARTIFACT = ("NORNE_NOHYST", "NORNE_NOHYST.DATA")
_ATW_CANDIDATES = (
    Path("Norne") / "NORNE_ATW2013.DATA",
    Path("opm-data-master") / "norne" / "NORNE_ATW2013.DATA",
    Path("opm-data") / "norne" / "NORNE_ATW2013.DATA",
)

# An include name sits on the line after the keyword. Quoted names are taken
# whole; an unquoted one runs to the next whitespace. Matching lazily up to a
# "/" would stop at the first slash of a relative path.
_INCLUDE = re.compile(
    r"^INCLUDE[ \t]*(?:--[^\n]*)?\n[ \t]*(?:'([^']+)'|(\S+))[ \t]*/", re.MULTILINE
)
_RPTRST = re.compile(r"^RPTRST\b.*?^[^\n]*/[ \t]*$\n?", re.MULTILINE | re.DOTALL)


class NorneCase(Case):
    """Norne: run the history match, or optimise a forecast injection schedule."""

    name = "norne"
    family = "norne"
    description = "Norne field, 46x112x22 three-phase black oil, history-matched to 2006"

    # ── Running ──────────────────────────────────────────────────────────

    def prepare(
        self,
        *,
        datasets_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        variant: str = "nohyst",
        **_: Any,
    ) -> Path:
        """Path to a Norne deck, used exactly as published.

        This is the history match; running it reproduces 1997-2006. The forecast
        used for optimisation is built by :meth:`apply_controls`.

        Args:
            variant: ``"nohyst"`` (default) downloads the JutulDarcy-compatible
                deck; ``"atw2013"`` uses the opm-data deck, which OPM Flow can
                run but JutulDarcy cannot.
        """
        return self.deck_path(datasets_dir, variant=variant)

    @staticmethod
    def deck_path(datasets_dir: str | Path | None = None, *, variant: str = "nohyst") -> Path:
        """Locate a Norne deck, downloading the ``nohyst`` artifact if needed."""
        from runsim.config import default_datasets_dir

        if variant == "nohyst":
            from runsim.simulators.jutuldarcy import julia_module

            artifact, filename = _ARTIFACT
            root = Path(str(julia_module("GeoEnergyIO").test_input_file_path(artifact)))
            deck = root / filename
            if not deck.is_file():
                raise FileNotFoundError(f"{filename} not found in the {artifact} artifact")
            return deck

        if variant != "atw2013":
            raise ValueError(f"Unknown Norne variant {variant!r}. Use 'nohyst' or 'atw2013'.")

        root = Path(datasets_dir) if datasets_dir else default_datasets_dir()
        for candidate in _ATW_CANDIDATES:
            if (root / candidate).is_file():
                return root / candidate
        looked = "\n  ".join(str(root / c) for c in _ATW_CANDIDATES)
        raise FileNotFoundError(f"Norne ATW2013 deck not found. Looked in:\n  {looked}")

    # ── Optimizing ───────────────────────────────────────────────────────

    def control_spec(
        self,
        *,
        periods: int = 1,
        min_rate: float = 0.0,
        max_rate: float = 20000.0,
        fixed_total: bool = True,
        injectors: list[str] | None = None,
        **_: Any,
    ) -> ControlSpec:
        """Forecast water injection rates as decision variables.

        History is fixed; these controls apply only to the appended forecast
        window (see :meth:`apply_controls`).

        Args:
            periods: Control periods within the forecast.
            min_rate: Per-injector lower bound, sm3/day. Zero by default, so
                shutting a well in -- which is what history did to F-4H -- stays
                in the feasible set.
            max_rate: Per-injector upper bound, sm3/day.
            fixed_total: Hold total forecast water injection at the
                end-of-history rate (22,065 sm3/day), so the optimiser
                redistributes rather than simply flooding harder.
            injectors: Which wells to vary. Defaults to the F-series.
        """
        wells = list(injectors or FORECAST_INJECTORS)
        base = np.array([FINAL_HISTORICAL_RATES.get(w, 0.0) for w in wells], dtype=float)
        names = wells if periods == 1 else [f"{w}@p{p}" for p in range(periods) for w in wells]
        groups = (
            None
            if periods == 1
            else [list(range(p * len(wells), (p + 1) * len(wells))) for p in range(periods)]
        )
        return ControlSpec(
            names=names,
            initial=np.tile(base, periods),
            lower=np.full(len(names), min_rate),
            upper=np.full(len(names), max_rate),
            unit="sm3/day",
            total=float(base.sum()) if fixed_total else None,
            groups=groups,
        )

    def apply_controls(
        self,
        controls: np.ndarray,
        *,
        output_dir: str | Path,
        datasets_dir: str | Path | None = None,
        variant: str = "nohyst",
        periods: int = 1,
        forecast_years: float = 5.0,
        injectors: list[str] | None = None,
        **_: Any,
    ) -> Path:
        """Write a Norne deck with a forecast appended after history.

        The historical schedule is copied through untouched -- it is a match to
        real production, and perturbing it would make the comparison meaningless.
        Everything the controls drive lives in a block appended after it.
        """
        source = self.deck_path(datasets_dir, variant=variant)
        wells = list(injectors or FORECAST_INJECTORS)
        rates = np.asarray(controls, dtype=float).reshape(periods, len(wells))
        return _write_deck(
            source,
            Path(output_dir) / "NORNE.DATA",
            rates=rates,
            wells=wells,
            forecast_years=float(forecast_years),
        )

    def default_objective(self, **options: Any) -> NPVOilWater:
        """Discounted waterflood NPV over the forecast window only.

        History is identical across candidates, so scoring it would add the same
        large constant to every result and make every improvement look smaller
        than it is. ``start_day`` moves the valuation date to the end of history.
        """
        options.setdefault("start_day", HISTORY_END_DAY)
        return NPVOilWater(**options)


def _write_deck(
    source: Path,
    target: Path,
    *,
    rates: np.ndarray,
    wells: list[str],
    forecast_years: float,
) -> Path:
    """Copy the deck with absolute includes and a forecast schedule appended."""
    text = source.read_text(errors="replace")
    source_dir = source.parent
    target.parent.mkdir(parents=True, exist_ok=True)

    # The history lives in an include that ends with its own END; that has to go
    # or the forecast is never reached.
    schedule_name = next(
        (
            name
            for name in (_include_name(m) for m in _INCLUDE.finditer(text))
            if (source_dir / name).is_file()
            and "WCONHIST" in (source_dir / name).read_text(errors="replace")
        ),
        None,
    )
    if schedule_name is None:
        raise ValueError(f"No include with a WCONHIST block found under {source_dir}")

    history = (source_dir / schedule_name).read_text(errors="replace")
    history = re.sub(r"\bEND\b[ \t]*\n?\s*$", "", history.rstrip()) + "\n"
    schedule_target = target.parent / "SCHEDULE.INC"
    schedule_target.write_text(history + _forecast(rates, wells, forecast_years))

    def absolutise(match: re.Match) -> str:
        name = _include_name(match)
        if name == schedule_name:
            return f"INCLUDE\n  '{schedule_target}' /"
        resolved = (source_dir / name).resolve()
        return f"INCLUDE\n  '{resolved}' /" if resolved.exists() else match.group(0)

    text = _INCLUDE.sub(absolutise, text)

    # The published deck writes a restart file every step -- 180 MB per run, which
    # an optimiser would multiply by every candidate it tries.
    text = _RPTRST.sub("-- RPTRST dropped by runsim: restart output is not needed here\n", text)

    target.write_text(text)
    return target


def _include_name(match: re.Match) -> str:
    """The include path from either the quoted or unquoted alternative."""
    return (match.group(1) or match.group(2)).strip()


def _forecast(rates: np.ndarray, wells: list[str], years: float) -> str:
    """The schedule block appended after history.

    Producers move from history control to liquid rate with a pressure floor;
    injectors take the control values, one block per period.
    """
    rates = np.atleast_2d(rates)
    periods = rates.shape[0]
    per_period = years / periods

    lines = [
        "",
        FORECAST_MARKER,
        f"-- Forecast appended by runsim: {years:g} years beyond history,",
        f"-- {periods} control period(s) over {', '.join(wells)}.",
        "-- The historical schedule above is untouched.",
        FORECAST_MARKER,
        "",
        "-- Producers leave history control for liquid rate with a pressure floor;",
        "-- history wells have no BHP limit and would otherwise produce the field dry.",
        "WCONPROD",
    ]
    lines += [
        f"  '{well}' 'OPEN' 'LRAT' 3* {rate:.2f} 1* {PRODUCER_BHP_LIMIT:.1f} /"
        for well, rate in FORECAST_PRODUCERS.items()
    ]
    lines += ["/"]

    for period, row in enumerate(rates):
        steps = max(1, round(per_period * 4))  # roughly quarterly reporting
        lines += [
            "",
            f"-- control period {period + 1}/{periods}: {per_period:g} year(s)",
            "WCONINJE",
        ]
        for well, rate in zip(wells, row, strict=True):
            status = "'OPEN'" if rate > 0 else "'SHUT'"
            limit = INJECTOR_BHP_LIMITS.get(well, 600.0)
            lines.append(f"  '{well}' 'WATER' {status} 'RATE' {rate:.4f} 1* {limit:.1f} /")
        lines += ["/", "", "TSTEP", f"  {steps}*{per_period * 365.25 / steps:.4f} /"]

    return "\n".join([*lines, "", "END", ""])
