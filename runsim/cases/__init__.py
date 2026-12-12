"""Benchmark cases -- *what* to run, independent of *how*.

Five families are wired up, in rough order of how much they ask of a simulator:

``egg``
    The Egg model (Jansen et al. 2014) -- a 60x60x7 channelised two-phase
    oil/water case with 8 injectors and 4 producers. The dataset ships a
    ready-to-run Eclipse deck.

``brugge``
    The TNO Brugge benchmark -- 139x48x9 with 20 producers and 10 injectors,
    built for the 2008 SPE workshop on closed-loop reservoir management and
    still the waterflood optimisation reference case.

``norne``
    The Norne field: a real Norwegian Sea case, history-matched to December
    2006. Running it reproduces history, so optimising it means appending a
    forecast -- see :mod:`runsim.cases.norne`. The JutulDarcy-compatible
    ``nohyst`` variant downloads on first use.

``norne-co2``
    Norne converted into a saline CO2 store (``CO2STORE``/GASWATER). Same grid
    and wells, different fluids and a different question: where should the CO2 go?

``johansen-*``
    The Johansen CO2 storage benchmark (Eigestad et al. 2009), as the full
    field plus the sector models. The dataset ships raw grids and tables
    rather than a deck, so :mod:`runsim.cases.johansen` assembles one.

``spe11a``
    SPE11-A (CSP11A), the 2.8 x 1.2 m CO2 flow rig of the 11th SPE Comparative
    Solution Project, reported on the benchmark's 1 cm grid. The geometry is
    vendored, so nothing downloads; the deck, the dense spatial maps and the
    sparse time series are written here. Its injection is **prescribed** by the
    benchmark -- see :class:`~runsim.cases.spe11a.Spe11aCase` for what its
    controls are and are not.

``sleipner``
    The Sleipner 2019 benchmark -- real CO2 storage in the Utsira sand, running
    since 1996 and matched against repeat seismic surveys. Downloads itself
    from opm-data on first use. At 1.99M active cells it is much the largest
    case here.

Every one runs through either simulator with the same call::

    from runsim.cases import run_case
    for result in run_case("johansen-npd5"):
        print(result.simulator, result.wall_time)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from runsim.cases.base import Case, case_grid
from runsim.cases.brugge import BruggeCase
from runsim.cases.egg import EggCase
from runsim.cases.johansen import JOHANSEN_CASES, JOHANSEN_MODELS, JohansenCase
from runsim.cases.norne import NorneCase
from runsim.cases.norne_co2 import NorneCO2Case
from runsim.cases.sleipner import SleipnerCase
from runsim.cases.spe11a import Spe11aCase
from runsim.config import default_datasets_dir, default_output_dir
from runsim.io.results import RunResult
from runsim.simulators import DEFAULT_COMPARISON, SIMULATORS, make_simulator

__all__ = [
    "Case",
    "CASES",
    "EggCase",
    "BruggeCase",
    "JohansenCase",
    "NorneCase",
    "NorneCO2Case",
    "SleipnerCase",
    "Spe11aCase",
    "JOHANSEN_MODELS",
    "get_case",
    "prepare_case",
    "run_case",
    "case_grid",
    "default_datasets_dir",
    "default_output_dir",
    "make_simulator",
    "SIMULATORS",
    "DEFAULT_COMPARISON",
]

#: Every runnable case, keyed by the name used on the command line.
CASES: dict[str, Case] = {
    "egg": EggCase(),
    "brugge": BruggeCase(),
    "norne": NorneCase(),
    "norne-co2": NorneCO2Case(),
    **JOHANSEN_CASES,
    "sleipner": SleipnerCase(),
    # SPE11-A prescribes its injection, so its controls are ours rather than the
    # benchmark's: `control_spec().initial` is the benchmark's own schedule, and
    # a run at the base case is the benchmark run.
    "spe11a": Spe11aCase(),
}


def get_case(name: str) -> Case:
    """Look up a case by name."""
    try:
        return CASES[name]
    except KeyError:
        raise KeyError(f"Unknown case {name!r}. Known cases: {', '.join(CASES)}") from None


def prepare_case(
    name: str,
    *,
    datasets_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    **options: Any,
) -> Path:
    """Return a runnable deck for ``name``, generating it if necessary.

    Args:
        name: A key of :data:`CASES`, e.g. ``"egg"`` or ``"johansen-npd5"``.
        datasets_dir: Root of the reservoir datasets.
        output_dir: Where generated decks are written.
        **options: Case-specific settings -- ``days`` for Egg,
            ``restart_output`` for Brugge, ``forecast_years`` and ``variant``
            for Norne, ``injection_years``/``migration_years``/``kvkh`` for
            Johansen.
    """
    return get_case(name).prepare(datasets_dir=datasets_dir, output_dir=output_dir, **options)


def run_case(
    name: str,
    simulators: tuple[str, ...] | list[str] = DEFAULT_COMPARISON,
    *,
    datasets_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    deck: str | Path | None = None,
    quiet: bool = True,
    warmup: bool = False,
    **options: Any,
) -> list[RunResult]:
    """Run one case through each simulator and return the timed results.

    Args:
        name: A key of :data:`CASES`.
        simulators: Which simulators to run, in order.
        datasets_dir: Root of the reservoir datasets.
        output_dir: Root for generated decks and simulator output.
        deck: Use this deck instead of preparing one.
        quiet: Suppress JutulDarcy's progress output.
        warmup: Compile JutulDarcy's solver path before the timed run, so the
            measurement reflects the solver and not Julia's JIT.
        **options: Forwarded to :func:`prepare_case`.

    Returns:
        One :class:`~runsim.io.results.RunResult` per simulator, in the order
        requested. A simulator that fails still returns a result, with
        ``ok=False`` and the error in ``message``; so does one the case cannot
        run on (:meth:`Case.unsupported_reason`), which is not started.
    """
    output_dir = Path(output_dir) if output_dir else default_output_dir()
    deck_path = (
        Path(deck).expanduser().resolve()
        if deck
        else prepare_case(name, datasets_dir=datasets_dir, output_dir=output_dir, **options)
    )

    case = CASES.get(name)
    results: list[RunResult] = []
    for sim_name in simulators:
        # A case may not run on every simulator (SPE11-A's deck is OPM Flow's). The refusal is
        # a failed result like any other, so the sweep goes on, and it comes before the
        # simulator is built: building JutulDarcy boots Julia.
        refused = case.unsupported_reason(sim_name) if case is not None else ""
        if refused:
            results.append(
                RunResult(
                    case=name,
                    simulator=sim_name,
                    ok=False,
                    wall_time=0.0,
                    deck=deck_path,
                    output_dir=output_dir / "runs" / name / sim_name,
                    message=refused,
                )
            )
            continue

        kwargs = {"quiet": quiet} if "jutul" in sim_name else {}
        simulator = make_simulator(sim_name, **kwargs)
        if warmup and "jutul" in sim_name:
            simulator.warmup()

        # Options the case itself needs from this simulator -- SPE11-A does not
        # converge on OPM Flow without the benchmark's flags, and they are
        # command-line options with nowhere in a deck to live.
        extra = (
            case.simulator_options(getattr(simulator, "id", "") or sim_name)
            if case is not None
            else {}
        )
        results.append(
            simulator.simulate(
                deck_path, output_dir / "runs" / name / sim_name, case_name=name, **extra
            )
        )
    return results
