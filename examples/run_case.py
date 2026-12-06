#!/usr/bin/env python
"""Run any registered case through both simulators and compare.

The generic counterpart of ``run_egg.py`` and ``run_johansen.py``: it works for
anything in the case registry, so a new case needs no new script. Wells and
plotted keywords are picked from what the run actually reported rather than
hard-coded, which is what lets one script cover a two-phase waterflood, a
three-phase field and a CO2 store.

    ./examples/run_case.py brugge
    ./examples/run_case.py norne --simulator opm-flow
    ./examples/run_case.py egg --no-plots
    ./examples/run_case.py brugge --layer 4 --option restart_output=False

Sleipner is in the registry but takes hours per simulator; ``--simulator
jutuldarcy`` is the only combination that fits in this machine's memory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runsim.cases import CASES, SIMULATORS, case_grid, get_case, run_case  # noqa: E402
from runsim.io.results import results_table  # noqa: E402
from runsim.io.summary import SummaryData  # noqa: E402
from runsim.viz.comparison import (  # noqa: E402
    plot_field_comparison,
    plot_layer_map,
    plot_timings,
    plot_well_comparison,
    save_figure,
)

#: Field keywords worth plotting, in preference order. Only those a run actually
#: reported are used, so the same list covers oil/water and CO2 cases.
FIELD_KEYWORDS = ("FOPR", "FWPR", "FGPR", "FOPT", "FWPT", "FGPT", "FGIT", "FWIT", "FPR")
#: Cumulative totals printed as the cross-simulator agreement check.
TOTALS = ("FOPT", "FWPT", "FGPT", "FWIT", "FGIT")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", choices=list(CASES), help="Which case to run.")
    parser.add_argument(
        "--simulator",
        action="append",
        choices=list(SIMULATORS),
        help="Simulator to run; repeat for several. Default: all.",
    )
    parser.add_argument("--datasets-dir", help="Root of the reservoir datasets.")
    parser.add_argument("--output-dir", help="Where results and figures are written.")
    parser.add_argument("--layer", type=int, default=1, help="Layer for the saturation map.")
    parser.add_argument(
        "--quantity", default="SWAT", help="Reservoir quantity for the map (SWAT, SGAS...)."
    )
    parser.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Case option, e.g. --option variant=atw2013. Repeat for several.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Do not pre-compile JutulDarcy; its first run then includes Julia JIT time.",
    )
    return parser.parse_args()


def case_options(pairs: list[str]) -> dict[str, object]:
    """Parse ``KEY=VALUE`` strings, converting numbers and booleans."""
    options: dict[str, object] = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        if not _:
            raise SystemExit(f"--option needs KEY=VALUE, got {pair!r}")
        value: object = raw
        if raw.lower() in {"true", "false"}:
            value = raw.lower() == "true"
        else:
            for cast in (int, float):
                try:
                    value = cast(raw)
                    break
                except ValueError:
                    continue
        options[key.strip()] = value
    return options


def reported(summary: SummaryData, keywords: tuple[str, ...]) -> list[str]:
    """The keywords this run actually has, keeping the requested order."""
    return [k for k in keywords if summary.get(k) is not None]


def main() -> int:
    args = parse_args()
    simulators = tuple(args.simulator) if args.simulator else SIMULATORS
    options = case_options(args.option)
    case = get_case(args.case)

    print("=" * 78)
    print(f"{case.name} -- {case.description}")
    print(f"Simulators: {', '.join(simulators)}")
    if options:
        print(f"Options:    {options}")
    print("=" * 78)

    results = run_case(
        args.case,
        simulators=simulators,
        datasets_dir=args.datasets_dir,
        output_dir=args.output_dir,
        warmup=not args.no_warmup,
        **options,
    )

    print()
    print(results_table(results))
    for run in results:
        if not run.ok:
            print(f"\n{run.simulator} failed: {run.message}")

    successful = [r for r in results if r.ok]
    if not successful:
        return 1

    # Cumulative totals are the blunt cross-check: both finishing is not the
    # same as both agreeing.
    first = successful[0].summary()
    totals = reported(first, TOTALS)
    print(f"\nField totals after {first.days[-1]:,.0f} days:")
    header = f"  {'simulator':<12}" + "".join(f"{k:>18}" for k in totals)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for run in successful:
        summary = run.summary()
        print(f"  {run.simulator:<12}" + "".join(f"{summary.final(k):>18,.0f}" for k in totals))

    if args.no_plots:
        return 0

    figures_dir = Path(successful[0].output_dir).parent.parent.parent / "figures" / case.name
    print(f"\nWriting figures to {figures_dir}")

    save_figure(
        plot_field_comparison(successful, reported(first, FIELD_KEYWORDS)[:4]),
        figures_dir / "field.png",
    )

    producers = [w for w in first.well_names() if first.final("WOPR", well=w, default=0.0) > 0]
    injectors = [
        w
        for w in first.well_names()
        if max(first.final("WWIR", well=w, default=0.0), first.final("WGIR", well=w, default=0.0))
        > 0
    ]
    for keyword, wells, name in (
        ("WOPR", producers, "producers_oil_rate"),
        ("WWCT", producers, "producers_water_cut"),
        ("WWIR", injectors, "injectors_water_rate"),
    ):
        if wells and first.get(keyword, well=wells[0]) is not None:
            save_figure(
                plot_well_comparison(successful, keyword, wells), figures_dir / f"{name}.png"
            )

    save_figure(plot_timings(results, title=f"{case.name} run time"), figures_dir / "timings.png")

    actnum, dims = case_grid(successful[0].deck)
    try:
        save_figure(
            plot_layer_map(
                successful, actnum, dims, layer=args.layer, quantity=args.quantity, cmap="Blues"
            ),
            figures_dir / f"{args.quantity.lower()}_layer{args.layer}.png",
        )
    except (KeyError, ValueError, FileNotFoundError) as exc:
        # A deck that writes no restart output has no reservoir field to map.
        print(f"  (skipped the {args.quantity} map: {exc})")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
