#!/usr/bin/env python
"""Run the Egg model through OPM Flow and JutulDarcy, and compare.

The Egg model (Jansen et al. 2014) is a 60x60x7 channelised two-phase
oil/water waterflood: 8 rate-controlled water injectors, 4 BHP-controlled
producers, 3600 days on 30-day report steps. The dataset ships a ready-to-run
Eclipse deck, so both simulators read exactly the same input.

    ./examples/run_egg.py                    # both simulators, plots, timings
    ./examples/run_egg.py --simulator opm-flow
    ./examples/run_egg.py --no-plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runsim.cases import SIMULATORS, case_grid, run_case  # noqa: E402
from runsim.io.results import results_table  # noqa: E402
from runsim.viz.comparison import (  # noqa: E402
    plot_field_comparison,
    plot_layer_map,
    plot_timings,
    plot_well_comparison,
    save_figure,
)

PRODUCERS = ["PROD1", "PROD2", "PROD3", "PROD4"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--simulator",
        action="append",
        choices=list(SIMULATORS),
        help="Simulator to run; repeat for several. Default: all.",
    )
    parser.add_argument("--datasets-dir", help="Root of the reservoir datasets.")
    parser.add_argument("--output-dir", help="Where results and figures are written.")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Do not pre-compile JutulDarcy; its first run then includes Julia JIT time.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    simulators = tuple(args.simulator) if args.simulator else SIMULATORS

    print("=" * 78)
    print("Egg model -- 60x60x7 channelised waterflood, 8 injectors / 4 producers")
    print(f"Simulators: {', '.join(simulators)}")
    print("=" * 78)

    results = run_case(
        "egg",
        simulators=simulators,
        datasets_dir=args.datasets_dir,
        output_dir=args.output_dir,
        warmup=not args.no_warmup,
    )

    print()
    print(results_table(results))

    for run in results:
        if not run.ok:
            print(f"\n{run.simulator} failed: {run.message}")

    successful = [r for r in results if r.ok]
    if not successful:
        return 1

    # Field totals at the end of the schedule -- a quick cross-check that the
    # two simulators agree on the physics, not just that both finished.
    print("\nField totals after 3600 days:")
    for run in successful:
        summary = run.summary()
        oil = summary.get("FOPT")
        water = summary.get("FWPT")
        print(
            f"  {run.simulator:12s} FOPT = {oil[-1]:12,.0f} sm3   FWPT = {water[-1]:12,.0f} sm3"
            if oil is not None and water is not None
            else f"  {run.simulator:12s} (no cumulative production reported)"
        )

    if args.no_plots:
        return 0

    figures_dir = Path(successful[0].output_dir).parent.parent.parent / "figures" / "egg"
    print(f"\nWriting figures to {figures_dir}")

    save_figure(
        # The Egg deck's SUMMARY section requests rates and totals but not FPR,
        # so stick to keywords both simulators actually report.
        plot_field_comparison(successful, ["FOPR", "FWPR", "FOPT", "FWPT"]),
        figures_dir / "field.png",
    )
    save_figure(
        plot_well_comparison(successful, "WOPR", PRODUCERS),
        figures_dir / "producers_oil_rate.png",
    )
    save_figure(
        plot_well_comparison(successful, "WWCT", PRODUCERS),
        figures_dir / "producers_water_cut.png",
    )
    save_figure(plot_timings(results, title="Egg model run time"), figures_dir / "timings.png")

    actnum, dims = case_grid(successful[0].deck)
    save_figure(
        plot_layer_map(successful, actnum, dims, layer=1, quantity="SWAT", cmap="Blues"),
        figures_dir / "swat_layer1.png",
    )
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
