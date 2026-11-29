#!/usr/bin/env python
"""Run the Johansen CO2 storage models through OPM Flow and JutulDarcy.

The Johansen dataset (Eigestad et al. 2009) ships as raw grids and property
tables rather than as a deck, so `runsim.johansen` assembles an immiscible
water/CO2 deck from it: a single injector through the full Johansen interval at
3.5 Mt CO2/year, no-flow lateral boundaries with the outer ring of pore volumes
multiplied by 1000, and no capillary pressure.

Five models are available. The sector models share a 100x100 footprint over the
south-western part of the field and differ in how finely the Johansen formation
is layered; `npd5` swaps the homogeneous 1000 mD sand of `sector5` for the
heterogeneous geological permeability; `fullfield` is the whole 149x189x16 model.

    ./examples/run_johansen.py                          # all five models
    ./examples/run_johansen.py --model npd5 --model sector10
    ./examples/run_johansen.py --injection-years 5 --migration-years 5
    ./examples/run_johansen.py --model fullfield --no-plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runsim.cases import SIMULATORS, case_grid, run_case  # noqa: E402
from runsim.cases.johansen import JOHANSEN_MODELS  # noqa: E402
from runsim.io.results import results_table  # noqa: E402
from runsim.viz.comparison import (  # noqa: E402
    plot_field_comparison,
    plot_layer_map,
    plot_timings,
    plot_well_comparison,
    save_figure,
)

#: 1-based index of the topmost Johansen layer, where the plume collects.
TOP_JOHANSEN_LAYER = {
    "npd5": 6,
    "sector5": 6,
    "sector10": 6,
    "sector15": 6,
    "fullfield": 9,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        action="append",
        choices=list(JOHANSEN_MODELS),
        help="Johansen model to run; repeat for several. Default: all five.",
    )
    parser.add_argument(
        "--simulator",
        action="append",
        choices=list(SIMULATORS),
        help="Simulator to run; repeat for several. Default: both.",
    )
    parser.add_argument("--injection-years", type=int, default=25)
    parser.add_argument("--migration-years", type=int, default=25)
    parser.add_argument(
        "--kvkh",
        type=float,
        default=0.1,
        help="Vertical/horizontal permeability ratio (a modelling assumption).",
    )
    parser.add_argument("--datasets-dir", help="Root of the reservoir datasets.")
    parser.add_argument("--output-dir", help="Where decks, results and figures are written.")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Do not pre-compile JutulDarcy; its first run then includes Julia JIT time.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    models = args.model or list(JOHANSEN_MODELS)
    simulators = tuple(args.simulator) if args.simulator else SIMULATORS

    print("=" * 78)
    print("Johansen CO2 storage benchmark -- immiscible water/CO2 at 94 degC")
    print(f"Models:     {', '.join(models)}")
    print(f"Simulators: {', '.join(simulators)}")
    print(f"Schedule:   {args.injection_years} yr injection + {args.migration_years} yr migration")
    print(f"kv/kh:      {args.kvkh}")
    print("=" * 78)

    all_results = []
    # JutulDarcy compiles its solver path on first use. Warm it up once here so
    # the cost lands outside every timed run rather than on the first model.
    warmup = not args.no_warmup

    for model in models:
        case = f"johansen-{model}"
        print(f"\n--- {case} ---")
        results = run_case(
            case,
            simulators=simulators,
            datasets_dir=args.datasets_dir,
            output_dir=args.output_dir,
            warmup=warmup,
            injection_years=args.injection_years,
            migration_years=args.migration_years,
            kvkh=args.kvkh,
        )
        warmup = False  # Julia stays warm for the rest of the process.
        all_results.extend(results)

        for run in results:
            status = "ok" if run.ok else f"FAILED -- {run.message[:120]}"
            print(f"  {run.simulator:12s} {run.wall_time:7.1f}s  cells={run.n_cells}  {status}")

        successful = [r for r in results if r.ok]
        if successful:
            print("  CO2 in place / average pressure at end of run:")
            for run in successful:
                summary = run.summary()
                gas = summary.get("FGIP")
                pressure = summary.get("FPR")
                mass_mt = None if gas is None else gas[-1] * 1.87 / 1e9
                print(
                    f"    {run.simulator:12s} "
                    f"FGIP = {'-' if gas is None else f'{gas[-1]:.4g} sm3'}"
                    f"{'' if mass_mt is None else f' ({mass_mt:.1f} Mt)'}"
                    f"   FPR = {'-' if pressure is None else f'{pressure[-1]:.1f} bar'}"
                )

        if args.no_plots or not successful:
            continue

        figures_dir = Path(successful[0].output_dir).parent.parent.parent / "figures" / case
        save_figure(
            plot_field_comparison(successful, ["FPR", "FGIP", "FGIT", "FWIP"]),
            figures_dir / "field.png",
        )
        save_figure(
            plot_well_comparison(successful, "WBHP", ["INJ"], ncols=1),
            figures_dir / "injector_bhp.png",
        )
        actnum, dims = case_grid(successful[0].deck)
        save_figure(
            plot_layer_map(
                successful,
                actnum,
                dims,
                layer=TOP_JOHANSEN_LAYER[model],
                quantity="SGAS",
                cmap="magma",
            ),
            figures_dir / "co2_plume.png",
        )
        print(f"  figures -> {figures_dir}")

    print()
    print("=" * 78)
    print(results_table(all_results))

    if not args.no_plots and all_results:
        root = Path(all_results[0].output_dir).parent.parent.parent / "figures"
        save_figure(
            plot_timings(all_results, title="Johansen models: run time by simulator"),
            root / "johansen_timings.png",
        )
        print(f"\nTiming chart -> {root / 'johansen_timings.png'}")

    return 0 if all(r.ok for r in all_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
